import argparse
import asyncio
import json
import logging
import math
import os
import random
from typing import List, Tuple, Dict, Any
import pandas as pd
from pydantic import BaseModel, computed_field, model_validator
from functools import cached_property
from tqdm import tqdm
from typing_extensions import Self
from datetime import datetime
import re
import pathlib
import sys

# Ensure local src is prioritized over installed package
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent / "src"))

use_mini = "--use-mini-dataset" in sys.argv
if use_mini:
    os.environ["SAC_CACHE_DIR"] = str(pathlib.Path.cwd() / "data" / "cache_mini")
    os.environ["SAC_SUMMARIES_DIR"] = str(pathlib.Path.cwd() / "data" / "summary_mini")

from sac_rag.data_models import Benchmark, Document, QAGroundTruth, RetrievalMethod, RetrievedSnippet
from sac_rag.utils.credentials import credentials
from sac_rag.utils.hyde import generate_legal_context_hypothesis
from sac_rag.utils.config_loader import load_strategy_from_file
from sac_rag.utils.retriever_factory import create_retriever
from sac_rag.methods.baseline import BaselineRetrievalStrategy, BaselineRetrievalMethod, serialize_f32, EmbeddingInfo
from sac_rag.methods.hybrid import HybridStrategy
from sac_rag.utils.utils import sanitize_filename
from sac_rag.utils.stats_tracker import stats_tracker

# Add imports needed for DocNameBaselineRetrievalMethod and CRUX
from sac_rag.utils.chunking import get_chunks
from sac_rag.utils.ai import ai_embedding, AIEmbeddingType, set_ai_cache_name, get_ai_connection
import sqlite3
import sqlite_vec
import sac_rag.utils.retriever_factory

class DocNameBaselineRetrievalMethod(BaselineRetrievalMethod):
    async def sync_all_documents(self) -> None:
        stats_tracker.start_timer('chunking_and_summarization')
        print(f"DocNameBaseline: Calculating chunks using strategy '{self.retrieval_strategy.chunking_strategy.strategy_name}'...")

        chunking_params = {
            "strategy_name": self.retrieval_strategy.chunking_strategy.strategy_name,
            "chunk_size": self.retrieval_strategy.chunking_strategy.chunk_size,
            "chunk_overlap_ratio": self.retrieval_strategy.chunking_strategy.chunk_overlap_ratio,
        }
        if self.retrieval_strategy.chunking_strategy.strategy_name.startswith("summary_"):
            chunking_params["summarization_model"] = self.retrieval_strategy.chunking_strategy.summary_model
            chunking_params["summary_prompt_template"] = self.retrieval_strategy.chunking_strategy.summary_prompt_template
            chunking_params["prompt_target_char_length"] = self.retrieval_strategy.chunking_strategy.prompt_target_char_length
            chunking_params["summary_truncation_length"] = self.retrieval_strategy.chunking_strategy.summary_truncation_length
            chunking_params["use_cache"] = getattr(self.retrieval_strategy.chunking_strategy, 'use_cache', True)

        all_chunks_tasks = []
        for document in self.documents.values():
            task = asyncio.create_task(get_chunks(document=document, **chunking_params))
            all_chunks_tasks.append(task)

        results_of_chunking_tasks = await asyncio.gather(*all_chunks_tasks)

        all_chunks = []
        for chunk_list_for_doc in results_of_chunking_tasks:
            all_chunks.extend(chunk_list_for_doc)

        stats_tracker.set('chunks_created', len(all_chunks))
        stats_tracker.stop_timer('chunking_and_summarization')
        print(f"DocNameBaseline: Created {len(all_chunks)} chunks.")

        if not all_chunks:
            self.embedding_infos = []
            return

        self.embedding_infos = []
        stats_tracker.start_timer('embedding_generation')
        progress_bar = tqdm(total=len(all_chunks), desc="DocNameBaseline: Processing Embeddings", ncols=100)

        def progress_callback():
            if progress_bar:
                progress_bar.update(1)

        # ====== THE DOCNAME INJECTION ======
        chunk_contents = [
            f"Document Name: {os.path.basename(chunk.file_path)}\n\n{chunk.content}" 
            for chunk in all_chunks
        ]
        # ===================================

        embeddings = await ai_embedding(
            self.retrieval_strategy.embedding_model,
            chunk_contents,
            AIEmbeddingType.DOCUMENT,
            callback=progress_callback,
        )

        if progress_bar:
            progress_bar.close()
        stats_tracker.stop_timer('embedding_generation')

        print(f"DocNameBaseline: Start indexing embeddings into SQLite...")

        if self.sqlite_db is None:
            if os.path.exists(self.sqlite_db_file_path):
                import time
                for _ in range(10):
                    try:
                        os.remove(self.sqlite_db_file_path)
                        break
                    except PermissionError:
                        time.sleep(0.5)
                else:
                    os.remove(self.sqlite_db_file_path)
            self.sqlite_db = sqlite3.connect(self.sqlite_db_file_path, check_same_thread=False)
            self.sqlite_db.enable_load_extension(True)
            sqlite_vec.load(self.sqlite_db)
            self.sqlite_db.enable_load_extension(False)
            self.sqlite_db.execute(f"PRAGMA mmap_size = {3 * 1024 * 1024 * 1024}")
            if embeddings:
                self.sqlite_db.execute(
                    f"CREATE VIRTUAL TABLE vec_items USING vec0(embedding float[{len(embeddings[0])}])"
                )

        if not embeddings:
            return

        with self.sqlite_db:
            for i, emb in enumerate(embeddings):
                self.sqlite_db.execute(
                    "INSERT INTO vec_items(rowid, embedding) VALUES (?, ?)",
                    (i + 1, serialize_f32(emb)),
                )
                chunk = all_chunks[i]
                self.embedding_infos.append(
                    EmbeddingInfo(
                        document_id=chunk.file_path,
                        span=chunk.span,
                        processed_content=chunk_contents[i],
                    )
                )

        print(f"DocNameBaseline: Finished indexing {len(self.embedding_infos)} embeddings.")

sac_rag.utils.retriever_factory.BaselineRetrievalMethod = DocNameBaselineRetrievalMethod


# --- Pydantic Models for this Benchmark's Evaluation Logic ---
class QAResult(BaseModel):
    qa_gt: QAGroundTruth
    retrieved_snippets: list[RetrievedSnippet]
    crux_coverage: float = 0.0
    crux_alpha_ndcg: float = 0.0
    crux_density: float = 0.0

    @cached_property
    def _relevant_retrieved_length(self) -> int:
        """Calculates the total character overlap after merging retrieved spans."""
        from sac_rag.data_models import sort_and_merge_spans
        retrieved_by_file = {}
        for snippet in self.retrieved_snippets:
            if snippet.file_path not in retrieved_by_file:
                retrieved_by_file[snippet.file_path] = []
            retrieved_by_file[snippet.file_path].append(snippet.span)
            
        merged_retrieved_by_file = {
            fp: sort_and_merge_spans(spans) for fp, spans in retrieved_by_file.items()
        }
        
        overlap_len = 0
        for gt in self.qa_gt.snippets:
            if gt.file_path in merged_retrieved_by_file:
                for r_span in merged_retrieved_by_file[gt.file_path]:
                    overlap_start = max(r_span[0], gt.span[0])
                    overlap_end = min(r_span[1], gt.span[1])
                    if overlap_end > overlap_start:
                        overlap_len += overlap_end - overlap_start
        return overlap_len

    @cached_property
    def _total_retrieved_length(self) -> int:
        """Calculates the total length of all retrieved snippets after merging overlapping spans."""
        from sac_rag.data_models import sort_and_merge_spans
        retrieved_by_file = {}
        for snippet in self.retrieved_snippets:
            if snippet.file_path not in retrieved_by_file:
                retrieved_by_file[snippet.file_path] = []
            retrieved_by_file[snippet.file_path].append(snippet.span)
            
        merged_retrieved_by_file = {
            fp: sort_and_merge_spans(spans) for fp, spans in retrieved_by_file.items()
        }
        
        return sum(span[1] - span[0] for spans in merged_retrieved_by_file.values() for span in spans)

    @cached_property
    def _total_relevant_length(self) -> int:
        """Calculates the total length of all ground truth snippets."""
        return sum(gt.span[1] - gt.span[0] for gt in self.qa_gt.snippets)

    # --- Public API Properties (now simple and clean) ---

    @computed_field
    @property
    def precision(self) -> float:
        if self._total_retrieved_length == 0:
            # If nothing was retrieved, precision is conventionally 0 or 1.
            # 0 is safer as it won't inflate scores for retrievers that return nothing.
            return 0.0
        return self._relevant_retrieved_length / self._total_retrieved_length

    @computed_field
    @property
    def recall(self) -> float:
        if self._total_relevant_length == 0:
            # This case should be rare, but if there's no ground truth text, recall is undefined or 1.
            # Returning 0.0 is a safe default.
            return 0.0
        return self._relevant_retrieved_length / self._total_relevant_length


def avg(arr: list[float]) -> float:
    return sum(arr) / len(arr) if arr else float("nan")


class BenchmarkResult(BaseModel):
    qa_result_list: list[QAResult]
    weights: list[float]

    def get_avg_recall_and_precision(self, tag_filter: str | None = None) -> tuple[float, float]:
        indices = [
            i for i, qa_result in enumerate(self.qa_result_list)
            if tag_filter is None or tag_filter in qa_result.qa_gt.tags
        ]
        if not indices:
            return float("nan"), float("nan")

        filtered_results = [self.qa_result_list[i] for i in indices]
        filtered_weights = [self.weights[i] for i in indices]

        total_weight = sum(filtered_weights)
        if total_weight == 0:  # Unweighted average
            avg_recall = avg([r.recall for r in filtered_results])
            avg_precision = avg([r.precision for r in filtered_results])
            return avg_recall, avg_precision

        # Weighted average
        recall_weighted_avg = sum(r.recall * w for r, w in zip(filtered_results, filtered_weights)) / total_weight
        precision_weighted_avg = sum(r.precision * w for r, w in zip(filtered_results, filtered_weights)) / total_weight
        return recall_weighted_avg, precision_weighted_avg

    def get_avg_crux_metrics(self, tag_filter: str | None = None) -> tuple[float, float, float]:
        indices = [
            i for i, qa_result in enumerate(self.qa_result_list)
            if tag_filter is None or tag_filter in qa_result.qa_gt.tags
        ]
        if not indices:
            return float("nan"), float("nan"), float("nan")

        filtered_results = [self.qa_result_list[i] for i in indices]
        filtered_weights = [self.weights[i] for i in indices]

        total_weight = sum(filtered_weights)
        if total_weight == 0:
            avg_cov = avg([r.crux_coverage for r in filtered_results])
            avg_ndcg = avg([r.crux_alpha_ndcg for r in filtered_results])
            avg_den = avg([r.crux_density for r in filtered_results])
            return avg_cov, avg_ndcg, avg_den

        cov_w = sum(r.crux_coverage * w for r, w in zip(filtered_results, filtered_weights)) / total_weight
        ndcg_w = sum(r.crux_alpha_ndcg * w for r, w in zip(filtered_results, filtered_weights)) / total_weight
        den_w = sum(r.crux_density * w for r, w in zip(filtered_results, filtered_weights)) / total_weight
        return cov_w, ndcg_w, den_w

    @computed_field
    @property
    def avg_precision(self) -> float:
        return self.get_avg_recall_and_precision()[1]

    @computed_field
    @property
    def avg_recall(self) -> float:
        return self.get_avg_recall_and_precision()[0]

    @computed_field
    @property
    def avg_f1_score(self) -> float:
        precision, recall = self.avg_precision, self.avg_recall
        if not (math.isnan(precision) or math.isnan(recall)) and (precision + recall > 0):
            return 2 * (precision * recall) / (precision + recall)
        return float('nan')

    @computed_field
    @property
    def avg_crux_coverage(self) -> float:
        return self.get_avg_crux_metrics()[0]

    @computed_field
    @property
    def avg_crux_alpha_ndcg(self) -> float:
        return self.get_avg_crux_metrics()[1]

    @computed_field
    @property
    def avg_crux_density(self) -> float:
        return self.get_avg_crux_metrics()[2]

    @model_validator(mode="after")
    def validate_lengths(self) -> Self:
        if len(self.qa_result_list) != len(self.weights):
            raise ValueError("Length of qa_result_list and weights do not match!")
        return self


# --- CRUX Evaluation Logic ---

def evaluate_crux_deterministic(qa_gt, retrieved_snippets, k_values):
    crux_metrics_by_k = {}
    alpha = 0.5
    
    gt_snippets = qa_gt.snippets
    if not gt_snippets:
        return {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in k_values}
        
    for k in k_values:
        if k == 0:
            crux_metrics_by_k[k] = {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0}
            continue
            
        top_retrieved = retrieved_snippets[:k]
        
        covered_gt_indices = set()
        useful_chunk_count = 0
        
        for chunk in top_retrieved:
            chunk_is_useful = False
            for gt_idx, gt in enumerate(gt_snippets):
                if chunk.file_path == gt.file_path:
                    overlap_start = max(chunk.span[0], gt.span[0])
                    overlap_end = min(chunk.span[1], gt.span[1])
                    if overlap_end > overlap_start:
                        covered_gt_indices.add(gt_idx)
                        chunk_is_useful = True
            if chunk_is_useful:
                useful_chunk_count += 1
                
        coverage = len(covered_gt_indices) / len(gt_snippets)
        density = useful_chunk_count / k if k > 0 else 0.0
        
        import math
        idcg = 0.0
        for r in range(min(k, len(gt_snippets))):
            idcg += 1.0 / math.log2(r + 1 + 1)
            
        dcg = 0.0
        c_i = [0] * len(gt_snippets)
        for r_idx, chunk in enumerate(top_retrieved):
            ng = 0.0
            for gt_idx, gt in enumerate(gt_snippets):
                I = 0
                if chunk.file_path == gt.file_path:
                    overlap_start = max(chunk.span[0], gt.span[0])
                    overlap_end = min(chunk.span[1], gt.span[1])
                    if overlap_end > overlap_start:
                        I = 1
                ng += I * ((1 - alpha) ** c_i[gt_idx])
                c_i[gt_idx] += I
            dcg += ng / math.log2(r_idx + 1 + 1)
            
        alpha_ndcg = dcg / idcg if idcg > 0 else 0.0
        
        crux_metrics_by_k[k] = {
            "coverage": coverage,
            "alpha_ndcg": alpha_ndcg,
            "density": density
        }
        
    return crux_metrics_by_k


# --- Candidate Generation vs Ranking Decomposition Models ---

class DecompositionResult:
    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.total_gold_spans = 0
        self.gold_in_top_256 = 0
        self.gold_absent = 0
        self.gold_buried_below = {k: 0 for k in [1, 2, 4, 8, 16, 32, 64, 128]}
        self.gold_ranks = []

    def add_snippet_result(self, rank: int):
        self.total_gold_spans += 1
        if rank == -1:
            self.gold_absent += 1
            self.gold_ranks.append(257)  # Represent absent as out of bounds for CDF
        else:
            self.gold_in_top_256 += 1
            self.gold_ranks.append(rank)
            for k in self.gold_buried_below.keys():
                if rank > k:
                    self.gold_buried_below[k] += 1


def check_overlap(chunk_span, gt_span):
    overlap_start = max(chunk_span[0], gt_span[0])
    overlap_end = min(chunk_span[1], gt_span[1])
    return overlap_end > overlap_start


# Global variable to hold the generic reranker model, initialized in main()
cross_encoder_model = None

class HFCrossEncoder:
    """Wrapper to load and run standard HuggingFace CrossEncoder models using sentence-transformers."""
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", max_length: int = 512):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise ImportError("Please install sentence-transformers: `pip install sentence-transformers`")
        
        self.max_length = max_length
        print(f"Downloading/Loading HuggingFace CrossEncoder model {model_name}...")
        self.model = CrossEncoder(model_name, max_length=max_length, trust_remote_code=True)
        
    def predict(self, pairs):
        if not pairs:
            import numpy as np
            return np.array([])
        return self.model.predict(pairs, show_progress_bar=False)


# --- Core Benchmark & Decomposition Execution Logic ---

async def run_strategy(
        qa_gt_list: list[QAGroundTruth],
        corpus: list[Document],
        retriever: RetrievalMethod,
        strat: Any,
        weights: list[float] | None = None,
) -> Tuple[
    Dict[str, DecompositionResult], DecompositionResult, Dict[int, BenchmarkResult],
    Dict[str, DecompositionResult], DecompositionResult, Dict[int, BenchmarkResult]
]:
    """
    Executes a 2-stage benchmark run:
      - Stage 1: DocName + Legal-HyDE initial retrieval (top-256)
      - Stage 2: Generic CrossEncoder Reranking (BAAI/bge-reranker-v2-m3)
    Returns decomposition and IR/CRUX metrics for BOTH Stage 1 and Stage 2.
    """
    for document in tqdm(corpus, desc="Ingesting documents"):
        await retriever.ingest_document(document)
    await retriever.sync_all_documents()

    final_k_values = strat.rerank_top_k
    if not final_k_values:
        # Pydantic checks that rerank_top_k is a List[int] so this should not happen
        raise ValueError("No 'rerank_top_k' list found in the strategy config.")

    # This will store the full, un-truncated results for each query across both stages
    full_query_results = []
    
    # 2. Run Queries
    print(f"Executing {len(qa_gt_list)} queries through 2-Stage Retrieval Pipeline and evaluating Decomposition + CRUX...")
    stats_tracker.start_timer('query_processing')

    query_semaphore = asyncio.Semaphore(10)
    # Serialize GPU inference for the CrossEncoder reranker to prevent CUDA OOM
    cross_encoder_lock = asyncio.Lock()

    async def run_query(qa_gt: QAGroundTruth) -> Tuple[QAGroundTruth, str, List[RetrievedSnippet], List[RetrievedSnippet], Dict[int, Dict[str, float]], Dict[int, Dict[str, float]]]:
        async with query_semaphore:
            dataset_name = "privacy_qa"
            valid_datasets = ["privacy_qa", "maud", "cuad", "contractnli"]
            for tag in qa_gt.tags:
                if tag in valid_datasets:
                    dataset_name = tag
                    break
            
            try:
                # First Stage: DocName + Legal-HyDE
                hypothesis = await generate_legal_context_hypothesis(qa_gt.query)
                combined_query = f"{qa_gt.query}\n\n{hypothesis}"
                query_response = await retriever.query(combined_query)
                first_stage_snippets = query_response.retrieved_snippets

                # Second Stage: Generic Reranker (BAAI/bge-reranker-v2-m3)
                if not first_stage_snippets or cross_encoder_model is None:
                    second_stage_snippets = first_stage_snippets
                else:
                    cross_inp = [[qa_gt.query, chunk.full_chunk_text] for chunk in first_stage_snippets]
                    
                    async with cross_encoder_lock:
                        scores = await asyncio.to_thread(cross_encoder_model.predict, cross_inp)
                    
                    scored_snippets = list(zip(first_stage_snippets, scores))
                    scored_snippets.sort(key=lambda x: x[1], reverse=True)
                    second_stage_snippets = [snippet for snippet, score in scored_snippets]

            except Exception as e:
                print(f"Error executing query '{qa_gt.query[:50]}...': {e}")
                first_stage_snippets = []
                second_stage_snippets = []
                
        try:
            crux_stage1 = evaluate_crux_deterministic(qa_gt, first_stage_snippets, final_k_values)
        except Exception as e:
            print(f"Error evaluating Stage 1 CRUX for query: {e}")
            crux_stage1 = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}

        try:
            crux_stage2 = evaluate_crux_deterministic(qa_gt, second_stage_snippets, final_k_values)
        except Exception as e:
            print(f"Error evaluating Stage 2 CRUX for query: {e}")
            crux_stage2 = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}
            
        return qa_gt, dataset_name, first_stage_snippets, second_stage_snippets, crux_stage1, crux_stage2

    full_query_results_ordered = [None] * len(qa_gt_list)

    async def _wrap_run_query(idx, qa_gt):
        full_query_results_ordered[idx] = await run_query(qa_gt)

    wrapped_tasks = [_wrap_run_query(i, qa_gt) for i, qa_gt in enumerate(qa_gt_list)]

    for future in tqdm(asyncio.as_completed(wrapped_tasks), total=len(wrapped_tasks), desc="Running queries"):
        await future

    full_query_results.extend(full_query_results_ordered)

    await retriever.cleanup()

    stats_tracker.stop_timer('query_processing')

    # ==========================================================================
    # Process Decomposition for Both Stage 1 and Stage 2
    # ==========================================================================
    stage1_dataset_results = {name: DecompositionResult(name) for name in ["contractnli", "maud", "cuad", "privacy_qa"]}
    stage1_overall_result = DecompositionResult("Overall")

    stage2_dataset_results = {name: DecompositionResult(name) for name in ["contractnli", "maud", "cuad", "privacy_qa"]}
    stage2_overall_result = DecompositionResult("Overall")

    for qa_gt, dataset_name, s1_snippets, s2_snippets, _, _ in full_query_results:
        # Stage 1 gold snippet ranks
        top_256_s1 = s1_snippets[:256]
        for gt in qa_gt.snippets:
            found_rank_s1 = -1
            for rank_idx, chunk in enumerate(top_256_s1):
                if chunk.file_path == gt.file_path and check_overlap(chunk.span, gt.span):
                    found_rank_s1 = rank_idx + 1
                    break
            if dataset_name in stage1_dataset_results:
                stage1_dataset_results[dataset_name].add_snippet_result(found_rank_s1)
            stage1_overall_result.add_snippet_result(found_rank_s1)

        # Stage 2 gold snippet ranks
        top_256_s2 = s2_snippets[:256]
        for gt in qa_gt.snippets:
            found_rank_s2 = -1
            for rank_idx, chunk in enumerate(top_256_s2):
                if chunk.file_path == gt.file_path and check_overlap(chunk.span, gt.span):
                    found_rank_s2 = rank_idx + 1
                    break
            if dataset_name in stage2_dataset_results:
                stage2_dataset_results[dataset_name].add_snippet_result(found_rank_s2)
            stage2_overall_result.add_snippet_result(found_rank_s2)

    # ==========================================================================
    # Post-process IR & CRUX results for each top-k for Both Stages
    # ==========================================================================
    stage1_results_by_k: Dict[int, BenchmarkResult] = {}
    stage2_results_by_k: Dict[int, BenchmarkResult] = {}

    for k in final_k_values:
        qa_results_s1: list[QAResult] = []
        qa_results_s2: list[QAResult] = []
        for qa_gt, _, s1_snippets, s2_snippets, crux_s1, crux_s2 in full_query_results:
            metrics_s1 = crux_s1.get(k, {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0})
            qa_results_s1.append(
                QAResult(
                    qa_gt=qa_gt, 
                    retrieved_snippets=s1_snippets[:k],
                    crux_coverage=metrics_s1["coverage"],
                    crux_alpha_ndcg=metrics_s1["alpha_ndcg"],
                    crux_density=metrics_s1["density"]
                )
            )
            metrics_s2 = crux_s2.get(k, {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0})
            qa_results_s2.append(
                QAResult(
                    qa_gt=qa_gt, 
                    retrieved_snippets=s2_snippets[:k],
                    crux_coverage=metrics_s2["coverage"],
                    crux_alpha_ndcg=metrics_s2["alpha_ndcg"],
                    crux_density=metrics_s2["density"]
                )
            )

        stage1_results_by_k[k] = BenchmarkResult(
            qa_result_list=qa_results_s1,
            weights=weights if weights is not None else [1.0] * len(qa_results_s1),
        )
        stage2_results_by_k[k] = BenchmarkResult(
            qa_result_list=qa_results_s2,
            weights=weights if weights is not None else [1.0] * len(qa_results_s2),
        )

    return (
        stage1_dataset_results, stage1_overall_result, stage1_results_by_k,
        stage2_dataset_results, stage2_overall_result, stage2_results_by_k,
    )


# --- Data Setup Logic ---

def setup_and_load_data(max_tests: int, sort_by_doc: bool, seed: int, use_mini_dataset: bool, use_stripped_dataset: bool = False) -> Tuple[List[Document], List[QAGroundTruth], List[float]]:
    """Loads, samples, and prepares all data needed for the benchmark."""
    all_tests, weights, used_doc_paths = [], [], set()

    base_dir = "./legalbenchragmini" if use_mini_dataset else "./data"
    if use_stripped_dataset:
        bench_dir = f"{base_dir}/benchmark_stripped" if use_mini_dataset else f"{base_dir}/benchmarks_stripped"
    else:
        bench_dir = f"{base_dir}/benchmark" if use_mini_dataset else f"{base_dir}/benchmarks"

    for dataset_name, weight in benchmark_name_to_weight.items():
        benchmark_file = f"{bench_dir}/{dataset_name}.json"
        if not os.path.exists(benchmark_file):
            print(f"Warning: Benchmark file not found: {benchmark_file}. Skipping.")
            continue

        # Load benchmark QA including ground truth snippets
        with open(benchmark_file, encoding='utf-8') as f:
            tests = Benchmark.model_validate_json(f.read()).tests

        # Sanitize all snippet file paths in place, immediately after loading.
        # This ensures all subsequent logic uses the canonical, sanitized path.
        for test in tests:
            ignore_prefix = f"{dataset_name}/"  # "maud/"  # TODO: f"{dataset_name}/"
            for snippet in test.snippets:
                snippet.orig_file_path = snippet.file_path  # Store the original raw path

                # Original: "dataset/file/with\\slashes.txt"
                # Sanitized: "dataset/file_with_slashes.txt"
                snippet.file_path = sanitize_filename(snippet.file_path, ignore_dirs=ignore_prefix)  # Path on disk

        # Sampling logic
        sampled_tests = tests
        if 0 < max_tests < len(tests):
            print(f"Sampling {max_tests} tests from {dataset_name} ({len(tests)} total)")
            if sort_by_doc:
                tests = sorted(tests, key=lambda t: t.snippets[0].file_path if t.snippets else "")
            else:
                if seed is not None:
                    random.seed(seed)
                else:
                    random.seed(dataset_name + str(max_tests))
                random.shuffle(tests)
            sampled_tests = tests[:max_tests]

        for t in sampled_tests:
            for s in t.snippets:
                used_doc_paths.add(s.file_path)

        for t in sampled_tests:
            t.tags = [dataset_name]

        all_tests.extend(sampled_tests)
        if sampled_tests:
            per_test_weight = weight / len(sampled_tests)
            weights.extend([per_test_weight] * len(sampled_tests))

    print(f"Total tests selected across all benchmarks: {len(all_tests)}")

    # Corpus loading
    corpus, loaded_paths = [], set()
    print(f"Attempting to load {len(used_doc_paths)} required corpus documents...")
    for doc_path in sorted(list(used_doc_paths)):
        full_path = f"{base_dir}/corpus/{doc_path}"
        if not os.path.exists(full_path):
            print(f"Warning: Corpus file not found at '{full_path}'. Skipping.")
            continue

        with open(full_path, encoding='utf-8') as f:
            content = f.read()
            if content.strip():
                corpus.append(Document(file_path=doc_path, content=content))
                loaded_paths.add(doc_path)

    print(f"Successfully loaded {len(loaded_paths)} corpus documents.")

    # Filter tests to only those with loaded documents
    final_tests, final_weights = [], []
    for i, test in enumerate(all_tests):
        all_loaded = True
        for s in test.snippets:
            if s.file_path not in loaded_paths:
                all_loaded = False
                break
        if all_loaded:
            final_tests.append(test)
            final_weights.append(weights[i])

    if len(final_tests) != len(all_tests):  # should never happen
        print(f"Filtered out {len(all_tests) - len(final_tests)} tests due to missing corpus files.")

    if not final_tests:
        raise RuntimeError("No valid tests remaining after document filtering. Exiting.")

    return corpus, final_tests, final_weights


benchmark_name_to_weight: dict[str, float] = {
    "privacy_qa": 0.25, "contractnli": 0.25, "maud": 0.25, "cuad": 0.25
}

benchmark_name_to_weight_test: dict[str, float] = {
    "lbrag_test": 1.0
}


def create_summary_row(idx: int, config_path: str, strategy: Any, result: BenchmarkResult, top_k: int, stage_name: str = "Stage 2 (BGE Reranked)") -> Dict[str, Any]:
    """Creates a detailed dictionary row for the summary CSV."""

    # Start with basic info
    row = {
        "i": idx,
        "stage": stage_name,
        "config_file": config_path,
        "recall": result.avg_recall,
        "precision": result.avg_precision,
        "f1_score": result.avg_f1_score,
        "crux_coverage": result.avg_crux_coverage,
        "crux_alpha_ndcg": result.avg_crux_alpha_ndcg,
        "crux_density": result.avg_crux_density,
        "chunk_strategy_name": strategy.chunking_strategy.strategy_name,
        "chunk_size": strategy.chunking_strategy.chunk_size,
        "embedding_model_company": strategy.embedding_model.company,
        "embedding_model_name": strategy.embedding_model.model,
        "embedding_top_k": strategy.embedding_top_k,
        "rerank_model_company": strategy.rerank_model.company if strategy.rerank_model else "huggingface",
        "rerank_model_name": strategy.rerank_model.model if strategy.rerank_model else "BAAI/bge-reranker-v2-m3",
        "rerank_top_k": top_k,
    }

    # Deconstruct the strategy object to get detailed columns
    if isinstance(strategy, BaselineRetrievalStrategy):
        row.update({
            "method": "baseline",
        })
    elif isinstance(strategy, HybridStrategy):
        row.update({
            "method": "hybrid",
            "bm25_top_k": strategy.bm25_top_k,
            "fusion_top_k": strategy.fusion_top_k,
            "fusion_weight": strategy.fusion_weight,
        })
    else:
        print("WARNING: Unsupported strategy type. Skipping.")

    # Add the per-benchmark metrics
    for benchmark_name in benchmark_name_to_weight:
        avg_recall, avg_precision = result.get_avg_recall_and_precision(benchmark_name)
        avg_cov, avg_ndcg, avg_den = result.get_avg_crux_metrics(benchmark_name)
        row[f"{benchmark_name}|recall"] = avg_recall
        row[f"{benchmark_name}|precision"] = avg_precision
        row[f"{benchmark_name}|crux_coverage"] = avg_cov
        row[f"{benchmark_name}|crux_alpha_ndcg"] = avg_ndcg
        row[f"{benchmark_name}|crux_density"] = avg_den

        f1 = float('nan')
        if not (math.isnan(avg_precision) or math.isnan(avg_recall)) and (avg_precision + avg_recall > 0):
            f1 = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
        row[f"{benchmark_name}|f1_score"] = f1

    return row


class OutputLogger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()


# --- Main Orchestrator ---

async def main(args):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')  # TODO: revert to logging.WARNING
    logging.getLogger("bm25s").setLevel(logging.WARNING)

    if getattr(args, 'cache_name', None):
        set_ai_cache_name(args.cache_name)

    stats_tracker.start_timer('overall_run')
    start_time = datetime.now()
    print(f"Starting Legalbench-RAG DocName + Legal-HyDE + BGE Reranker benchmark run at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    os.environ["OPENAI_API_KEY"] = credentials.ai.openai_api_key.get_secret_value()
    os.environ["COHERE_API_KEY"] = credentials.ai.cohere_api_key.get_secret_value()
    os.environ["VOYAGEAI_API_KEY"] = credentials.ai.voyageai_api_key.get_secret_value()

    # Pre-load the HuggingFace CrossEncoder model once before the concurrent loops start
    global cross_encoder_model
    print(f"Loading HuggingFace CrossEncoder model {args.reranker_model}...")
    cross_encoder_model = HFCrossEncoder(args.reranker_model, max_length=512)

    # 1. Setup and load all data once
    stats_tracker.start_timer('data_setup')
    corpus, tests, weights = setup_and_load_data(
        args.max_tests_per_benchmark,
        args.sort_by_document,
        args.seed,
        args.use_mini_dataset,
        use_stripped_dataset=getattr(args, 'use_stripped_dataset', False)
    )
    stats_tracker.stop_timer('data_setup')
    stats_tracker.set('documents_processed', len(corpus))
    stats_tracker.set('queries_processed', len(tests))

    # 2. Prepare for results
    run_name = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    results_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(results_dir, exist_ok=True)
    sys.stdout = OutputLogger(os.path.join(results_dir, "benchmark_report.txt"))
    print(f"Benchmark results will be saved to: {results_dir}")

    all_decomp_rows = []
    summary_rows = []

    # 3. Loop through each provided configuration file
    for i, config_path in enumerate(args.retrieval_configs):
        print(f"\n--- Running Config {i + 1}/{len(args.retrieval_configs)}: {config_path} ---")

        try:
            strategy = load_strategy_from_file(config_path)

            # Ensure top-256 candidates are retrieved in Stage 1 for full decomposition analysis
            if hasattr(strategy, 'embedding_top_k'):
                strategy.embedding_top_k = max(strategy.embedding_top_k, 256)
            if isinstance(strategy, HybridStrategy):
                strategy.fusion_top_k = max(strategy.fusion_top_k, 256)
                strategy.bm25_top_k = max(strategy.bm25_top_k, 256)

            retriever = create_retriever(strategy, db_name=getattr(args, 'cache_name', None))

            # Execute the 2-stage benchmark and decomposition
            (
                s1_decomp_ds, s1_decomp_overall, s1_results_by_k,
                s2_decomp_ds, s2_decomp_overall, s2_results_by_k,
            ) = await run_strategy(tests, corpus, retriever, strat=strategy, weights=weights)

            # ------------------------------------------------------------------
            # Print Stage 1 & Stage 2 Decomposition Tables
            # ------------------------------------------------------------------
            print(f"\n============================================================================================")
            print(f"--- [Stage 1: First-Stage Retrieval (DocName + Legal-HyDE)] Decomposition for {os.path.basename(config_path)} ---")
            print(f"{'Dataset':<15} | {'Gold spans':<10} | {'Gold in top-256':<15} | {'Gold absent':<12} | {'Below top-4':<12} | {'Below top-8':<12} | {'Below top-16':<12}")
            print("-" * 100)
            for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
                r = s1_decomp_overall if name == "Overall" else s1_decomp_ds.get(name)
                if not r or r.total_gold_spans == 0:
                    continue
                print(f"{name:<15} | {r.total_gold_spans:<10} | {r.gold_in_top_256:<15} | {r.gold_absent:<12} | {r.gold_buried_below[4]:<12} | {r.gold_buried_below[8]:<12} | {r.gold_buried_below[16]:<12}")
                row = {
                    "stage": "Stage 1 (DocName + Legal-HyDE Initial Retrieval)",
                    "config": os.path.basename(config_path),
                    "dataset": name,
                    "total_gold_spans": r.total_gold_spans,
                    "gold_in_top_256": r.gold_in_top_256,
                    "candidate_recall_256": round(r.gold_in_top_256 / r.total_gold_spans, 4) if r.total_gold_spans > 0 else 0,
                    "gold_absent (Generation Failure)": r.gold_absent,
                }
                for k in [1, 2, 4, 8, 16, 32, 64, 128]:
                    row[f"gold_buried_below_{k}"] = r.gold_buried_below[k]
                all_decomp_rows.append(row)

            print(f"\n============================================================================================")
            print(f"--- [Stage 2: Second-Stage ({args.reranker_model} Reranked)] Decomposition for {os.path.basename(config_path)} ---")
            print(f"{'Dataset':<15} | {'Gold spans':<10} | {'Gold in top-256':<15} | {'Gold absent':<12} | {'Below top-4':<12} | {'Below top-8':<12} | {'Below top-16':<12}")
            print("-" * 100)
            for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
                r = s2_decomp_overall if name == "Overall" else s2_decomp_ds.get(name)
                if not r or r.total_gold_spans == 0:
                    continue
                print(f"{name:<15} | {r.total_gold_spans:<10} | {r.gold_in_top_256:<15} | {r.gold_absent:<12} | {r.gold_buried_below[4]:<12} | {r.gold_buried_below[8]:<12} | {r.gold_buried_below[16]:<12}")
                row = {
                    "stage": f"Stage 2 ({args.reranker_model} Reranked)",
                    "config": os.path.basename(config_path),
                    "dataset": name,
                    "total_gold_spans": r.total_gold_spans,
                    "gold_in_top_256": r.gold_in_top_256,
                    "candidate_recall_256": round(r.gold_in_top_256 / r.total_gold_spans, 4) if r.total_gold_spans > 0 else 0,
                    "gold_absent (Generation Failure)": r.gold_absent,
                }
                for k in [1, 2, 4, 8, 16, 32, 64, 128]:
                    row[f"gold_buried_below_{k}"] = r.gold_buried_below[k]
                all_decomp_rows.append(row)

            # Save gold ranks JSON for CDF plots
            config_basename, _ = os.path.splitext(os.path.basename(config_path))
            ranks_file = os.path.join(results_dir, f"gold_ranks_{config_basename}.json")
            ranks_payload = {
                "stage1": {ds: (s1_decomp_overall if ds == "Overall" else s1_decomp_ds[ds]).gold_ranks for ds in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"] if ds == "Overall" or ds in s1_decomp_ds},
                "stage2": {ds: (s2_decomp_overall if ds == "Overall" else s2_decomp_ds[ds]).gold_ranks for ds in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"] if ds == "Overall" or ds in s1_decomp_ds},
            }
            with open(ranks_file, "w", encoding="utf-8") as f:
                json.dump(ranks_payload, f)

            # ------------------------------------------------------------------
            # Loop through the results for each k and save/summarize both stages
            # ------------------------------------------------------------------
            for k in strategy.rerank_top_k:
                r1 = s1_results_by_k[k]
                r2 = s2_results_by_k[k]

                print(f"\n--- Post-Processing & Stage Comparison for k={k} ---")
                print(f"  Overall Avg Recall:    Stage 1 = {100 * r1.avg_recall:6.2f}%  -->  Stage 2 = {100 * r2.avg_recall:6.2f}%  (Δ {100 * (r2.avg_recall - r1.avg_recall):+5.2f}%)")
                print(f"  Overall Avg Precision: Stage 1 = {100 * r1.avg_precision:6.2f}%  -->  Stage 2 = {100 * r2.avg_precision:6.2f}%  (Δ {100 * (r2.avg_precision - r1.avg_precision):+5.2f}%)")
                print(f"  Overall Avg F1-Score:  Stage 1 = {100 * r1.avg_f1_score:6.2f}%  -->  Stage 2 = {100 * r2.avg_f1_score:6.2f}%  (Δ {100 * (r2.avg_f1_score - r1.avg_f1_score):+5.2f}%)")
                print(f"  Overall CRUX Coverage: Stage 1 = {r1.avg_crux_coverage:6.4f}   -->  Stage 2 = {r2.avg_crux_coverage:6.4f}   (Δ {r2.avg_crux_coverage - r1.avg_crux_coverage:+6.4f})")
                print(f"  Overall CRUX a-nDCG:   Stage 1 = {r1.avg_crux_alpha_ndcg:6.4f}   -->  Stage 2 = {r2.avg_crux_alpha_ndcg:6.4f}   (Δ {r2.avg_crux_alpha_ndcg - r1.avg_crux_alpha_ndcg:+6.4f})")
                print(f"  Overall CRUX Density:  Stage 1 = {r1.avg_crux_density:6.4f}   -->  Stage 2 = {r2.avg_crux_density:6.4f}   (Δ {r2.avg_crux_density - r1.avg_crux_density:+6.4f})")

                # Save detailed JSON result for this run and top-k
                with open(os.path.join(results_dir, f"{i}_{config_basename}_stage1_k{k}.json"), "w", encoding='utf-8') as f:
                    f.write(r1.model_dump_json(indent=2))
                with open(os.path.join(results_dir, f"{i}_{config_basename}_k{k}.json"), "w", encoding='utf-8') as f:
                    f.write(r2.model_dump_json(indent=2))

                # Prepare the DETAILED summary rows for both Stage 1 and Stage 2
                summary_rows.append(create_summary_row(i, config_path, strategy, r1, k, stage_name="Stage 1 (DocName + Legal-HyDE)"))
                summary_rows.append(create_summary_row(i, config_path, strategy, r2, k, stage_name=f"Stage 2 ({args.reranker_model})"))

        except Exception as e:
            import traceback
            print(f"!!!!!!!!!!!! ERROR running benchmark for config {config_path} !!!!!!!!!!!!")
            print(f"Error: {e}")
            traceback.print_exc()
            summary_rows.append(
                {"config_file": config_path, "recall": "ERROR", "precision": "ERROR", "f1_score": "ERROR",
                 "crux_coverage": "ERROR", "crux_alpha_ndcg": "ERROR", "crux_density": "ERROR"})

    # 4. Save final decomposition CSV, summary CSV, and STATS
    if all_decomp_rows:
        df_decomp = pd.DataFrame(all_decomp_rows)
        decomp_path = os.path.join(results_dir, "decomposition_comparison.csv")
        df_decomp.to_csv(decomp_path, index=False)
        print(f'\nDecomposition comparison saved to: "{decomp_path}"')

    if summary_rows:
        df = pd.DataFrame(summary_rows)
        summary_path = os.path.join(results_dir, "results_summary.csv")
        df.to_csv(summary_path, index=False)
        print(f'\nOverall Benchmark summary saved to: "{summary_path}"')

    stats_tracker.stop_timer('overall_run')
    stats_report_content = stats_tracker.report()
    stats_path = os.path.join(results_dir, "stats.txt")
    try:
        with open(stats_path, "w", encoding='utf-8') as f:
            f.write(stats_report_content)
            print(f'\nOperational stats saved to: "{stats_path}"')
    except Exception as e:
        print(f"Error saving stats report: {e}. Skipping...")
    print("\n" + stats_report_content)  # Also print to console for convenience

    print(f"\nBenchmark run '{run_name}' finished.")

    end_time = datetime.now()
    print(f"Run finished at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {end_time - start_time}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the legalbench-rag benchmark with DocName + Legal-HyDE + BGE Reranker.")
    parser.add_argument(
        "--retrieval-configs", "-rc",
        nargs='+', required=True,
        help="One or more paths to retrieval strategy JSON config files."
    )
    parser.add_argument(
        "--max-tests-per-benchmark", "-m", type=int, default=-1,
        help="Maximum number of tests to sample from each sub-benchmark (e.g., cuad, maud). Set a low number for debug."
    )
    parser.add_argument(
        "--sort-by-document", action="store_true",
        help="Enable sorting by document to potentially speed up ingestion during testing."
    )
    parser.add_argument(
        "--seed", type=int, default=None
    )
    parser.add_argument(
        "--results-dir", type=str, default="./results/legalbenchrag_docname_legal_hyde_crux_reranker",
        help="Base directory to save the output run folder."
    )
    parser.add_argument(
        "--cache-name", type=str, default=None,
        help="Cache name to use for embeddings and SQLite database."
    )
    parser.add_argument(
        "--use-mini-dataset", action="store_true",
        help="Use the legalbenchragmini dataset instead of the full dataset."
    )
    parser.add_argument(
        "--use-stripped-dataset", action="store_true",
        help="Use the stripped benchmark dataset (with document hints removed)."
    )
    parser.add_argument(
        "--reranker-model", type=str, default="BAAI/bge-reranker-v2-m3",
        help="HuggingFace CrossEncoder reranker model name."
    )

    args = parser.parse_args()
    asyncio.run(main(args))
