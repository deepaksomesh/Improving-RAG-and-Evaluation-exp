import argparse
import asyncio
import logging
import math
import os
import random
import re
from typing import List, Tuple, Dict, Any
from functools import cached_property
from datetime import datetime
import pathlib
import sys

import pandas as pd
from pydantic import BaseModel, computed_field, model_validator
from tqdm import tqdm
from typing_extensions import Self
from openai import AsyncOpenAI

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
from sac_rag.utils.ai import ai_embedding, AIEmbeddingType, set_ai_cache_name
import sqlite3
import sqlite_vec
import sac_rag.utils.retriever_factory


# ==============================================================================
# 1. DocName Retrieval Method Implementation
# ==============================================================================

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


# ==============================================================================
# 2. Evaluation Data Models & CRUX
# ==============================================================================

class QAResult(BaseModel):
    qa_gt: QAGroundTruth
    retrieved_snippets: list[RetrievedSnippet]
    crux_coverage: float = 0.0
    crux_alpha_ndcg: float = 0.0
    crux_density: float = 0.0

    @cached_property
    def _relevant_retrieved_length(self) -> int:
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
        from sac_rag.data_models import sort_and_merge_spans
        retrieved_by_file = {}
        for snippet in self.retrieved_snippets:
            if snippet.file_path not in retrieved_by_file:
                retrieved_by_file[snippet.file_path] = []
            retrieved_by_file[snippet.file_path].append(snippet.span)
            
        merged_retrieved_by_file = {
            fp: sort_and_merge_spans(spans) for fp, spans in retrieved_by_file.items()
        }
        return sum(
            sum(span[1] - span[0] for span in spans)
            for spans in merged_retrieved_by_file.values()
        )

    @computed_field
    @property
    def precision(self) -> float:
        total_len = self._total_retrieved_length
        return self._relevant_retrieved_length / total_len if total_len > 0 else 0.0

    @computed_field
    @property
    def recall(self) -> float:
        from sac_rag.data_models import sort_and_merge_spans
        gt_by_file = {}
        for snippet in self.qa_gt.snippets:
            if snippet.file_path not in gt_by_file:
                gt_by_file[snippet.file_path] = []
            gt_by_file[snippet.file_path].append(snippet.span)
            
        merged_gt_by_file = {
            fp: sort_and_merge_spans(spans) for fp, spans in gt_by_file.items()
        }
        total_gt_len = sum(
            sum(span[1] - span[0] for span in spans)
            for spans in merged_gt_by_file.values()
        )
        return self._relevant_retrieved_length / total_gt_len if total_gt_len > 0 else 0.0

    @computed_field
    @property
    def f1_score(self) -> float:
        p, r = self.precision, self.recall
        return 2 * (p * r) / (p + r) if (p + r) > 0 else 0.0


def avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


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
        if total_weight == 0:
            return avg([r.recall for r in filtered_results]), avg([r.precision for r in filtered_results])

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


# ==============================================================================
# 3. Decomposition Result Models
# ==============================================================================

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
            self.gold_ranks.append(257)  # Represent absent as out-of-bounds for CDF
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


# ==============================================================================
# 4. Setwise Reranking with Label Logits / Logprobs
# ==============================================================================

# Global LLM client (configurable via CLI or args)
local_llm_client = AsyncOpenAI(
    base_url=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
    api_key=os.environ.get("VLLM_API_KEY", "local-key")
)

async def setwise_compare(query: str, candidates: List[RetrievedSnippet], model_name: str = "Qwen/Qwen2.5-32B-Instruct-AWQ") -> int:
    """
    Returns the index of the most relevant candidate in the candidates list using Setwise prompting
    evaluated via label logits/logprobs on the first output token.
    """
    if not candidates:
        return -1
    if len(candidates) == 1:
        return 0

    num_candidates = len(candidates)
    prompt = f"Given a query \"{query}\", which of the following passages is the most relevant to the query?\n\n"
    
    for i, candidate in enumerate(candidates):
        passage_text = candidate.full_chunk_text
        prompt += f"[{i+1}] {passage_text}\n\n"
    
    prompt += f"Output only the passage number (1 to {num_candidates}) of the most relevant passage. Do not output anything else."

    for attempt in range(3):
        try:
            # Request logprobs for top candidate label tokens
            response = await local_llm_client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=3, # Small token budget to inspect label token logits while allowing fallback
                temperature=0.0,
                logprobs=True,
                top_logprobs=20
            )

            # --- Label Logits / Logprobs Extraction ---
            candidate_logprobs = {i: -float('inf') for i in range(num_candidates)}
            
            if response.choices and response.choices[0].logprobs and response.choices[0].logprobs.content:
                # 1. Check first token's top logprobs
                first_token_logprobs = response.choices[0].logprobs.content[0].top_logprobs or []
                for item in first_token_logprobs:
                    tok = item.token.strip().strip("[]").strip(".")
                    for i in range(num_candidates):
                        if tok == str(i + 1):
                            if item.logprob > candidate_logprobs[i]:
                                candidate_logprobs[i] = item.logprob
                
                # 2. If first token was an open bracket '[' (e.g. model output '[1]'), check second token
                if all(v == -float('inf') for v in candidate_logprobs.values()) and len(response.choices[0].logprobs.content) > 1:
                    second_token_logprobs = response.choices[0].logprobs.content[1].top_logprobs or []
                    for item in second_token_logprobs:
                        tok = item.token.strip().strip("[]").strip(".")
                        for i in range(num_candidates):
                            if tok == str(i + 1):
                                if item.logprob > candidate_logprobs[i]:
                                    candidate_logprobs[i] = item.logprob

            best_cand = max(candidate_logprobs, key=candidate_logprobs.get)
            if candidate_logprobs[best_cand] > -float('inf'):
                return best_cand

            # --- Fallback text parsing if logprobs were absent or missing candidate tokens ---
            output = response.choices[0].message.content.strip() if response.choices and response.choices[0].message.content else ""
            for i in range(num_candidates):
                if f"[{i+1}]" in output:
                    return i
                    
            match = re.search(r'\b([1-' + str(num_candidates) + r'])\b', output)
            if match:
                return int(match.group(1)) - 1
                
            return 0

        except Exception as e:
            print(f"Setwise Logits LLM Error (attempt {attempt+1}/3): {e}")
            await asyncio.sleep(1)

    return 0


async def setwise_heapify_down(arr: List[RetrievedSnippet], n: int, i: int, query: str, c: int = 8, model_name: str = "Qwen/Qwen2.5-32B-Instruct-AWQ"):
    while True:
        candidates_indices = [i]
        for child_offset in range(1, c + 1):
            child_idx = c * i + child_offset
            if child_idx < n:
                candidates_indices.append(child_idx)
        
        if len(candidates_indices) == 1:
            break
            
        candidates = [arr[idx] for idx in candidates_indices]
        winner_local_idx = await setwise_compare(query, candidates, model_name=model_name)
        
        if winner_local_idx == 0:
            break
            
        winner_global_idx = candidates_indices[winner_local_idx]
        arr[i], arr[winner_global_idx] = arr[winner_global_idx], arr[i]
        i = winner_global_idx


async def setwise_heapsort(query: str, arr: List[RetrievedSnippet], k: int = 8, c: int = 8, model_name: str = "Qwen/Qwen2.5-32B-Instruct-AWQ") -> List[RetrievedSnippet]:
    """
    Sorts top-k documents from arr using a c-ary Setwise Heap Sort with label logits.
    """
    n = len(arr)
    if n == 0:
        return []
        
    # 1. Build heap (bottom up)
    last_non_leaf = (n - 2) // c
    for i in range(last_non_leaf, -1, -1):
        await setwise_heapify_down(arr, n, i, query, c, model_name=model_name)
        
    # 2. Extract max k times (updated full rank sort to k=8)
    results = []
    extract_count = min(k, n)
    for i in range(extract_count):
        results.append(arr[0])
        arr[0], arr[n - 1 - i] = arr[n - 1 - i], arr[0]
        await setwise_heapify_down(arr, n - 1 - i, 0, query, c, model_name=model_name)
        
    # Return the perfectly sorted top-k elements, followed by the remaining elements in the heap
    return results + arr[:n - extract_count]


# ==============================================================================
# 5. Core Benchmark & Decomposition Execution Logic
# ==============================================================================

async def run_strategy(
        qa_gt_list: list[QAGroundTruth],
        corpus: list[Document],
        retriever: RetrievalMethod,
        strat: Any,
        weights: list[float] | None = None,
        llm_model_name: str = "Qwen/Qwen2.5-32B-Instruct-AWQ",
        setwise_top_k: int = 8,
        setwise_c: int = 8,
        concurrency: int = 10,
) -> Tuple[
    Dict[str, DecompositionResult], DecompositionResult, Dict[int, BenchmarkResult],
    Dict[str, DecompositionResult], DecompositionResult, Dict[int, BenchmarkResult]
]:
    """
    Executes benchmark run with two stages:
      - Stage 1: DocName + Legal-HyDE initial retrieval
      - Stage 2: Setwise Reranking with Qwen2.5-32B-Instruct AWQ via label logits
    Returns decomposition and IR/CRUX metrics for BOTH Stage 1 and Stage 2 for rigorous comparison.
    """
    for document in tqdm(corpus, desc="Ingesting documents"):
        await retriever.ingest_document(document)
    await retriever.sync_all_documents()

    final_k_values = strat.rerank_top_k
    if not final_k_values:
        raise ValueError("No 'rerank_top_k' list found in the strategy config.")

    # Storage for full results
    # (idx, qa_gt, dataset_name, stage1_snippets, stage2_snippets, crux_stage1, crux_stage2)
    full_query_results = []

    print(f"\nExecuting {len(qa_gt_list)} queries through 2-Stage Retrieval Pipeline...")
    print(f"  Stage 1: DocName + Legal-HyDE retrieval (top 256)")
    print(f"  Stage 2: Setwise Heap Sort Reranking (top {setwise_top_k} extracted from 64, c={setwise_c}, model={llm_model_name})")
    stats_tracker.start_timer('query_processing')

    query_semaphore = asyncio.Semaphore(concurrency)

    async def run_query(qa_gt: QAGroundTruth) -> Tuple[QAGroundTruth, str, List[RetrievedSnippet], List[RetrievedSnippet], Dict[int, Dict[str, float]], Dict[int, Dict[str, float]]]:
        async with query_semaphore:
            dataset_name = "privacy_qa"
            valid_datasets = ["privacy_qa", "maud", "cuad", "contractnli"]
            for tag in qa_gt.tags:
                if tag in valid_datasets:
                    dataset_name = tag
                    break
            
            try:
                # --- STAGE 1: DocName + Legal-HyDE First-Stage Retrieval ---
                # hypothesis = await generate_legal_context_hypothesis(qa_gt.query, dataset_name)
                hypothesis = await generate_legal_context_hypothesis(qa_gt.query)
                combined_query = f"{qa_gt.query}\n\n{hypothesis}"
                query_response = await retriever.query(combined_query)
                first_stage_snippets = query_response.retrieved_snippets

                # --- STAGE 2: Setwise Logits Reranking (Top 8 extracted from 64) ---
                top_64_reranked = await setwise_heapsort(
                    qa_gt.query, 
                    first_stage_snippets[:64], 
                    k=setwise_top_k, 
                    c=setwise_c, 
                    model_name=llm_model_name
                )
                second_stage_snippets = top_64_reranked + first_stage_snippets[64:]

            except Exception as e:
                print(f"Error executing query '{qa_gt.query[:50]}...': {e}")
                first_stage_snippets = []
                second_stage_snippets = []
                
        # Evaluate CRUX for both stages
        try:
            crux_stage1 = evaluate_crux_deterministic(qa_gt, first_stage_snippets, final_k_values)
        except Exception as e:
            print(f"Error evaluating Stage 1 CRUX: {e}")
            crux_stage1 = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}

        try:
            crux_stage2 = evaluate_crux_deterministic(qa_gt, second_stage_snippets, final_k_values)
        except Exception as e:
            print(f"Error evaluating Stage 2 CRUX: {e}")
            crux_stage2 = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}
            
        return qa_gt, dataset_name, first_stage_snippets, second_stage_snippets, crux_stage1, crux_stage2

    full_query_results_ordered = [None] * len(qa_gt_list)

    async def _wrap_run_query(idx, qa_gt):
        full_query_results_ordered[idx] = await run_query(qa_gt)

    wrapped_tasks = [_wrap_run_query(i, qa_gt) for i, qa_gt in enumerate(qa_gt_list)]

    for future in tqdm(asyncio.as_completed(wrapped_tasks), total=len(wrapped_tasks), desc="Running 2-Stage Retrieval"):
        await future

    full_query_results = full_query_results_ordered

    await retriever.cleanup()
    stats_tracker.stop_timer('query_processing')

    # ==========================================================================
    # Process Decomposition for Both Stages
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
    # Process Standard IR & CRUX Results for Both Stages
    # ==========================================================================
    stage1_results_by_k: Dict[int, BenchmarkResult] = {}
    stage2_results_by_k: Dict[int, BenchmarkResult] = {}

    for k in final_k_values:
        qa_results_s1 = []
        qa_results_s2 = []

        for qa_gt, _, s1_snippets, s2_snippets, crux_s1, crux_s2 in full_query_results:
            qa_results_s1.append(
                QAResult(
                    qa_gt=qa_gt,
                    retrieved_snippets=s1_snippets[:k],
                    crux_coverage=crux_s1[k]["coverage"],
                    crux_alpha_ndcg=crux_s1[k]["alpha_ndcg"],
                    crux_density=crux_s1[k]["density"],
                )
            )
            qa_results_s2.append(
                QAResult(
                    qa_gt=qa_gt,
                    retrieved_snippets=s2_snippets[:k],
                    crux_coverage=crux_s2[k]["coverage"],
                    crux_alpha_ndcg=crux_s2[k]["alpha_ndcg"],
                    crux_density=crux_s2[k]["density"],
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


# ==============================================================================
# 6. Data Loading Boilerplate
# ==============================================================================

benchmark_name_to_weight = {"privacy_qa": 0.25, "contractnli": 0.25, "maud": 0.25, "cuad": 0.25}

def setup_and_load_data(max_tests, sort_by_doc, seed, use_mini_dataset, use_stripped_dataset=True):
    all_tests, weights, used_doc_paths = [], [], set()

    for dataset_name, weight in benchmark_name_to_weight.items():
        base_dir = "./legalbenchragmini" if use_mini_dataset else "./data"
        if use_stripped_dataset:
            bench_dir = "benchmark_stripped" if use_mini_dataset else "benchmarks_stripped"
        else:
            bench_dir = "benchmark" if use_mini_dataset else "benchmarks"
        benchmark_file = f"{base_dir}/{bench_dir}/{dataset_name}.json"
        
        if not os.path.exists(benchmark_file):
            if use_stripped_dataset:
                raise FileNotFoundError(
                    f"Stripped benchmark file not found at '{benchmark_file}'. "
                    f"Please run `python benchmarks/legalbenchrag/prepare_stripped_benchmarks.py` first."
                )
            continue

        with open(benchmark_file, encoding='utf-8') as f:
            tests = Benchmark.model_validate_json(f.read()).tests

        for test in tests:
            ignore_prefix = f"{dataset_name}/"
            for snippet in test.snippets:
                snippet.orig_file_path = snippet.file_path
                snippet.file_path = sanitize_filename(snippet.file_path, ignore_dirs=ignore_prefix)

        sampled_tests = tests
        if 0 < max_tests < len(tests):
            if sort_by_doc:
                tests = sorted(tests, key=lambda t: t.snippets[0].file_path if t.snippets else "")
            else:
                random.seed(seed if seed is not None else dataset_name + str(max_tests))
                random.shuffle(tests)
            sampled_tests = tests[:max_tests]

        for t in sampled_tests:
            for s in t.snippets:
                used_doc_paths.add(s.file_path)
            t.tags = [dataset_name]

        all_tests.extend(sampled_tests)
        if sampled_tests:
            weights.extend([weight / len(sampled_tests)] * len(sampled_tests))

    corpus, loaded_paths = [], set()
    for doc_path in sorted(list(used_doc_paths)):
        full_path = f"./legalbenchragmini/corpus/{doc_path}" if use_mini_dataset else f"./data/corpus/{doc_path}"
        if not os.path.exists(full_path):
            continue
        with open(full_path, encoding='utf-8') as f:
            content = f.read()
            if content.strip():
                corpus.append(Document(file_path=doc_path, content=content))
                loaded_paths.add(doc_path)

    final_tests, final_weights = [], []
    for i, test in enumerate(all_tests):
        if all(s.file_path in loaded_paths for s in test.snippets):
            final_tests.append(test)
            final_weights.append(weights[i])

    return corpus, final_tests, final_weights


def create_summary_row(idx: int, config_path: str, strategy: Any, result: BenchmarkResult, top_k: int, stage_name: str) -> Dict[str, Any]:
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
        "embedding_model_name": strategy.embedding_model.model,
        "embedding_top_k": strategy.embedding_top_k,
        "rerank_top_k": top_k,
    }

    if isinstance(strategy, BaselineRetrievalStrategy):
        row.update({"method": "baseline"})
    elif isinstance(strategy, HybridStrategy):
        row.update({"method": "hybrid", "bm25_top_k": strategy.bm25_top_k, "fusion_top_k": strategy.fusion_top_k})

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


# ==============================================================================
# 7. Main Orchestrator
# ==============================================================================

async def main(args):
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("bm25s").setLevel(logging.WARNING)

    if getattr(args, 'cache_name', None):
        set_ai_cache_name(args.cache_name)

    # Configure vLLM client endpoint
    global local_llm_client
    local_llm_client = AsyncOpenAI(
        base_url=args.vllm_base_url,
        api_key=os.environ.get("VLLM_API_KEY", "local-key")
    )

    start_time = datetime.now()
    use_stripped = not getattr(args, 'use_original_dataset', False)
    dataset_mode_str = "STRIPPED (document hints removed)" if use_stripped else "ORIGINAL (with document hints)"

    print(f"\n================================================================================")
    print(f"DocName + Legal-HyDE + Qwen2.5-32B-Instruct AWQ Setwise Logits Benchmark")
    print(f"Dataset Mode: {dataset_mode_str}")
    print(f"LLM Model:    {args.llm_model_name} (via {args.vllm_base_url})")
    print(f"Full Rank:    Top-{args.setwise_top_k} from 64 (c={args.setwise_c})")
    print(f"================================================================================\n")

    stats_tracker.start_timer('overall_run')
    corpus, tests, weights = setup_and_load_data(
        args.max_tests_per_benchmark,
        args.sort_by_document,
        args.seed,
        args.use_mini_dataset,
        use_stripped_dataset=use_stripped
    )
    print(f"Loaded {len(corpus)} documents and {len(tests)} test queries.")

    run_name = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    results_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(results_dir, exist_ok=True)
    sys.stdout = OutputLogger(os.path.join(results_dir, "benchmark_report.txt"))

    all_decomp_rows = []
    summary_rows = []

    for i, config_path in enumerate(args.retrieval_configs):
        print(f"\n==============================================")
        print(f"--- Running Config {i + 1}/{len(args.retrieval_configs)}: {config_path} ---")

        strategy = load_strategy_from_file(config_path)

        # Force retrieval to 256 for first stage
        if hasattr(strategy, 'embedding_top_k'):
            strategy.embedding_top_k = 256
        if isinstance(strategy, HybridStrategy):
            strategy.fusion_top_k = 256
            strategy.bm25_top_k = 256

        retriever = create_retriever(strategy, db_name=getattr(args, 'cache_name', None))

        # Execute 2-stage pipeline
        (
            s1_decomp_ds, s1_decomp_overall, s1_results_by_k,
            s2_decomp_ds, s2_decomp_overall, s2_results_by_k,
        ) = await run_strategy(
            tests,
            corpus,
            retriever,
            strat=strategy,
            weights=weights,
            llm_model_name=args.llm_model_name,
            setwise_top_k=args.setwise_top_k,
            setwise_c=args.setwise_c,
            concurrency=args.concurrency,
        )

        # ----------------------------------------------------------------------
        # Print Decomposition Tables
        # ----------------------------------------------------------------------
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
        print(f"--- [Stage 2: Second-Stage (Qwen2.5-32B Setwise Logits Reranked)] Decomposition for {os.path.basename(config_path)} ---")
        print(f"{'Dataset':<15} | {'Gold spans':<10} | {'Gold in top-256':<15} | {'Gold absent':<12} | {'Below top-4':<12} | {'Below top-8':<12} | {'Below top-16':<12}")
        print("-" * 100)
        for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
            r = s2_decomp_overall if name == "Overall" else s2_decomp_ds.get(name)
            if not r or r.total_gold_spans == 0:
                continue
            print(f"{name:<15} | {r.total_gold_spans:<10} | {r.gold_in_top_256:<15} | {r.gold_absent:<12} | {r.gold_buried_below[4]:<12} | {r.gold_buried_below[8]:<12} | {r.gold_buried_below[16]:<12}")
            row = {
                "stage": "Stage 2 (Qwen2.5-32B Setwise Logits Reranked)",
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

        # Save gold ranks for CDF comparison
        config_basename = os.path.basename(config_path)
        ranks_file = os.path.join(results_dir, f"gold_ranks_{config_basename}.json")
        ranks_payload = {
            "stage1": {ds: (s1_decomp_overall if ds == "Overall" else s1_decomp_ds[ds]).gold_ranks for ds in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"] if ds == "Overall" or ds in s1_decomp_ds},
            "stage2": {ds: (s2_decomp_overall if ds == "Overall" else s2_decomp_ds[ds]).gold_ranks for ds in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"] if ds == "Overall" or ds in s2_decomp_ds},
        }
        import json
        with open(ranks_file, "w") as f:
            json.dump(ranks_payload, f)

        # ----------------------------------------------------------------------
        # Print IR and CRUX Metrics
        # ----------------------------------------------------------------------
        for k in strategy.rerank_top_k:
            r1 = s1_results_by_k[k]
            r2 = s2_results_by_k[k]

            print(f"\n--- Metrics Comparison for Top-k = {k} ---")
            print(f"  Recall:        Stage 1 = {100 * r1.avg_recall:6.2f}%  -->  Stage 2 = {100 * r2.avg_recall:6.2f}%  (Δ {100*(r2.avg_recall - r1.avg_recall):+5.2f}%)")
            print(f"  Precision:     Stage 1 = {100 * r1.avg_precision:6.2f}%  -->  Stage 2 = {100 * r2.avg_precision:6.2f}%  (Δ {100*(r2.avg_precision - r1.avg_precision):+5.2f}%)")
            print(f"  F1-Score:      Stage 1 = {100 * r1.avg_f1_score:6.2f}%  -->  Stage 2 = {100 * r2.avg_f1_score:6.2f}%  (Δ {100*(r2.avg_f1_score - r1.avg_f1_score):+5.2f}%)")
            print(f"  CRUX Coverage: Stage 1 = {r1.avg_crux_coverage:6.4f}   -->  Stage 2 = {r2.avg_crux_coverage:6.4f}   (Δ {r2.avg_crux_coverage - r1.avg_crux_coverage:+6.4f})")
            print(f"  CRUX a-nDCG:   Stage 1 = {r1.avg_crux_alpha_ndcg:6.4f}   -->  Stage 2 = {r2.avg_crux_alpha_ndcg:6.4f}   (Δ {r2.avg_crux_alpha_ndcg - r1.avg_crux_alpha_ndcg:+6.4f})")
            print(f"  CRUX Density:  Stage 1 = {r1.avg_crux_density:6.4f}   -->  Stage 2 = {r2.avg_crux_density:6.4f}   (Δ {r2.avg_crux_density - r1.avg_crux_density:+6.4f})")

            # Save detailed JSONs
            cfg_name, _ = os.path.splitext(os.path.basename(config_path))
            with open(os.path.join(results_dir, f"{i}_{cfg_name}_stage1_k{k}.json"), "w", encoding='utf-8') as f:
                f.write(r1.model_dump_json(indent=2))
            with open(os.path.join(results_dir, f"{i}_{cfg_name}_stage2_k{k}.json"), "w", encoding='utf-8') as f:
                f.write(r2.model_dump_json(indent=2))

            summary_rows.append(create_summary_row(i, config_path, strategy, r1, k, "Stage 1 (Initial Retrieval)"))
            summary_rows.append(create_summary_row(i, config_path, strategy, r2, k, "Stage 2 (Setwise Logits Reranked)"))

    # Save summary tables
    if all_decomp_rows:
        df_decomp = pd.DataFrame(all_decomp_rows)
        decomp_path = os.path.join(results_dir, "decomposition_comparison.csv")
        df_decomp.to_csv(decomp_path, index=False)
        print(f"\nDecomposition comparison saved to: {decomp_path}")

    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        summary_path = os.path.join(results_dir, "results_summary.csv")
        df_summary.to_csv(summary_path, index=False)
        print(f'Overall Benchmark summary saved to: "{summary_path}"')

    stats_tracker.stop_timer('overall_run')
    stats_path = os.path.join(results_dir, "stats.txt")
    with open(stats_path, "w", encoding='utf-8') as f:
        f.write(stats_tracker.report())

    print(f"\nAll experiments finished. Results saved in: {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LegalBench-RAG DocName + Legal-HyDE + Setwise Logits Reranker")
    parser.add_argument("--retrieval-configs", "-rc", nargs='+', required=True, help="Retrieval configs (JSON)")
    parser.add_argument("--results-dir", default="./results/docname_legal_hyde_setwise_logits", help="Results folder")
    parser.add_argument("--max-tests-per-benchmark", "-m", type=int, default=-1, help="Max test queries per benchmark (-1 for all)")
    parser.add_argument("--sort-by-document", action="store_true", help="Sort tests by document")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use-mini-dataset", action="store_true", help="Use mini-dataset")
    parser.add_argument("--use-original-dataset", action="store_true", help="Use original benchmark dataset with document preambles (default is stripped copy)")
    parser.add_argument("--use-stripped-dataset", action="store_true", default=True, help="Explicitly use stripped benchmark dataset copy (default: True)")
    parser.add_argument("--cache-name", type=str, default=None, help="Embedding SQLite cache name")
    parser.add_argument("--llm-model-name", type=str, default="Qwen/Qwen2.5-32B-Instruct-AWQ", help="LLM model name on vLLM server")
    parser.add_argument("--vllm-base-url", type=str, default="http://localhost:8000/v1", help="vLLM server API base URL")
    parser.add_argument("--setwise-top-k", type=int, default=8, help="Number of items to extract from heap (default: 8)")
    parser.add_argument("--setwise-c", type=int, default=8, help="Heap branching factor c (default: 8)")
    parser.add_argument("--concurrency", type=int, default=10, help="Query concurrency limit (default: 10)")

    args = parser.parse_args()

    os.environ["OPENAI_API_KEY"] = credentials.ai.openai_api_key.get_secret_value()
    os.environ["COHERE_API_KEY"] = credentials.ai.cohere_api_key.get_secret_value()

    asyncio.run(main(args))
