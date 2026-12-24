import argparse
import asyncio
import json
import logging
import math
import os
import pathlib
import random
import sys
from datetime import datetime
from functools import cached_property
from typing import Any, Dict, List, Tuple

import pandas as pd
from pydantic import BaseModel, computed_field, model_validator
from tqdm import tqdm
from typing_extensions import Self

# Ensure local src is prioritized over installed package
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent / "src"))

use_mini = "--use-mini-dataset" in sys.argv
if use_mini:
    os.environ["SAC_CACHE_DIR"] = str(pathlib.Path.cwd() / "data" / "cache_mini")
    os.environ["SAC_SUMMARIES_DIR"] = str(pathlib.Path.cwd() / "data" / "summary_mini")

from sac_rag.data_models import Benchmark, Document, QAGroundTruth, RetrievalMethod, RetrievedSnippet
from sac_rag.methods.baseline import BaselineRetrievalMethod, BaselineRetrievalStrategy, EmbeddingInfo, serialize_f32
from sac_rag.methods.hybrid import HybridStrategy
from sac_rag.utils.ai import AIEmbeddingType, ai_embedding, set_ai_cache_name
from sac_rag.utils.chunking import get_chunks
from sac_rag.utils.config_loader import load_strategy_from_file
from sac_rag.utils.credentials import credentials
from sac_rag.utils.hyde import generate_legal_hypothesis
from sac_rag.utils.retriever_factory import create_retriever
from sac_rag.utils.stats_tracker import stats_tracker
from sac_rag.utils.utils import sanitize_filename

import sqlite3
import sqlite_vec
import sac_rag.utils.retriever_factory


# --- HuggingFace CrossEncoder Reranker (BAAI/bge-reranker-v2-m3) ---
class HFCrossEncoder:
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


cross_encoder_model: HFCrossEncoder | None = None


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

        idcg = sum(1.0 / math.log2(r + 2) for r in range(min(k, len(gt_snippets))))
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
            dcg += ng / math.log2(r_idx + 2)

        alpha_ndcg = dcg / idcg if idcg > 0 else 0.0
        crux_metrics_by_k[k] = {"coverage": coverage, "alpha_ndcg": alpha_ndcg, "density": density}
    return crux_metrics_by_k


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
        return sum(span[1] - span[0] for spans in merged_retrieved_by_file.values() for span in spans)

    @cached_property
    def _total_relevant_length(self) -> int:
        return sum(gt.span[1] - gt.span[0] for gt in self.qa_gt.snippets)

    @computed_field
    @property
    def precision(self) -> float:
        if self._total_retrieved_length == 0:
            return 0.0
        return self._relevant_retrieved_length / self._total_retrieved_length

    @computed_field
    @property
    def recall(self) -> float:
        if self._total_relevant_length == 0:
            return 0.0
        return self._relevant_retrieved_length / self._total_relevant_length


def avg(arr: list[float]) -> float:
    return sum(arr) / len(arr) if arr else float("nan")


class BenchmarkResult(BaseModel):
    qa_result_list: list[QAResult]
    weights: list[float]

    def get_avg_recall_and_precision(self, tag_filter: str | None = None) -> tuple[float, float]:
        indices = [i for i, qa_result in enumerate(self.qa_result_list) if tag_filter is None or tag_filter in qa_result.qa_gt.tags]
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
        indices = [i for i, qa_result in enumerate(self.qa_result_list) if tag_filter is None or tag_filter in qa_result.qa_gt.tags]
        if not indices:
            return float("nan"), float("nan"), float("nan")
        filtered_results = [self.qa_result_list[i] for i in indices]
        filtered_weights = [self.weights[i] for i in indices]
        total_weight = sum(filtered_weights)
        if total_weight == 0:
            return (
                avg([r.crux_coverage for r in filtered_results]),
                avg([r.crux_alpha_ndcg for r in filtered_results]),
                avg([r.crux_density for r in filtered_results]),
            )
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
            raise ValueError("Length mismatch")
        return self


def create_summary_row(
    idx: int,
    config_path: str,
    strategy: Any,
    result: BenchmarkResult,
    top_k: int,
    stage_name: str = "Stage 2 (Reranked)",
) -> Dict[str, Any]:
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

    for benchmark_name in ["privacy_qa", "contractnli", "maud", "cuad"]:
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

        if not all_chunks:
            self.embedding_infos = []
            return

        self.embedding_infos = []
        progress_bar = tqdm(total=len(all_chunks), desc="DocNameBaseline: Processing Embeddings", ncols=100)

        def progress_callback():
            if progress_bar:
                progress_bar.update(1)

        # ====== THE DOCNAME INJECTION ======
        chunk_contents = [
            f"Document Name: {os.path.basename(chunk.file_path)}\n\n{chunk.content}"
            for chunk in all_chunks
        ]

        embeddings = await ai_embedding(
            self.retrieval_strategy.embedding_model,
            chunk_contents,
            AIEmbeddingType.DOCUMENT,
            callback=progress_callback,
        )

        if progress_bar:
            progress_bar.close()

        if self.sqlite_db is None:
            if os.path.exists(self.sqlite_db_file_path):
                os.remove(self.sqlite_db_file_path)
            self.sqlite_db = sqlite3.connect(self.sqlite_db_file_path, check_same_thread=False)
            self.sqlite_db.enable_load_extension(True)
            sqlite_vec.load(self.sqlite_db)
            self.sqlite_db.enable_load_extension(False)
            self.sqlite_db.execute(f"PRAGMA mmap_size = {3 * 1024 * 1024 * 1024}")
            if embeddings:
                self.sqlite_db.execute(f"CREATE VIRTUAL TABLE vec_items USING vec0(embedding float[{len(embeddings[0])}])")

        if not embeddings:
            return

        with self.sqlite_db:
            for i, emb in enumerate(embeddings):
                self.sqlite_db.execute("INSERT INTO vec_items(rowid, embedding) VALUES (?, ?)", (i + 1, serialize_f32(emb)))
                chunk = all_chunks[i]
                self.embedding_infos.append(
                    EmbeddingInfo(document_id=chunk.file_path, span=chunk.span, processed_content=chunk_contents[i])
                )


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
            self.gold_ranks.append(257)
        else:
            self.gold_in_top_256 += 1
            self.gold_ranks.append(rank)
            for k in self.gold_buried_below.keys():
                if rank > k:
                    self.gold_buried_below[k] += 1

    def get_mrr(self) -> float:
        if not self.gold_ranks:
            return 0.0
        return sum(1.0 / r for r in self.gold_ranks if r <= 256) / len(self.gold_ranks)


def check_overlap(chunk_span, gt_span):
    overlap_start = max(chunk_span[0], gt_span[0])
    overlap_end = min(chunk_span[1], gt_span[1])
    return overlap_end > overlap_start


def compute_decomposition_for_results(
    results: list,
    snippets_idx: int,
) -> Tuple[Dict[str, DecompositionResult], DecompositionResult]:
    dataset_results = {name: DecompositionResult(name) for name in ["contractnli", "maud", "cuad", "privacy_qa"]}
    overall_result = DecompositionResult("Overall")

    for entry in results:
        qa_gt = entry[0]
        dataset_name = entry[1]
        top_256 = entry[snippets_idx][:256]
        for gt in qa_gt.snippets:
            found_rank = -1
            for rank_idx, chunk in enumerate(top_256):
                if chunk.file_path == gt.file_path and check_overlap(chunk.span, gt.span):
                    found_rank = rank_idx + 1  # 1-indexed rank
                    break
            if dataset_name in dataset_results:
                dataset_results[dataset_name].add_snippet_result(found_rank)
            overall_result.add_snippet_result(found_rank)

    return dataset_results, overall_result


def build_results_by_k(
    results: list,
    final_k_values: list[int],
    snippets_idx: int,
    crux_idx: int,
    weights: list[float] | None,
) -> Dict[int, BenchmarkResult]:
    results_by_k: Dict[int, BenchmarkResult] = {}
    for k in final_k_values:
        qa_results_for_k = []
        for entry in results:
            qa_gt = entry[0]
            sliced_snippets = entry[snippets_idx][:k]
            metrics_for_k = entry[crux_idx].get(k, {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0})
            qa_results_for_k.append(
                QAResult(
                    qa_gt=qa_gt,
                    retrieved_snippets=sliced_snippets,
                    crux_coverage=metrics_for_k["coverage"],
                    crux_alpha_ndcg=metrics_for_k["alpha_ndcg"],
                    crux_density=metrics_for_k["density"],
                )
            )
        results_by_k[k] = BenchmarkResult(
            qa_result_list=qa_results_for_k,
            weights=weights if weights is not None else [1.0] * len(qa_results_for_k),
        )
    return results_by_k


async def run_strategy(
    qa_gt_list,
    corpus,
    retriever,
    strat,
    use_docname_hyde=False,
    weights=None,
    rerank_window: int | None = None,
    concurrency: int = 10,
):
    for document in tqdm(corpus, desc="Ingesting documents"):
        await retriever.ingest_document(document)
    await retriever.sync_all_documents()

    final_k_values = strat.rerank_top_k
    if not final_k_values:
        raise ValueError("No 'rerank_top_k' list found in the strategy config.")

    print(f"Executing {len(qa_gt_list)} queries through 2-Stage Retrieval + CrossEncoder Reranker...")
    query_semaphore = asyncio.Semaphore(concurrency)
    # Serialize GPU inference for the CrossEncoder reranker to prevent CUDA OOM
    cross_encoder_lock = asyncio.Lock()

    async def run_query(qa_gt):
        async with query_semaphore:
            dataset_name = "privacy_qa"
            valid_datasets = ["privacy_qa", "maud", "cuad", "contractnli"]
            for tag in qa_gt.tags:
                if tag in valid_datasets:
                    dataset_name = tag
                    break

            first_stage_snippets: List[RetrievedSnippet] = []
            second_stage_snippets: List[RetrievedSnippet] = []

            try:
                # Stage 1: Initial Retrieval (Standard RAG / SAC / Hybrid / optional DocName+HyDE)
                if use_docname_hyde:
                    hypothesis = await generate_legal_hypothesis(qa_gt.query, dataset_name)
                    combined_query = f"{qa_gt.query}\n\n{hypothesis}"
                    query_response = await retriever.query(combined_query)
                else:
                    query_response = await retriever.query(qa_gt.query)
                first_stage_snippets = query_response.retrieved_snippets

                # Stage 2: Generic CrossEncoder Reranker (BAAI/bge-reranker-v2-m3)
                if not first_stage_snippets or cross_encoder_model is None:
                    second_stage_snippets = list(first_stage_snippets)
                else:
                    if rerank_window is not None and rerank_window > 0:
                        candidates = list(first_stage_snippets[:rerank_window])
                        tail = list(first_stage_snippets[rerank_window:])
                    else:
                        candidates = list(first_stage_snippets)
                        tail = []

                    cross_inp = [[qa_gt.query, chunk.full_chunk_text] for chunk in candidates]
                    async with cross_encoder_lock:
                        scores = await asyncio.to_thread(cross_encoder_model.predict, cross_inp)

                    scored_snippets = list(zip(candidates, scores))
                    scored_snippets.sort(key=lambda x: x[1], reverse=True)
                    second_stage_snippets = [snippet for snippet, _ in scored_snippets] + tail

            except Exception as e:
                print(f"Error executing query '{qa_gt.query[:50]}...': {e}")
                if not second_stage_snippets:
                    second_stage_snippets = list(first_stage_snippets)

            try:
                crux_stage1 = evaluate_crux_deterministic(qa_gt, first_stage_snippets, final_k_values)
            except Exception:
                crux_stage1 = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}

            try:
                crux_stage2 = evaluate_crux_deterministic(qa_gt, second_stage_snippets, final_k_values)
            except Exception:
                crux_stage2 = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}

            return qa_gt, dataset_name, first_stage_snippets, second_stage_snippets, crux_stage1, crux_stage2

    results = [None] * len(qa_gt_list)

    async def _wrap_run_query(idx, qa_gt):
        results[idx] = await run_query(qa_gt)

    wrapped_tasks = [_wrap_run_query(i, qa_gt) for i, qa_gt in enumerate(qa_gt_list)]

    for future in tqdm(asyncio.as_completed(wrapped_tasks), total=len(wrapped_tasks), desc="Running queries"):
        await future

    await retriever.cleanup()

    # Decomposition for both Stage 1 and Stage 2
    s1_dataset_results, s1_overall_result = compute_decomposition_for_results(results, snippets_idx=2)
    s2_dataset_results, s2_overall_result = compute_decomposition_for_results(results, snippets_idx=3)

    # IR & CRUX per K for both Stage 1 and Stage 2
    s1_results_by_k = build_results_by_k(results, final_k_values, snippets_idx=2, crux_idx=4, weights=weights)
    s2_results_by_k = build_results_by_k(results, final_k_values, snippets_idx=3, crux_idx=5, weights=weights)

    return (
        s1_dataset_results, s1_overall_result, s1_results_by_k,
        s2_dataset_results, s2_overall_result, s2_results_by_k,
    )


benchmark_name_to_weight = {
    "privacy_qa": 0.25, "contractnli": 0.25, "maud": 0.25, "cuad": 0.25
}


def setup_and_load_data(max_tests, sort_by_doc, seed, use_mini_dataset):
    all_tests, weights, used_doc_paths = [], [], set()

    for dataset_name, weight in benchmark_name_to_weight.items():
        base_dir = "./legalbenchragmini" if use_mini_dataset else "./data"
        bench_dir = "benchmark" if use_mini_dataset else "benchmarks"
        benchmark_file = f"{base_dir}/{bench_dir}/{dataset_name}.json"
        if not os.path.exists(benchmark_file):
            print(f"Warning: Benchmark file not found: {benchmark_file}. Skipping.")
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


async def main(args):
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("bm25s").setLevel(logging.WARNING)
    if getattr(args, 'cache_name', None):
        set_ai_cache_name(args.cache_name)

    start_time = datetime.now()

    run_name = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    results_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(results_dir, exist_ok=True)

    sys.stdout = OutputLogger(os.path.join(results_dir, "decomposition_reranker_report.txt"))

    # Pre-load the HuggingFace CrossEncoder model once before the concurrent loops start
    global cross_encoder_model
    cross_encoder_model = HFCrossEncoder(args.reranker_model, max_length=args.reranker_max_length)

    corpus, tests, weights = setup_and_load_data(
        args.max_tests_per_benchmark, args.sort_by_document, args.seed, args.use_mini_dataset
    )

    all_csv_rows = []
    summary_rows = []

    for i, config_path in enumerate(args.retrieval_configs):
        print(f"\n==============================================")
        print(f"--- Running Config {i + 1}/{len(args.retrieval_configs)}: {config_path} ---")

        use_docname_hyde = (
            "docname" in config_path.lower()
            or "hyde" in config_path.lower()
            or getattr(args, 'force_docname_hyde', False)
        )

        if use_docname_hyde:
            print("Detected DocName/HyDE config. Applying overrides...")
            sac_rag.utils.retriever_factory.BaselineRetrievalMethod = DocNameBaselineRetrievalMethod
        else:
            sac_rag.utils.retriever_factory.BaselineRetrievalMethod = BaselineRetrievalMethod

        strategy = load_strategy_from_file(config_path)

        # FORCE RETRIEVAL TO 256
        print("Forcing retrieval to fetch K=256 candidates...")
        if hasattr(strategy, 'embedding_top_k'):
            strategy.embedding_top_k = max(strategy.embedding_top_k, 256)
        if isinstance(strategy, HybridStrategy):
            strategy.fusion_top_k = max(strategy.fusion_top_k, 256)
            strategy.bm25_top_k = max(strategy.bm25_top_k, 256)

        retriever = create_retriever(strategy, db_name=getattr(args, 'cache_name', None))

        (
            s1_dataset_results, s1_overall_result, s1_results_by_k,
            s2_dataset_results, s2_overall_result, s2_results_by_k,
        ) = await run_strategy(
            tests,
            corpus,
            retriever,
            strat=strategy,
            use_docname_hyde=use_docname_hyde,
            weights=weights,
            rerank_window=args.rerank_window,
            concurrency=args.concurrency,
        )

        config_basename = os.path.basename(config_path)
        config_stem, _ = os.path.splitext(config_basename)

        # ------------------------------------------------------------------
        # Stage 1 Decomposition Table
        # ------------------------------------------------------------------
        print(f"\n--- [Stage 1: Initial Retrieval] Decomposition for {config_basename} ---")
        print(
            f"{'Dataset':<15} | {'Gold spans':<10} | {'Gold in top-256':<15} | {'Gold absent':<12} | "
            f"{'Below top-4':<12} | {'Below top-8':<12} | {'Below top-16':<12} | {'MRR@256':<8}"
        )
        print("-" * 112)

        for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
            r1 = s1_overall_result if name == "Overall" else s1_dataset_results.get(name)
            if not r1 or r1.total_gold_spans == 0:
                continue

            print(
                f"{name:<15} | {r1.total_gold_spans:<10} | {r1.gold_in_top_256:<15} | "
                f"{r1.gold_absent:<12} | {r1.gold_buried_below[4]:<12} | "
                f"{r1.gold_buried_below[8]:<12} | {r1.gold_buried_below[16]:<12} | {r1.get_mrr():<8.4f}"
            )

            row1 = {
                "stage": "Stage 1 (Initial Retrieval)",
                "config": config_basename,
                "dataset": name,
                "total_gold_spans": r1.total_gold_spans,
                "gold_in_top_256": r1.gold_in_top_256,
                "candidate_recall_256": round(r1.gold_in_top_256 / r1.total_gold_spans, 4) if r1.total_gold_spans > 0 else 0,
                "gold_absent (Generation Failure)": r1.gold_absent,
                "mrr_256": round(r1.get_mrr(), 4),
            }
            for k_cut in [1, 2, 4, 8, 16, 32, 64, 128]:
                row1[f"gold_buried_below_{k_cut}"] = r1.gold_buried_below.get(k_cut, 0)
            all_csv_rows.append(row1)

        # ------------------------------------------------------------------
        # Stage 2 Decomposition Table (Reranked + Stage 1 -> Stage 2 Deltas)
        # ------------------------------------------------------------------
        print(f"\n--- [Stage 2: {args.reranker_model} Reranked] Decomposition for {config_basename} ---")
        print(
            f"{'Dataset':<15} | {'Gold spans':<10} | {'Gold in top-256':<15} | {'Gold absent':<12} | "
            f"{'Below top-4':<12} | {'Below top-8':<12} | {'Below top-16':<12} | {'MRR@256':<8}"
        )
        print("-" * 112)

        for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
            r1 = s1_overall_result if name == "Overall" else s1_dataset_results.get(name)
            r2 = s2_overall_result if name == "Overall" else s2_dataset_results.get(name)
            if not r2 or r2.total_gold_spans == 0:
                continue

            print(
                f"{name:<15} | {r2.total_gold_spans:<10} | {r2.gold_in_top_256:<15} | "
                f"{r2.gold_absent:<12} | {r2.gold_buried_below[4]:<12} | "
                f"{r2.gold_buried_below[8]:<12} | {r2.gold_buried_below[16]:<12} | {r2.get_mrr():<8.4f}"
            )

            row2 = {
                "stage": f"Stage 2 ({args.reranker_model} Reranked)",
                "config": config_basename,
                "dataset": name,
                "total_gold_spans": r2.total_gold_spans,
                "gold_in_top_256": r2.gold_in_top_256,
                "candidate_recall_256": round(r2.gold_in_top_256 / r2.total_gold_spans, 4) if r2.total_gold_spans > 0 else 0,
                "gold_absent (Generation Failure)": r2.gold_absent,
                "mrr_256": round(r2.get_mrr(), 4),
            }
            for k_cut in [1, 2, 4, 8, 16, 32, 64, 128]:
                row2[f"gold_buried_below_{k_cut}"] = r2.gold_buried_below.get(k_cut, 0)
                if r1:
                    row2[f"delta_below_{k_cut}"] = r2.gold_buried_below.get(k_cut, 0) - r1.gold_buried_below.get(k_cut, 0)
            all_csv_rows.append(row2)

        # Save Stage 1 vs Stage 2 rank-miss comparison CSV
        rank_miss_rows = [
            {
                "config": config_basename,
                "dataset": name,
                **{
                    f"s1_below_top_{k_cut}": (s1_overall_result if name == "Overall" else s1_dataset_results[name]).gold_buried_below[k_cut]
                    for k_cut in [1, 2, 4, 8, 16, 32, 64, 128]
                },
                **{
                    f"s2_below_top_{k_cut}": (s2_overall_result if name == "Overall" else s2_dataset_results[name]).gold_buried_below[k_cut]
                    for k_cut in [1, 2, 4, 8, 16, 32, 64, 128]
                },
                **{
                    f"delta_below_top_{k_cut}": (
                        (s2_overall_result if name == "Overall" else s2_dataset_results[name]).gold_buried_below[k_cut]
                        - (s1_overall_result if name == "Overall" else s1_dataset_results[name]).gold_buried_below[k_cut]
                    )
                    for k_cut in [1, 2, 4, 8, 16, 32, 64, 128]
                },
                "s1_mrr_256": round((s1_overall_result if name == "Overall" else s1_dataset_results[name]).get_mrr(), 4),
                "s2_mrr_256": round((s2_overall_result if name == "Overall" else s2_dataset_results[name]).get_mrr(), 4),
            }
            for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]
            if (s2_overall_result if name == "Overall" else s2_dataset_results.get(name))
            and (s2_overall_result if name == "Overall" else s2_dataset_results[name]).total_gold_spans > 0
        ]
        if rank_miss_rows:
            pd.DataFrame(rank_miss_rows).to_csv(
                os.path.join(results_dir, f"rank_miss_comparison_{i}_{config_stem}.csv"),
                index=False,
            )

        # Save gold ranks JSON for Stage 1 vs Stage 2 CDF comparison
        ranks_file = os.path.join(results_dir, f"gold_ranks_{config_basename}.json")
        ranks_payload = {
            "stage1": {
                ds: (s1_overall_result if ds == "Overall" else s1_dataset_results[ds]).gold_ranks
                for ds in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]
                if ds == "Overall" or ds in s1_dataset_results
            },
            "stage2": {
                ds: (s2_overall_result if ds == "Overall" else s2_dataset_results[ds]).gold_ranks
                for ds in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]
                if ds == "Overall" or ds in s2_dataset_results
            },
        }
        with open(ranks_file, "w", encoding="utf-8") as f:
            json.dump(ranks_payload, f)

        # ------------------------------------------------------------------
        # Stage 1 & Stage 2 IR + CRUX Results per K + Per-Query JSONs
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

            # Save detailed per-query JSONs for both Stage 1 and Stage 2 (needed for DRM analysis)
            with open(os.path.join(results_dir, f"{i}_{config_stem}_stage1_k{k}.json"), "w", encoding="utf-8") as f:
                f.write(r1.model_dump_json(indent=2))
            with open(os.path.join(results_dir, f"{i}_{config_stem}_k{k}.json"), "w", encoding="utf-8") as f:
                f.write(r2.model_dump_json(indent=2))

            summary_rows.append(create_summary_row(i, config_path, strategy, r1, k, stage_name="Stage 1 (Initial Retrieval)"))
            summary_rows.append(create_summary_row(i, config_path, strategy, r2, k, stage_name=f"Stage 2 ({args.reranker_model})"))

    if all_csv_rows:
        df = pd.DataFrame(all_csv_rows)
        csv_path = os.path.join(results_dir, "decomposition_summary.csv")
        df.to_csv(csv_path, index=False)
        print(f"\nDecomposition summary saved to: {csv_path}")

    if summary_rows:
        df = pd.DataFrame(summary_rows)
        summary_path = os.path.join(results_dir, "results_summary.csv")
        df.to_csv(summary_path, index=False)
        print(f'\nOverall Benchmark summary saved to: "{summary_path}"')

    print("\nAll experiments finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LegalBench-RAG Decomposition + BAAI/bge-reranker-v2-m3 Reranker.")
    parser.add_argument("--retrieval-configs", "-rc", nargs="+", required=True)
    parser.add_argument("--results-dir", default="results/decomposition_reranker")
    parser.add_argument("--max-tests-per-benchmark", "-m", type=int, default=-1)
    parser.add_argument("--sort-by-document", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use-mini-dataset", action="store_true")
    parser.add_argument("--cache-name", type=str, default=None)
    parser.add_argument("--force-docname-hyde", action="store_true", help="Force applying the DocName/HyDE logic regardless of filename")
    parser.add_argument("--reranker-model", type=str, default="BAAI/bge-reranker-v2-m3", help="HuggingFace CrossEncoder reranker model name.")
    parser.add_argument("--reranker-max-length", type=int, default=512, help="Max token length for CrossEncoder.")
    parser.add_argument("--rerank-window", type=int, default=None, help="Optional cap on top-N candidates to rerank (default: None = rerank all 256).")
    parser.add_argument("--concurrency", type=int, default=10, help="Query concurrency semaphore.")

    os.environ["OPENAI_API_KEY"] = credentials.ai.openai_api_key.get_secret_value()
    os.environ["COHERE_API_KEY"] = credentials.ai.cohere_api_key.get_secret_value()

    args = parser.parse_args()
    asyncio.run(main(args))
