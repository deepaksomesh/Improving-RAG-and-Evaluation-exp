import argparse
import asyncio
import logging
import math
import os
import random
import re
from typing import List, Tuple, Dict, Any
import pandas as pd
from pydantic import BaseModel, computed_field, model_validator
from functools import cached_property
from tqdm import tqdm
from typing_extensions import Self
from datetime import datetime
import pathlib
import sys
from openai import AsyncOpenAI

# Ensure local src is prioritized over installed package
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent / "src"))

use_mini = "--use-mini-dataset" in sys.argv
if use_mini:
    os.environ["SAC_CACHE_DIR"] = str(pathlib.Path.cwd() / "data" / "cache_mini")
    os.environ["SAC_SUMMARIES_DIR"] = str(pathlib.Path.cwd() / "data" / "summary_mini")
else:
    os.environ["SAC_CACHE_DIR"] = str(pathlib.Path.cwd() / "data" / "cache")
    os.environ["SAC_SUMMARIES_DIR"] = str(pathlib.Path.cwd() / "data" / "summaries")

from sac_rag.data_models import Benchmark, Document, QAGroundTruth, RetrievalMethod, RetrievedSnippet
from sac_rag.utils.credentials import credentials
from sac_rag.utils.config_loader import load_strategy_from_file
from sac_rag.utils.retriever_factory import create_retriever
from sac_rag.methods.baseline import BaselineRetrievalStrategy
from sac_rag.methods.hybrid import HybridStrategy
from sac_rag.utils.utils import sanitize_filename
from sac_rag.utils.stats_tracker import stats_tracker
from sac_rag.utils.ai import set_ai_cache_name

# --- Setwise LLM Client Setup ---
local_llm_client: AsyncOpenAI | None = None
local_llm_model: str = "Qwen/Qwen2.5-14B-Instruct-AWQ"

async def setwise_compare(query: str, candidates: List[RetrievedSnippet]) -> int:
    """
    Returns the index of the most relevant candidate in the candidates list using Setwise prompting.
    """
    if not candidates:
        return -1
    if len(candidates) == 1:
        return 0

    prompt = f"Given a query \"{query}\", which of the following passages is the most relevant to the query?\n\n"
    for i, candidate in enumerate(candidates):
        passage_text = candidate.full_chunk_text
        prompt += f"[{i+1}] {passage_text}\n\n"
    prompt += "Output only the passage number of the most relevant passage. Do not output anything else."

    for attempt in range(3):
        try:
            response = await local_llm_client.chat.completions.create(
                model=local_llm_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0.0
            )
            output = response.choices[0].message.content.strip()
            
            # Look for exact bracket match e.g. [2]
            for i in range(len(candidates)):
                if f"[{i+1}]" in output:
                    return i
                    
            # Fallback parsing: find the first number in the output
            match = re.search(r'\b([1-' + str(len(candidates)) + r'])\b', output)
            if match:
                return int(match.group(1)) - 1
                
            return 0

        except Exception as e:
            if attempt == 2:
                print(f"Setwise LLM Error after 3 attempts: {e}")
            await asyncio.sleep(1)

    return 0

async def setwise_heapify_down(arr: List[RetrievedSnippet], n: int, i: int, query: str, c: int = 8):
    while True:
        candidates_indices = [i]
        for child_offset in range(1, c + 1):
            child_idx = c * i + child_offset
            if child_idx < n:
                candidates_indices.append(child_idx)
        
        if len(candidates_indices) == 1:
            break
            
        candidates = [arr[idx] for idx in candidates_indices]
        winner_local_idx = await setwise_compare(query, candidates)
        
        if winner_local_idx == 0:
            break
            
        winner_global_idx = candidates_indices[winner_local_idx]
        arr[i], arr[winner_global_idx] = arr[winner_global_idx], arr[i]
        i = winner_global_idx

async def setwise_heapsort(query: str, arr: List[RetrievedSnippet], k: int, c: int = 8) -> List[RetrievedSnippet]:
    """
    Sorts top-k documents from arr using a c-ary Setwise Heap Sort.
    """
    n = len(arr)
    if n == 0:
        return []
        
    # 1. Build heap (bottom up)
    last_non_leaf = (n - 2) // c
    for i in range(last_non_leaf, -1, -1):
        await setwise_heapify_down(arr, n, i, query, c)
        
    # 2. Extract max k times
    results = []
    extract_count = min(k, n)
    for i in range(extract_count):
        results.append(arr[0])
        arr[0], arr[n - 1 - i] = arr[n - 1 - i], arr[0]
        await setwise_heapify_down(arr, n - 1 - i, 0, query, c)
        
    # Return the perfectly sorted top-k elements, followed by the remaining elements in the heap
    return results + arr[:n - extract_count]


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


# --- Pydantic Models for Benchmark Results ---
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
        if self._total_retrieved_length == 0: return 0.0
        return self._relevant_retrieved_length / self._total_retrieved_length

    @computed_field
    @property
    def recall(self) -> float:
        if self._total_relevant_length == 0: return 0.0
        return self._relevant_retrieved_length / self._total_relevant_length


def avg(arr: list[float]) -> float:
    return sum(arr) / len(arr) if arr else float("nan")


class BenchmarkResult(BaseModel):
    qa_result_list: list[QAResult]
    weights: list[float]

    def get_avg_recall_and_precision(self, tag_filter: str | None = None) -> tuple[float, float]:
        indices = [i for i, qa_result in enumerate(self.qa_result_list) if tag_filter is None or tag_filter in qa_result.qa_gt.tags]
        if not indices: return float("nan"), float("nan")
        filtered_results = [self.qa_result_list[i] for i in indices]
        filtered_weights = [self.weights[i] for i in indices]
        total_weight = sum(filtered_weights)
        if total_weight == 0: return float("nan"), float("nan")
        return (
            sum(r.recall * w for r, w in zip(filtered_results, filtered_weights)) / total_weight,
            sum(r.precision * w for r, w in zip(filtered_results, filtered_weights)) / total_weight
        )

    def get_avg_crux_metrics(self, tag_filter: str | None = None) -> tuple[float, float, float]:
        indices = [i for i, qa_result in enumerate(self.qa_result_list) if tag_filter is None or tag_filter in qa_result.qa_gt.tags]
        if not indices: return float("nan"), float("nan"), float("nan")
        filtered_results = [self.qa_result_list[i] for i in indices]
        filtered_weights = [self.weights[i] for i in indices]
        total_weight = sum(filtered_weights)
        if total_weight == 0: return float("nan"), float("nan"), float("nan")
        return (
            sum(r.crux_coverage * w for r, w in zip(filtered_results, filtered_weights)) / total_weight,
            sum(r.crux_alpha_ndcg * w for r, w in zip(filtered_results, filtered_weights)) / total_weight,
            sum(r.crux_density * w for r, w in zip(filtered_results, filtered_weights)) / total_weight
        )

    @computed_field
    @property
    def avg_precision(self) -> float: return self.get_avg_recall_and_precision()[1]
    @computed_field
    @property
    def avg_recall(self) -> float: return self.get_avg_recall_and_precision()[0]
    @computed_field
    @property
    def avg_f1_score(self) -> float:
        p, r = self.avg_precision, self.avg_recall
        return (2 * p * r) / (p + r) if (p + r) > 0 else float("nan")
    @computed_field
    @property
    def avg_crux_coverage(self) -> float: return self.get_avg_crux_metrics()[0]
    @computed_field
    @property
    def avg_crux_alpha_ndcg(self) -> float: return self.get_avg_crux_metrics()[1]
    @computed_field
    @property
    def avg_crux_density(self) -> float: return self.get_avg_crux_metrics()[2]
    @model_validator(mode="after")
    def validate_lengths(self) -> Self:
        if len(self.qa_result_list) != len(self.weights): raise ValueError("Length mismatch")
        return self


# --- Decomposition Result Classes ---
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
        if not self.gold_ranks: return 0.0
        return sum(1.0 / r for r in self.gold_ranks if r <= 256) / len(self.gold_ranks)


def check_overlap(chunk_span, gt_span):
    overlap_start = max(chunk_span[0], gt_span[0])
    overlap_end = min(chunk_span[1], gt_span[1])
    return overlap_end > overlap_start


def compute_decomposition_for_results(
    full_query_results: list,
    snippets_idx: int,
) -> Tuple[Dict[str, DecompositionResult], DecompositionResult]:
    """Computes per-dataset and overall decomposition results from query outputs."""
    dataset_results = {name: DecompositionResult(name) for name in ["contractnli", "maud", "cuad", "privacy_qa"]}
    overall_result = DecompositionResult("Overall")

    for entry in full_query_results:
        qa_gt = entry[1]
        dataset_name = entry[2]
        snippets = entry[snippets_idx]
        top_256 = snippets[:256]
        for gt in qa_gt.snippets:
            found_rank = -1
            for rank_idx, chunk in enumerate(top_256):
                if chunk.file_path == gt.file_path and check_overlap(chunk.span, gt.span):
                    found_rank = rank_idx + 1  # 1-indexed
                    break

            if dataset_name in dataset_results:
                dataset_results[dataset_name].add_snippet_result(found_rank)
            overall_result.add_snippet_result(found_rank)

    return dataset_results, overall_result


def build_results_by_k(
    full_query_results: list,
    final_k_values: list[int],
    snippets_idx: int,
    crux_idx: int,
    weights: list[float] | None,
) -> Dict[int, BenchmarkResult]:
    """Aggregates per-k QAResult and BenchmarkResult objects for a given retrieval stage."""
    results_by_k: Dict[int, BenchmarkResult] = {}
    for k in final_k_values:
        qa_results_for_k = []
        for entry in full_query_results:
            qa_gt = entry[1]
            full_retrieved_snippets = entry[snippets_idx]
            crux_metrics = entry[crux_idx]
            sliced_snippets = full_retrieved_snippets[:k]
            metrics_for_k = crux_metrics.get(k, {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0})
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


# --- Core Benchmark Execution Logic (Standard / SAC + Setwise Reranker) ---
async def run_strategy(
        qa_gt_list: list[QAGroundTruth],
        corpus: list[Document],
        strat: Any,
        weights: list[float] | None = None,
        results_dir: str = "",
        config_basename: str = "",
        run_index: int = 0,
        cache_name: str | None = None,
        setwise_k: int = 16,
        setwise_window: int = 64,
        setwise_c: int = 8,
        concurrency: int = 10,
) -> Tuple[
    Dict[str, DecompositionResult], DecompositionResult, Dict[int, BenchmarkResult],
    Dict[str, DecompositionResult], DecompositionResult, Dict[int, BenchmarkResult],
]:
    
    final_k_values = strat.rerank_top_k
    if not final_k_values:
        raise ValueError("No 'rerank_top_k' list found in the strategy config.")

    # In decomposition benchmark, candidate pool size is top-256 across entire corpus
    target_candidate_k = 256
    if hasattr(strat, "embedding_top_k"):
        strat.embedding_top_k = target_candidate_k
    if hasattr(strat, "bm25_top_k"):
        strat.bm25_top_k = target_candidate_k
    if hasattr(strat, "fusion_top_k"):
        strat.fusion_top_k = target_candidate_k

    # 1. Instantiate retriever for the full corpus
    retriever = create_retriever(strat, db_name=cache_name)

    # 2. Ingest all documents and build index once
    print(f"Standard/SAC: Ingesting {len(corpus)} documents into full corpus index...")
    for document in tqdm(corpus, desc="Ingesting documents"):
        await retriever.ingest_document(document)
    await retriever.sync_all_documents()

    print(f"Executing {len(qa_gt_list)} queries (Standard/SAC + Setwise Mode)...")
    stats_tracker.start_timer("query_processing")

    full_query_results = []
    query_semaphore = asyncio.Semaphore(concurrency)

    async def run_query(idx: int, qa_gt: QAGroundTruth):
        async with query_semaphore:
            dataset_name = "privacy_qa"
            valid_datasets = ["privacy_qa", "maud", "cuad", "contractnli"]
            for tag in qa_gt.tags:
                if tag in valid_datasets:
                    dataset_name = tag
                    break

            # 1. Full-corpus retrieval (BM25, Dense, or Hybrid based on config)
            try:
                query_response = await retriever.query(qa_gt.query)
                first_stage_snippets = query_response.retrieved_snippets
            except Exception as e:
                print(f"Error executing query '{qa_gt.query[:50]}...': {e}")
                first_stage_snippets = []

            # 2. Second-Stage Setwise LLM Reranking
            # Take top window (default 64) to build heap, extract top K (default 16) perfectly,
            # and append the rest of un-reranked chunks back to preserve the full candidate pool
            if first_stage_snippets and local_llm_client is not None:
                try:
                    candidates_to_rerank = list(first_stage_snippets[:setwise_window])
                    top_reranked = await setwise_heapsort(
                        qa_gt.query, candidates_to_rerank, k=setwise_k, c=setwise_c
                    )
                    second_stage_snippets = top_reranked + first_stage_snippets[setwise_window:]
                except Exception as e:
                    print(f"Setwise rerank error for query '{qa_gt.query[:50]}...': {e}")
                    second_stage_snippets = list(first_stage_snippets)
            else:
                second_stage_snippets = list(first_stage_snippets)

            # 3. CRUX Metrics for both Stage 1 and Stage 2
            try:
                crux_stage1 = evaluate_crux_deterministic(qa_gt, first_stage_snippets, final_k_values)
            except Exception:
                crux_stage1 = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}

            try:
                crux_stage2 = evaluate_crux_deterministic(qa_gt, second_stage_snippets, final_k_values)
            except Exception:
                crux_stage2 = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}

            return idx, qa_gt, dataset_name, first_stage_snippets, second_stage_snippets, crux_stage1, crux_stage2

    tasks = [run_query(idx, qa_gt) for idx, qa_gt in enumerate(qa_gt_list)]
    for future in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Running Setwise queries"):
        full_query_results.append(await future)

    # Sort results back to original test query order to keep weights aligned
    full_query_results.sort(key=lambda x: x[0])

    await retriever.cleanup()

    # 4. Decomposition tracking (Top 256) for both Stage 1 and Stage 2
    s1_dataset_results, s1_overall_result = compute_decomposition_for_results(full_query_results, snippets_idx=3)
    s2_dataset_results, s2_overall_result = compute_decomposition_for_results(full_query_results, snippets_idx=4)

    stats_tracker.stop_timer("query_processing")

    # 5. Process Standard Benchmark Results per K cutoff for both stages
    s1_results_by_k = build_results_by_k(full_query_results, final_k_values, snippets_idx=3, crux_idx=5, weights=weights)
    s2_results_by_k = build_results_by_k(full_query_results, final_k_values, snippets_idx=4, crux_idx=6, weights=weights)

    return (
        s1_dataset_results, s1_overall_result, s1_results_by_k,
        s2_dataset_results, s2_overall_result, s2_results_by_k,
    )


# --- Data Loading Boilerplate ---
benchmark_name_to_weight = {"privacy_qa": 0.25, "contractnli": 0.25, "maud": 0.25, "cuad": 0.25}

def setup_and_load_data(max_tests, sort_by_doc, seed, use_mini_dataset):
    all_tests, weights, used_doc_paths = [], [], set()

    for dataset_name, weight in benchmark_name_to_weight.items():
        base_dir = "./legalbenchragmini" if use_mini_dataset else "./data"
        bench_dir = "benchmark" if use_mini_dataset else "benchmarks"
        benchmark_file = f"{base_dir}/{bench_dir}/{dataset_name}.json"
        if not os.path.exists(benchmark_file): continue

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
            for s in t.snippets: used_doc_paths.add(s.file_path)
            t.tags = [dataset_name]

        all_tests.extend(sampled_tests)
        if sampled_tests:
            weights.extend([weight / len(sampled_tests)] * len(sampled_tests))

    corpus, loaded_paths = [], set()
    for doc_path in sorted(list(used_doc_paths)):
        full_path = f"./legalbenchragmini/corpus/{doc_path}" if use_mini_dataset else f"./data/corpus/{doc_path}"
        if not os.path.exists(full_path): continue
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

    if sort_by_doc:
        combined = list(zip(final_tests, final_weights))
        combined.sort(key=lambda x: x[0].snippets[0].file_path if x[0].snippets else "")
        final_tests = [c[0] for c in combined]
        final_weights = [c[1] for c in combined]

    return corpus, final_tests, final_weights


def create_summary_row(idx: int, config_path: str, strategy: Any, result: BenchmarkResult, top_k: int, stage_name: str = "Stage 2 (Setwise Reranked)") -> Dict[str, Any]:
    row = {
        "i": idx, "stage": stage_name, "config_file": config_path,
        "recall": result.avg_recall, "precision": result.avg_precision, "f1_score": result.avg_f1_score,
        "crux_coverage": result.avg_crux_coverage, "crux_alpha_ndcg": result.avg_crux_alpha_ndcg, "crux_density": result.avg_crux_density,
        "chunk_strategy_name": strategy.chunking_strategy.strategy_name, "chunk_size": strategy.chunking_strategy.chunk_size,
        "embedding_model_name": strategy.embedding_model.model, "embedding_top_k": strategy.embedding_top_k,
        "rerank_top_k": top_k,
    }
    
    if isinstance(strategy, BaselineRetrievalStrategy): row.update({"method": "baseline"})
    elif isinstance(strategy, HybridStrategy): row.update({"method": "hybrid", "bm25_top_k": strategy.bm25_top_k, "fusion_top_k": strategy.fusion_top_k, "fusion_weight": strategy.fusion_weight})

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


class OutputLogger:
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, "w", encoding='utf-8')
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()


async def main(args):
    # Set AI cache name if provided
    if getattr(args, 'cache_name', None):
        set_ai_cache_name(args.cache_name)
        print(f"AI Cache initialized to: {args.cache_name}")

    # Initialize Setwise local LLM client
    global local_llm_client, local_llm_model
    local_llm_model = args.llm_model
    local_llm_client = AsyncOpenAI(
        base_url=args.llm_url,
        api_key=args.llm_api_key
    )
    print(f"Setwise LLM Client configured: URL={args.llm_url}, Model={local_llm_model}")
    print(f"Setwise Parameters: window={args.setwise_window}, k={args.setwise_k}, c={args.setwise_c}, concurrency={args.concurrency}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = args.results_dir if args.results_dir else f"./results/setwise_decomposition_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)

    # Attach OutputLogger to tee logs to report file
    report_file_path = os.path.join(results_dir, "setwise_decomposition_report.txt")
    sys.stdout = OutputLogger(report_file_path)

    print("Loading benchmark data and corpus...")
    max_tests = args.max_tests if args.max_tests > 0 else 0
    corpus, tests, weights = setup_and_load_data(max_tests, args.sort_by_doc, args.seed, args.use_mini_dataset)
    print(f"Loaded {len(corpus)} documents and {len(tests)} test queries.")

    all_csv_rows = []
    summary_rows = []

    for idx, config_path in enumerate(args.configs):
        print(f"\n==============================================")
        print(f"--- Running Config {idx + 1}/{len(args.configs)}: {config_path} ---")
        strategy = load_strategy_from_file(config_path)

        if args.fusion_weight is not None and isinstance(strategy, HybridStrategy):
            strategy.fusion_weight = args.fusion_weight
            print(f"Overridden fusion_weight: {strategy.fusion_weight}")

        (
            s1_dataset_results, s1_overall_result, s1_results_by_k,
            s2_dataset_results, s2_overall_result, s2_results_by_k,
        ) = await run_strategy(
            tests, corpus, strategy, weights, results_dir, os.path.basename(config_path), idx,
            cache_name=getattr(args, 'cache_name', None),
            setwise_k=args.setwise_k,
            setwise_window=args.setwise_window,
            setwise_c=args.setwise_c,
            concurrency=args.concurrency
        )

        config_basename = os.path.basename(config_path)

        # ------------------------------------------------------------------
        # Stage 1 Decomposition Table (Candidate Generation + First-Stage Rank Misses)
        # ------------------------------------------------------------------
        print(f"\n--- [Stage 1: First-Stage Retrieval] Decomposition for {config_basename} ---")
        print(f"{'Dataset':<15} | {'Gold spans':<10} | {'Gold in top-256':<15} | {'Gold absent':<12} | {'Below top-4':<12} | {'Below top-8':<12} | {'Below top-16':<12} | {'MRR@256':<8}")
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
            for k in [1, 2, 4, 8, 16, 32, 64, 128]:
                row1[f"gold_buried_below_{k}"] = r1.gold_buried_below.get(k, 0)
            all_csv_rows.append(row1)

        # ------------------------------------------------------------------
        # Stage 2 Decomposition Table: ONLY Rank Misses & Improvement Comparison
        # ------------------------------------------------------------------
        print(f"\n--- [Stage 2: Setwise Reranked] Rank-Miss Decomposition & Stage 1 -> Stage 2 Improvement for {config_basename} ---")
        print(
            f"{'Dataset':<15} | {'Below top-1 (Δ)':<16} | {'Below top-2 (Δ)':<16} | "
            f"{'Below top-4 (Δ)':<16} | {'Below top-8 (Δ)':<16} | {'Below top-16 (Δ)':<16} | {'MRR@256 (Δ)':<18}"
        )
        print("-" * 124)

        for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
            r1 = s1_overall_result if name == "Overall" else s1_dataset_results.get(name)
            r2 = s2_overall_result if name == "Overall" else s2_dataset_results.get(name)
            if not r2 or r2.total_gold_spans == 0:
                continue

            def _fmt_miss(k_cut: int) -> str:
                v2 = r2.gold_buried_below[k_cut]
                d = v2 - (r1.gold_buried_below[k_cut] if r1 else v2)
                return f"{v2} ({d:+d})"

            mrr1 = r1.get_mrr() if r1 else r2.get_mrr()
            mrr2 = r2.get_mrr()
            mrr_str = f"{mrr2:.4f} ({mrr2 - mrr1:+.4f})"

            print(
                f"{name:<15} | {_fmt_miss(1):<16} | {_fmt_miss(2):<16} | "
                f"{_fmt_miss(4):<16} | {_fmt_miss(8):<16} | {_fmt_miss(16):<16} | {mrr_str:<18}"
            )

            # Save Stage 2 rank-miss-only row into Stage 2 CSV AND combined decomposition CSV
            row2 = {
                "stage": "Stage 2 (Setwise Reranked)",
                "config": config_basename,
                "dataset": name,
                "total_gold_spans": r2.total_gold_spans,
                "gold_in_top_256": r2.gold_in_top_256,
                "candidate_recall_256": round(r2.gold_in_top_256 / r2.total_gold_spans, 4) if r2.total_gold_spans > 0 else 0,
                "gold_absent (Generation Failure)": r2.gold_absent,
                "mrr_256": round(mrr2, 4),
            }
            for k in [1, 2, 4, 8, 16, 32, 64, 128]:
                row2[f"gold_buried_below_{k}"] = r2.gold_buried_below.get(k, 0)
                if r1:
                    row2[f"delta_below_{k}"] = r2.gold_buried_below.get(k, 0) - r1.gold_buried_below.get(k, 0)
            all_csv_rows.append(row2)

        # Save Stage 2 rank-miss comparison CSV cleanly
        rank_miss_rows = [
            {
                "config": config_basename,
                "dataset": name,
                **{
                    f"s1_below_top_{k}": (s1_overall_result if name == "Overall" else s1_dataset_results[name]).gold_buried_below[k]
                    for k in [1, 2, 4, 8, 16, 32, 64, 128]
                },
                **{
                    f"s2_below_top_{k}": (s2_overall_result if name == "Overall" else s2_dataset_results[name]).gold_buried_below[k]
                    for k in [1, 2, 4, 8, 16, 32, 64, 128]
                },
                **{
                    f"delta_below_top_{k}": (
                        (s2_overall_result if name == "Overall" else s2_dataset_results[name]).gold_buried_below[k]
                        - (s1_overall_result if name == "Overall" else s1_dataset_results[name]).gold_buried_below[k]
                    )
                    for k in [1, 2, 4, 8, 16, 32, 64, 128]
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
                os.path.join(results_dir, f"rank_miss_comparison_{idx}_{os.path.splitext(config_basename)[0]}.csv"),
                index=False,
            )

        # Save gold ranks JSON for Stage 1 vs Stage 2 CDF comparison
        import json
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
        with open(os.path.join(results_dir, f"gold_ranks_{idx}_{os.path.splitext(config_basename)[0]}.json"), "w", encoding="utf-8") as f:
            json.dump(ranks_payload, f)

        # ------------------------------------------------------------------
        # Stage 1 vs Stage 2 IR & CRUX Comparison per K
        # ------------------------------------------------------------------
        for k in strategy.rerank_top_k:
            r1_res = s1_results_by_k[k]
            r2_res = s2_results_by_k[k]
            print(f"\n--- Post-Processing & Stage Comparison for k={k} ---")
            print(f"  Recall:        Stage 1 = {100 * r1_res.avg_recall:6.2f}%  -->  Stage 2 = {100 * r2_res.avg_recall:6.2f}%  (Δ {100 * (r2_res.avg_recall - r1_res.avg_recall):+5.2f}%)")
            print(f"  Precision:     Stage 1 = {100 * r1_res.avg_precision:6.2f}%  -->  Stage 2 = {100 * r2_res.avg_precision:6.2f}%  (Δ {100 * (r2_res.avg_precision - r1_res.avg_precision):+5.2f}%)")
            print(f"  F1-Score:      Stage 1 = {100 * r1_res.avg_f1_score:6.2f}%  -->  Stage 2 = {100 * r2_res.avg_f1_score:6.2f}%  (Δ {100 * (r2_res.avg_f1_score - r1_res.avg_f1_score):+5.2f}%)")
            print(f"  CRUX Coverage: Stage 1 = {r1_res.avg_crux_coverage:6.4f}   -->  Stage 2 = {r2_res.avg_crux_coverage:6.4f}   (Δ {r2_res.avg_crux_coverage - r1_res.avg_crux_coverage:+6.4f})")
            print(f"  CRUX a-nDCG:   Stage 1 = {r1_res.avg_crux_alpha_ndcg:6.4f}   -->  Stage 2 = {r2_res.avg_crux_alpha_ndcg:6.4f}   (Δ {r2_res.avg_crux_alpha_ndcg - r1_res.avg_crux_alpha_ndcg:+6.4f})")
            print(f"  CRUX Density:  Stage 1 = {r1_res.avg_crux_density:6.4f}   -->  Stage 2 = {r2_res.avg_crux_density:6.4f}   (Δ {r2_res.avg_crux_density - r1_res.avg_crux_density:+6.4f})")

            summary_rows.append(create_summary_row(idx, config_path, strategy, r1_res, k, stage_name="Stage 1 (Initial Retrieval)"))
            summary_rows.append(create_summary_row(idx, config_path, strategy, r2_res, k, stage_name="Stage 2 (Setwise Reranked)"))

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
        df.to_csv(os.path.join(results_dir, "summary.csv"), index=False)

    print(f"\nAll experiments finished.")
    print(f"Full console report saved to {report_file_path}")


if __name__ == "__main__":
    print("=" * 60)
    print(f"Executing: {os.path.abspath(__file__)}")
    print(f"Arguments: {sys.argv[1:]}")
    print("=" * 60)

    parser = argparse.ArgumentParser(description="Run Standard/SAC with Setwise Heapsort LLM Reranker.")
    parser.add_argument("--configs", "--retrieval-configs", "-rc", dest="configs", nargs="+", required=True, help="Path to config files.")
    parser.add_argument("--max-tests", "--max-tests-per-benchmark", "-m", dest="max_tests", type=int, default=0, help="Max queries to run per dataset (0 or -1 runs all).")
    parser.add_argument("--sort-by-doc", "--sort-by-document", dest="sort_by_doc", action="store_true", default=False, help="Sort queries by document.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--use-mini-dataset", action="store_true", help="Use mini dataset.")
    parser.add_argument("--fusion-weight", "--fusion_weight", dest="fusion_weight", type=float, default=None, help="Override fusion weight: 0.0=pure BM25, 0.5=Hybrid, 1.0=pure dense.")
    parser.add_argument("--cache-name", "--cache_name", dest="cache_name", type=str, default=None, help="Name for the AI embedding cache database.")
    parser.add_argument("--results-dir", "--results_dir", dest="results_dir", type=str, default=None, help="Directory to save benchmark results.")

    # Setwise specific args
    parser.add_argument("--llm-url", dest="llm_url", type=str, default=os.getenv("LOCAL_LLM_URL", "http://localhost:8000/v1"), help="vLLM or Ollama OpenAI-compatible server URL.")
    parser.add_argument("--llm-model", dest="llm_model", type=str, default=os.getenv("LOCAL_LLM_MODEL", "Qwen/Qwen2.5-14B-Instruct-AWQ"), help="Exact model name on vLLM/Ollama.")
    parser.add_argument("--llm-api-key", dest="llm_api_key", type=str, default=os.getenv("LOCAL_LLM_API_KEY", "local-key"), help="API key for LLM server.")
    parser.add_argument("--setwise-k", dest="setwise_k", type=int, default=8, help="Number of top candidates extracted via Setwise heapsort.")
    parser.add_argument("--setwise-window", dest="setwise_window", type=int, default=64, help="Window of top candidates considered by Setwise heap.")
    parser.add_argument("--setwise-c", dest="setwise_c", type=int, default=8, help="c-ary heap branching factor.")
    parser.add_argument("--concurrency", dest="concurrency", type=int, default=10, help="Concurrency semaphore for queries.")

    # parse_known_args ensures extra or unexpected cluster flags never crash execution:
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"NOTE: Ignored unknown arguments: {unknown}")

    asyncio.run(main(args))
