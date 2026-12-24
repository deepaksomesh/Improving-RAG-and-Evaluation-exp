import argparse
import asyncio
import json
import logging
import math
import os
import pathlib
import random
import re
import sys
from datetime import datetime
from functools import cached_property
from typing import Any, Dict, List, Tuple

import pandas as pd
from openai import AsyncOpenAI
from pydantic import BaseModel, computed_field, model_validator
from tqdm import tqdm
from typing_extensions import Self

# Ensure local src is prioritized over installed package
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent / "src"))

from sac_rag.data_models import Benchmark, Document, QAGroundTruth, RetrievalMethod, RetrievedSnippet
from sac_rag.methods.baseline import BaselineRetrievalMethod, BaselineRetrievalStrategy, EmbeddingInfo, serialize_f32
from sac_rag.methods.hybrid import HybridStrategy
from sac_rag.utils.ai import AIEmbeddingType, ai_embedding, get_ai_connection, set_ai_cache_name
from sac_rag.utils.chunking import get_chunks
from sac_rag.utils.config_loader import load_strategy_from_file
from sac_rag.utils.credentials import credentials
from sac_rag.utils.hyde import generate_legal_context_hypothesis
from sac_rag.utils.retriever_factory import create_retriever
from sac_rag.utils.stats_tracker import stats_tracker
from sac_rag.utils.utils import sanitize_filename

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

        print("DocNameBaseline: Start indexing embeddings into SQLite...")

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
            avg_recall = avg([r.recall for r in filtered_results])
            avg_precision = avg([r.precision for r in filtered_results])
            return avg_recall, avg_precision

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


# --- Decomposition Result Models & Helpers ---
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

    def get_mrr(self) -> float:
        if not self.gold_ranks:
            return 0.0
        return sum(1.0 / r for r in self.gold_ranks if r <= 256) / len(self.gold_ranks)


def check_overlap(chunk_span, gt_span):
    overlap_start = max(chunk_span[0], gt_span[0])
    overlap_end = min(chunk_span[1], gt_span[1])
    return overlap_end > overlap_start


def compute_decomposition_for_results(
    full_query_results: list,
    snippets_idx: int,
) -> Tuple[Dict[str, DecompositionResult], DecompositionResult]:
    """Computes per-dataset and overall Top-256 decomposition results from query outputs."""
    dataset_results = {name: DecompositionResult(name) for name in ["contractnli", "maud", "cuad", "privacy_qa"]}
    overall_result = DecompositionResult("Overall")

    for entry in full_query_results:
        qa_gt = entry[0]
        dataset_name = entry[1]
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
        qa_results_for_k: list[QAResult] = []
        for entry in full_query_results:
            qa_gt = entry[0]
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
            "density": density,
        }

    return crux_metrics_by_k


# --- Setwise LLM Client Setup ---
# Point this to your vLLM or Ollama server running on ALICE
# vLLM default: "http://localhost:8000/v1"
# Ollama default: "http://localhost:11434/v1"
local_llm_client = AsyncOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="local-key",
)
local_llm_model = "Qwen/Qwen2.5-32B-Instruct-AWQ"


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
                temperature=0.0,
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
            print(f"Setwise LLM Error: {e}")
            await asyncio.sleep(1)

    return 0


async def setwise_heapify_down(arr: List[RetrievedSnippet], n: int, i: int, query: str, c: int = 4):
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


async def setwise_heapsort(query: str, arr: List[RetrievedSnippet], k: int, c: int = 4) -> List[RetrievedSnippet]:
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


# --- Core Benchmark Execution Logic ---
async def run_strategy(
    qa_gt_list: list[QAGroundTruth],
    corpus: list[Document],
    retriever: RetrievalMethod,
    strat: Any,
    weights: list[float] | None = None,
    setwise_k: int = 8,
    setwise_window: int = 64,
    setwise_c: int = 8,
    concurrency: int = 10,
) -> Tuple[
    Dict[str, DecompositionResult], DecompositionResult, Dict[int, BenchmarkResult],
    Dict[str, DecompositionResult], DecompositionResult, Dict[int, BenchmarkResult],
]:
    """Executes Stage 1 (DocName + Legal-HyDE) and Stage 2 (Setwise Reranking), returning decomposition + IR + CRUX for both."""
    for document in tqdm(corpus, desc="Ingesting documents"):
        await retriever.ingest_document(document)
    await retriever.sync_all_documents()

    final_k_values = strat.rerank_top_k
    if not final_k_values:
        raise ValueError("No 'rerank_top_k' list found in the strategy config.")

    # Each entry: (qa_gt, dataset_name, first_stage_snippets, second_stage_snippets, crux_stage1, crux_stage2)
    full_query_results: List[
        Tuple[
            QAGroundTruth,
            str,
            List[RetrievedSnippet],
            List[RetrievedSnippet],
            Dict[int, Dict[str, float]],
            Dict[int, Dict[str, float]],
        ]
    ] = []

    print(f"Executing {len(qa_gt_list)} queries and evaluating Stage 1 & Stage 2 Decomposition + IR + CRUX...")
    stats_tracker.start_timer('query_processing')

    # Concurrency limit for local LLM server (default 10)
    query_semaphore = asyncio.Semaphore(concurrency)

    async def run_query(qa_gt: QAGroundTruth):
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
                # First Stage: DocName + Legal-HyDE
                hypothesis = await generate_legal_context_hypothesis(qa_gt.query)
                combined_query = f"{qa_gt.query}\n\n{hypothesis}"
                query_response = await retriever.query(combined_query)
                first_stage_snippets = query_response.retrieved_snippets

                # Second Stage: Setwise Reranking
                # Build heap from top `setwise_window` (default 64) chunks (copy slice so first_stage_snippets stays intact),
                # extract top `setwise_k` (default 8) perfectly, then reattach ranks 65-256 to preserve full candidate pool.
                top_window_reranked = await setwise_heapsort(
                    qa_gt.query,
                    list(first_stage_snippets[:setwise_window]),
                    setwise_k,
                    c=setwise_c,
                )
                second_stage_snippets = top_window_reranked + first_stage_snippets[setwise_window:]

            except Exception as e:
                print(f"Error executing query '{qa_gt.query[:50]}...': {e}")
                if not second_stage_snippets:
                    second_stage_snippets = list(first_stage_snippets)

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

    # Decomposition tracking (Top 256) for both Stage 1 and Stage 2
    s1_dataset_results, s1_overall_result = compute_decomposition_for_results(full_query_results, snippets_idx=2)
    s2_dataset_results, s2_overall_result = compute_decomposition_for_results(full_query_results, snippets_idx=3)

    # Post-process standard IR + CRUX results for each top-k for both Stage 1 and Stage 2
    s1_results_by_k = build_results_by_k(full_query_results, final_k_values, snippets_idx=2, crux_idx=4, weights=weights)
    s2_results_by_k = build_results_by_k(full_query_results, final_k_values, snippets_idx=3, crux_idx=5, weights=weights)

    return (
        s1_dataset_results, s1_overall_result, s1_results_by_k,
        s2_dataset_results, s2_overall_result, s2_results_by_k,
    )


# --- Data Setup Logic ---
def setup_and_load_data(max_tests: int, sort_by_doc: bool, seed: int, use_mini_dataset: bool) -> Tuple[List[Document], List[QAGroundTruth], List[float]]:
    """Loads, samples, and prepares all data needed for the benchmark."""
    all_tests, weights, used_doc_paths = [], [], set()

    base_dir = "./legalbenchragmini" if use_mini_dataset else "./data"
    bench_dir = f"{base_dir}/benchmark" if use_mini_dataset else f"{base_dir}/benchmarks"

    for dataset_name, weight in benchmark_name_to_weight.items():
        benchmark_file = f"{bench_dir}/{dataset_name}.json"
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

    if len(final_tests) != len(all_tests):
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


def create_summary_row(
    idx: int,
    config_path: str,
    strategy: Any,
    result: BenchmarkResult,
    top_k: int,
    stage_name: str = "Stage 2 (Setwise Reranked)",
) -> Dict[str, Any]:
    """Creates a detailed dictionary row for the summary CSV."""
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
        "rerank_model_company": strategy.rerank_model.company if strategy.rerank_model else None,
        "rerank_model_name": strategy.rerank_model.model if strategy.rerank_model else None,
        "rerank_top_k": top_k,
    }

    if isinstance(strategy, BaselineRetrievalStrategy):
        row.update({"method": "baseline"})
    elif isinstance(strategy, HybridStrategy):
        row.update({
            "method": "hybrid",
            "bm25_top_k": strategy.bm25_top_k,
            "fusion_top_k": strategy.fusion_top_k,
            "fusion_weight": strategy.fusion_weight,
        })
    else:
        print("WARNING: Unsupported strategy type. Skipping.")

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
    def __init__(self, log_file: str):
        self.terminal = sys.stdout
        self.log = open(log_file, "w", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


# --- Main Orchestrator ---
async def main(args):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logging.getLogger("bm25s").setLevel(logging.WARNING)

    if getattr(args, 'cache_name', None):
        set_ai_cache_name(args.cache_name)

    global local_llm_client, local_llm_model
    local_llm_model = args.llm_model
    local_llm_client = AsyncOpenAI(
        base_url=args.llm_url,
        api_key=args.llm_api_key,
    )

    stats_tracker.start_timer('overall_run')
    start_time = datetime.now()

    run_name = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    results_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(results_dir, exist_ok=True)

    report_file_path = os.path.join(results_dir, "docname_hyde_setwise_decomposition_report.txt")
    sys.stdout = OutputLogger(report_file_path)

    print(f"Starting Legalbench-RAG DocName + Legal-HyDE + Setwise Decomposition benchmark run at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Setwise LLM Client configured: URL={args.llm_url}, Model={local_llm_model}")
    print(f"Setwise Parameters: window={args.setwise_window}, k={args.setwise_k}, c={args.setwise_c}, concurrency={args.concurrency}")
    print(f"Benchmark results will be saved to: {results_dir}")

    os.environ["OPENAI_API_KEY"] = credentials.ai.openai_api_key.get_secret_value()
    os.environ["COHERE_API_KEY"] = credentials.ai.cohere_api_key.get_secret_value()
    os.environ["VOYAGEAI_API_KEY"] = credentials.ai.voyageai_api_key.get_secret_value()

    # 1. Setup and load all data once
    stats_tracker.start_timer('data_setup')
    corpus, tests, weights = setup_and_load_data(
        args.max_tests_per_benchmark, args.sort_by_document, args.seed, args.use_mini_dataset
    )
    stats_tracker.stop_timer('data_setup')
    stats_tracker.set('documents_processed', len(corpus))
    stats_tracker.set('queries_processed', len(tests))

    all_decomp_rows = []
    summary_rows = []

    # 2. Loop through each provided configuration file
    for i, config_path in enumerate(args.retrieval_configs):
        print(f"\n==============================================")
        print(f"--- Running Config {i + 1}/{len(args.retrieval_configs)}: {config_path} ---")

        try:
            strategy = load_strategy_from_file(config_path)

            # Force candidate pool to 256 so Top-256 decomposition works identically to other decomposition scripts
            print("Forcing retrieval candidate pool to K=256 for decomposition...")
            if hasattr(strategy, 'embedding_top_k'):
                strategy.embedding_top_k = 256
            if isinstance(strategy, HybridStrategy):
                strategy.bm25_top_k = 256
                strategy.fusion_top_k = 256

            retriever = create_retriever(strategy, db_name=getattr(args, 'cache_name', None))

            # Execute Stage 1 & Stage 2
            (
                s1_dataset_results, s1_overall_result, s1_results_by_k,
                s2_dataset_results, s2_overall_result, s2_results_by_k,
            ) = await run_strategy(
                tests,
                corpus,
                retriever,
                strat=strategy,
                weights=weights,
                setwise_k=args.setwise_k,
                setwise_window=args.setwise_window,
                setwise_c=args.setwise_c,
                concurrency=args.concurrency,
            )

            config_basename = os.path.basename(config_path)
            config_stem, _ = os.path.splitext(config_basename)

            # ------------------------------------------------------------------
            # Stage 1 Decomposition Table (Candidate Generation + First-Stage Rank Misses)
            # ------------------------------------------------------------------
            print(f"\n--- [Stage 1: DocName + Legal-HyDE] Decomposition for {config_basename} ---")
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
                    "stage": "Stage 1 (DocName + Legal-HyDE)",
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
                all_decomp_rows.append(row1)

            # ------------------------------------------------------------------
            # Stage 2 Decomposition Table (Rank Misses & Stage 1 -> Stage 2 Improvement)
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
                for k_cut in [1, 2, 4, 8, 16, 32, 64, 128]:
                    row2[f"gold_buried_below_{k_cut}"] = r2.gold_buried_below.get(k_cut, 0)
                    if r1:
                        row2[f"delta_below_{k_cut}"] = r2.gold_buried_below.get(k_cut, 0) - r1.gold_buried_below.get(k_cut, 0)
                all_decomp_rows.append(row2)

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
            with open(os.path.join(results_dir, f"gold_ranks_{i}_{config_stem}.json"), "w", encoding="utf-8") as f:
                json.dump(ranks_payload, f)

            # ------------------------------------------------------------------
            # Stage 1 & Stage 2 IR + CRUX Results per K + Per-Query JSONs
            # ------------------------------------------------------------------
            for k in strategy.rerank_top_k:
                r1_res = s1_results_by_k[k]
                r2_res = s2_results_by_k[k]

                # Save detailed per-query JSONs for both Stage 1 and Stage 2
                s1_filename = os.path.join(results_dir, f"{i}_{config_stem}_stage1_k{k}.json")
                with open(s1_filename, "w", encoding='utf-8') as f:
                    f.write(r1_res.model_dump_json(indent=2))

                s2_filename = os.path.join(results_dir, f"{i}_{config_stem}_k{k}.json")
                with open(s2_filename, "w", encoding='utf-8') as f:
                    f.write(r2_res.model_dump_json(indent=2))

                summary_rows.append(
                    create_summary_row(i, config_path, strategy, r1_res, k, stage_name="Stage 1 (DocName + Legal-HyDE)")
                )
                summary_rows.append(
                    create_summary_row(i, config_path, strategy, r2_res, k, stage_name="Stage 2 (Setwise Reranked)")
                )

                print(f"\n--- Post-Processing & Stage Comparison for k={k} ---")
                print(f"  Recall:        Stage 1 = {100 * r1_res.avg_recall:6.2f}%  -->  Stage 2 = {100 * r2_res.avg_recall:6.2f}%  (Δ {100 * (r2_res.avg_recall - r1_res.avg_recall):+5.2f}%)")
                print(f"  Precision:     Stage 1 = {100 * r1_res.avg_precision:6.2f}%  -->  Stage 2 = {100 * r2_res.avg_precision:6.2f}%  (Δ {100 * (r2_res.avg_precision - r1_res.avg_precision):+5.2f}%)")
                print(f"  F1-Score:      Stage 1 = {100 * r1_res.avg_f1_score:6.2f}%  -->  Stage 2 = {100 * r2_res.avg_f1_score:6.2f}%  (Δ {100 * (r2_res.avg_f1_score - r1_res.avg_f1_score):+5.2f}%)")
                print(f"  CRUX Coverage: Stage 1 = {r1_res.avg_crux_coverage:6.4f}   -->  Stage 2 = {r2_res.avg_crux_coverage:6.4f}   (Δ {r2_res.avg_crux_coverage - r1_res.avg_crux_coverage:+6.4f})")
                print(f"  CRUX a-nDCG:   Stage 1 = {r1_res.avg_crux_alpha_ndcg:6.4f}   -->  Stage 2 = {r2_res.avg_crux_alpha_ndcg:6.4f}   (Δ {r2_res.avg_crux_alpha_ndcg - r1_res.avg_crux_alpha_ndcg:+6.4f})")
                print(f"  CRUX Density:  Stage 1 = {r1_res.avg_crux_density:6.4f}   -->  Stage 2 = {r2_res.avg_crux_density:6.4f}   (Δ {r2_res.avg_crux_density - r1_res.avg_crux_density:+6.4f})")

        except Exception as e:
            import traceback
            print(f"!!!!!!!!!!!! ERROR running benchmark for config {config_path} !!!!!!!!!!!!")
            print(f"Error: {e}")
            traceback.print_exc()
            summary_rows.append(
                {
                    "config_file": config_path,
                    "recall": "ERROR",
                    "precision": "ERROR",
                    "f1_score": "ERROR",
                    "crux_coverage": "ERROR",
                    "crux_alpha_ndcg": "ERROR",
                    "crux_density": "ERROR",
                }
            )

    # 3. Save final decomposition CSV, summary CSV, and STATS
    if all_decomp_rows:
        decomp_df = pd.DataFrame(all_decomp_rows)
        decomp_path = os.path.join(results_dir, "decomposition_summary.csv")
        decomp_df.to_csv(decomp_path, index=False)
        print(f'\nDecomposition summary saved to: "{decomp_path}"')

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
    print("\n" + stats_report_content)

    print(f"\nBenchmark run '{run_name}' finished.")
    print(f"Full console report saved to: {report_file_path}")

    end_time = datetime.now()
    print(f"Run finished at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {end_time - start_time}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LegalBench-RAG DocName + Legal-HyDE + Setwise Decomposition benchmark.")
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
        "--results-dir", type=str, default="./results/decomposition_docname_legal_hyde_crux_setwise",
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

    # Optional Setwise CLI overrides (defaulting to exact values from run_benchmark_docname_legal_hyde_crux_setwise.py)
    parser.add_argument("--llm-url", type=str, default=os.getenv("LOCAL_LLM_URL", "http://localhost:8000/v1"))
    parser.add_argument("--llm-model", type=str, default=os.getenv("LOCAL_LLM_MODEL", "Qwen/Qwen2.5-32B-Instruct-AWQ"))
    parser.add_argument("--llm-api-key", type=str, default=os.getenv("LOCAL_LLM_API_KEY", "local-key"))
    parser.add_argument("--setwise-k", type=int, default=8)
    parser.add_argument("--setwise-window", type=int, default=64)
    parser.add_argument("--setwise-c", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=10)

    args = parser.parse_args()
    asyncio.run(main(args))
