import argparse
import asyncio
import json
import logging
import math
import os
import random
from collections import defaultdict
from typing import List, Tuple, Dict, Any
import pandas as pd
from pydantic import BaseModel, computed_field, model_validator
from functools import cached_property
from tqdm import tqdm
from typing_extensions import Self
from datetime import datetime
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
from sac_rag.utils.config_loader import load_strategy_from_file
from sac_rag.utils.retriever_factory import create_retriever
from sac_rag.methods.baseline import BaselineRetrievalStrategy
from sac_rag.methods.hybrid import HybridStrategy
from sac_rag.utils.utils import sanitize_filename
from sac_rag.utils.stats_tracker import stats_tracker

import sqlite3
import sqlite_vec
import sac_rag.utils.retriever_factory
from sac_rag.utils.chunking import get_chunks
from sac_rag.utils.ai import ai_embedding, AIEmbeddingType, set_ai_cache_name
from sac_rag.methods.baseline import BaselineRetrievalMethod, serialize_f32, EmbeddingInfo
from sac_rag.utils.hyde import generate_legal_context_hypothesis


VARIATIONS = ["docname", "docname_hyde"]


class DocNameBaselineRetrievalMethod(BaselineRetrievalMethod):
    quiet: bool = True

    async def sync_all_documents(self) -> None:
        stats_tracker.start_timer('chunking_and_summarization')
        if not self.quiet:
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
        progress_bar = None
        if not self.quiet:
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


# --- Pydantic Models for Standard Benchmark ---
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
            return avg([r.crux_coverage for r in filtered_results]), avg([r.crux_alpha_ndcg for r in filtered_results]), avg([r.crux_density for r in filtered_results])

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


# --- Decomposition Result Models ---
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
        rr = [1.0 / r if r <= 256 else 0.0 for r in self.gold_ranks]
        return sum(rr) / len(rr)


def check_overlap(chunk_span, gt_span):
    overlap_start = max(chunk_span[0], gt_span[0])
    overlap_end = min(chunk_span[1], gt_span[1])
    return overlap_end > overlap_start


def get_dataset_name(qa_gt: QAGroundTruth) -> str:
    valid_datasets = ["privacy_qa", "maud", "cuad", "contractnli"]
    for tag in qa_gt.tags:
        if tag in valid_datasets:
            return tag
    return "privacy_qa"


# --- Core Run Logic (Oracle Document Ablation: DocName vs DocName+HyDE) ---
async def run_strategy(qa_gt_list, corpus, strat, weights=None):
    corpus_dict = {doc.file_path: doc for doc in corpus}

    final_k_values = strat.rerank_top_k
    if not final_k_values:
        raise ValueError("No 'rerank_top_k' list found in the strategy config.")

    # Group queries by their exact oracle document set so each oracle index is built once
    # instead of re-chunking/re-indexing the same document for every query.
    oracle_groups: Dict[Tuple[str, ...], List[Tuple[int, QAGroundTruth]]] = defaultdict(list)
    for idx, qa_gt in enumerate(qa_gt_list):
        oracle_key = tuple(sorted({s.file_path for s in qa_gt.snippets}))
        oracle_groups[oracle_key].append((idx, qa_gt))

    print(
        f"Executing {len(qa_gt_list)} queries across {len(oracle_groups)} unique oracle document sets "
        f"for Oracle Ablation ({', '.join(VARIATIONS)})..."
    )

    full_query_results: Dict[str, List[Tuple[int, QAGroundTruth, str, List[RetrievedSnippet], Dict[int, Dict[str, float]]]]] = {
        var: [] for var in VARIATIONS
    }

    query_semaphore = asyncio.Semaphore(50)
    pid = os.getpid()

    pbar = tqdm(total=len(qa_gt_list), desc="Running Oracle DocName & DocName+HyDE queries")

    for group_idx, (oracle_key, group_items) in enumerate(oracle_groups.items()):
        oracle_corpus = [corpus_dict[path] for path in oracle_key if path in corpus_dict]

        if not oracle_corpus:
            print(f"WARNING: No oracle corpus found for document set {oracle_key}. Recording empty results.")
            empty_crux = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}
            for idx, qa_gt in group_items:
                dataset_name = get_dataset_name(qa_gt)
                for var in VARIATIONS:
                    full_query_results[var].append((idx, qa_gt, dataset_name, [], empty_crux))
                pbar.update(1)
            continue

        retriever = None
        try:
            # Isolated ephemeral SQLite DB per oracle document group; embeddings & HyDE still use persistent AI cache
            retriever = create_retriever(strat, db_name=f"oracle_docname_{pid}_{group_idx}")
            for document in oracle_corpus:
                await retriever.ingest_document(document)
            await retriever.sync_all_documents()

            async def run_single_query(idx: int, qa_gt: QAGroundTruth):
                dataset_name = get_dataset_name(qa_gt)
                async with query_semaphore:
                    snippets_by_var: Dict[str, List[RetrievedSnippet]] = {var: [] for var in VARIATIONS}

                    # 1. DocName (Q on oracle DocName index)
                    try:
                        resp_docname = await retriever.query(qa_gt.query)
                        snippets_by_var["docname"] = resp_docname.retrieved_snippets
                    except Exception as e:
                        print(f"Error executing docname query '{qa_gt.query[:50]}...': {e}")

                    # 2. DocName + Legal Context HyDE (Q+H on the same oracle DocName index)
                    try:
                        hypothesis = await generate_legal_context_hypothesis(qa_gt.query)
                        combined_query = f"{qa_gt.query}\n\n{hypothesis}"
                        resp_hyde = await retriever.query(combined_query)
                        snippets_by_var["docname_hyde"] = resp_hyde.retrieved_snippets
                    except Exception as e:
                        print(f"Error executing docname_hyde query '{qa_gt.query[:50]}...': {e}")

                per_var_out = {}
                for var in VARIATIONS:
                    snippets = snippets_by_var[var]
                    try:
                        crux_metrics = evaluate_crux_deterministic(qa_gt, snippets, final_k_values)
                    except Exception as e:
                        print(f"Error evaluating CRUX for query ({var}): {e}")
                        crux_metrics = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}
                    per_var_out[var] = (idx, qa_gt, dataset_name, snippets, crux_metrics)
                return per_var_out

            tasks = [run_single_query(idx, qa_gt) for idx, qa_gt in group_items]
            for future in asyncio.as_completed(tasks):
                per_var_out = await future
                for var in VARIATIONS:
                    full_query_results[var].append(per_var_out[var])
                pbar.update(1)

        except Exception as e:
            print(f"Error building/querying oracle index for {oracle_key}: {e}")
            empty_crux = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}
            already_recorded = {item[0] for item in full_query_results[VARIATIONS[0]]}
            for idx, qa_gt in group_items:
                if idx not in already_recorded:
                    dataset_name = get_dataset_name(qa_gt)
                    for var in VARIATIONS:
                        full_query_results[var].append((idx, qa_gt, dataset_name, [], empty_crux))
                    pbar.update(1)
        finally:
            if retriever is not None:
                try:
                    await retriever.cleanup()
                except Exception as cleanup_err:
                    print(f"Warning: cleanup failed for oracle group {group_idx}: {cleanup_err}")

    pbar.close()

    # Sort results by original index for each variation so weights align 1-to-1
    ablation_results = {}
    for var in VARIATIONS:
        full_query_results[var].sort(key=lambda x: x[0])

        # --- Process Decomposition Results (on full 256) ---
        dataset_results = {name: DecompositionResult(name) for name in ["contractnli", "maud", "cuad", "privacy_qa"]}
        overall_result = DecompositionResult("Overall")

        for _, qa_gt, dataset_name, retrieved_snippets, _ in full_query_results[var]:
            top_256 = retrieved_snippets[:256]
            for gt in qa_gt.snippets:
                found_rank = -1
                for rank_idx, chunk in enumerate(top_256):
                    if chunk.file_path == gt.file_path:
                        if check_overlap(chunk.span, gt.span):
                            found_rank = rank_idx + 1  # 1-indexed
                            break

                if dataset_name in dataset_results:
                    dataset_results[dataset_name].add_snippet_result(found_rank)
                overall_result.add_snippet_result(found_rank)

        # --- Process Standard Benchmark Results (per K cutoff) ---
        results_by_k: Dict[int, BenchmarkResult] = {}
        for k in final_k_values:
            qa_results_for_k: list[QAResult] = []
            for _, qa_gt, _, full_retrieved_snippets, crux_metrics in full_query_results[var]:
                sliced_snippets = full_retrieved_snippets[:k]
                metrics_for_k = crux_metrics.get(k, {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0})
                qa_results_for_k.append(
                    QAResult(
                        qa_gt=qa_gt,
                        retrieved_snippets=sliced_snippets,
                        crux_coverage=metrics_for_k["coverage"],
                        crux_alpha_ndcg=metrics_for_k["alpha_ndcg"],
                        crux_density=metrics_for_k["density"]
                    )
                )

            results_by_k[k] = BenchmarkResult(
                qa_result_list=qa_results_for_k,
                weights=weights if weights is not None else [1.0] * len(qa_results_for_k),
            )

        ablation_results[var] = (dataset_results, overall_result, results_by_k)

    return ablation_results


# --- Data Loading Boilerplate ---
benchmark_name_to_weight = {"privacy_qa": 0.25, "contractnli": 0.25, "maud": 0.25, "cuad": 0.25}


def setup_and_load_data(max_tests, sort_by_doc, seed, use_mini_dataset, use_stripped_dataset=False):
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
                    f"Please run `python benchmarks/legalbenchrag/prepare_stripped_benchmarks.py` to create it."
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


def create_summary_row(idx: int, config_path: str, strategy: Any, result: BenchmarkResult, top_k: int, variation: str) -> Dict[str, Any]:
    row = {
        "i": idx,
        "config_file": config_path,
        "variation": variation,
        "oracle_mode": True,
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


async def main(args):
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("bm25s").setLevel(logging.WARNING)
    if getattr(args, 'cache_name', None):
        set_ai_cache_name(args.cache_name)

    start_time = datetime.now()
    use_stripped = getattr(args, 'use_stripped_dataset', False) and not getattr(args, 'use_original_dataset', False)
    corpus, tests, weights = setup_and_load_data(
        args.max_tests_per_benchmark,
        args.sort_by_document,
        args.seed,
        args.use_mini_dataset,
        use_stripped_dataset=use_stripped
    )

    dataset_mode_str = "STRIPPED (document hints ripped from queries)" if use_stripped else "ORIGINAL (with document hints)"
    print(f"\n[Dataset Mode] Active Benchmark: {dataset_mode_str} ({len(tests)} tests, {len(corpus)} documents loaded)")

    run_name = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    results_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(results_dir, exist_ok=True)

    sys.stdout = OutputLogger(os.path.join(results_dir, "oracle_docname_ablation_report.txt"))

    all_csv_rows = []
    summary_rows = []

    for i, config_path in enumerate(args.retrieval_configs):
        print(f"\n==============================================")
        print(f"--- Running Oracle Ablation Config {i + 1}/{len(args.retrieval_configs)}: {config_path} ---")

        strategy = load_strategy_from_file(config_path)

        # Override to strictly use DocName approach
        print("Applying DocName augmentation override...")
        sac_rag.utils.retriever_factory.BaselineRetrievalMethod = DocNameBaselineRetrievalMethod

        # FORCE RETRIEVAL TO 256
        print("Forcing retrieval to fetch K=256 candidates...")
        if hasattr(strategy, 'embedding_top_k'):
            strategy.embedding_top_k = 256
        if isinstance(strategy, HybridStrategy):
            strategy.fusion_top_k = 256
            strategy.bm25_top_k = 256

        ablation_results = await run_strategy(tests, corpus, strat=strategy, weights=weights)

        config_basename = os.path.basename(config_path)
        config_stem, _ = os.path.splitext(config_basename)

        for var in VARIATIONS:
            dataset_results, overall_result, results_by_k = ablation_results[var]

            # 1. Summarize Decomposition
            print(f"\n--- Oracle Candidate Generation vs Ranking Decomposition for {config_basename} (Var: {var}) ---")
            print(f"{'Dataset':<15} | {'Gold spans':<10} | {'Gold in top-256':<15} | {'Gold absent':<12} | {'Below top-4':<12} | {'Below top-16':<12} | {'MRR@256':<8}")
            print("-" * 98)

            for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
                r = overall_result if name == "Overall" else dataset_results.get(name)
                if not r or r.total_gold_spans == 0:
                    continue

                mrr_val = r.get_mrr()
                print(
                    f"{name:<15} | {r.total_gold_spans:<10} | {r.gold_in_top_256:<15} | "
                    f"{r.gold_absent:<12} | {r.gold_buried_below[4]:<12} | {r.gold_buried_below[16]:<12} | {mrr_val:<8.4f}"
                )

                row = {
                    "config": config_basename,
                    "variation": var,
                    "dataset": name,
                    "total_gold_spans": r.total_gold_spans,
                    "gold_in_top_256": r.gold_in_top_256,
                    "candidate_recall_256": round(r.gold_in_top_256 / r.total_gold_spans, 4) if r.total_gold_spans > 0 else 0,
                    "gold_absent (Generation Failure)": r.gold_absent,
                    "mrr_256": round(mrr_val, 4),
                }
                for k in [1, 2, 4, 8, 16, 32, 64, 128]:
                    row[f"gold_buried_below_{k}"] = r.gold_buried_below[k]
                all_csv_rows.append(row)

            # Save gold ranks for CDF
            ranks_file = os.path.join(results_dir, f"gold_ranks_{var}_{config_basename}.json")
            all_ranks = {}
            for ds_name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
                r_ranks = overall_result if ds_name == "Overall" else dataset_results.get(ds_name)
                if r_ranks:
                    all_ranks[ds_name] = r_ranks.gold_ranks
            with open(ranks_file, "w", encoding="utf-8") as f:
                json.dump(all_ranks, f)

            # 2. Summarize Standard Results (IR + CRUX) and save per-query JSONs for each K
            for k, result in results_by_k.items():
                print(f"--- Oracle Post-Processing results for k={k} (Var: {var}) ---")
                print(f"  Overall Avg Recall:     {100 * result.avg_recall:.2f}%")
                print(f"  Overall Avg Precision:  {100 * result.avg_precision:.2f}%")
                print(f"  Overall Avg F1-Score:   {100 * result.avg_f1_score:.2f}%")
                print(f"  Overall CRUX Coverage:  {result.avg_crux_coverage:.4f}")
                print(f"  Overall CRUX a-nDCG:    {result.avg_crux_alpha_ndcg:.4f}")
                print(f"  Overall CRUX Density:   {result.avg_crux_density:.4f}")

                result_filename = os.path.join(results_dir, f"{i}_{config_stem}_{var}_k{k}.json")
                with open(result_filename, "w", encoding='utf-8') as f:
                    f.write(result.model_dump_json(indent=2))

                summary_rows.append(create_summary_row(i, config_path, strategy, result, k, variation=var))

    # Save outputs
    if all_csv_rows:
        df = pd.DataFrame(all_csv_rows)
        csv_path = os.path.join(results_dir, "decomposition_summary.csv")
        df.to_csv(csv_path, index=False)
        print(f"\nDecomposition summary saved to: {csv_path}")

    if summary_rows:
        df = pd.DataFrame(summary_rows)
        summary_path = os.path.join(results_dir, "results_summary.csv")
        df.to_csv(summary_path, index=False)
        print(f'Overall Benchmark summary saved to: "{summary_path}"')

    print(f"\nAll experiments finished. Results saved in: {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-configs", "-rc", nargs='+', required=True)
    parser.add_argument("--results-dir", default="results/decomposition_oracle_docname_ablation")
    parser.add_argument("--max-tests-per-benchmark", "-m", type=int, default=-1)
    parser.add_argument("--sort-by-document", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use-mini-dataset", action="store_true")
    parser.add_argument("--use-original-dataset", action="store_true", help="Load the original benchmark dataset with document preambles (default: True)")
    parser.add_argument("--use-stripped-dataset", action="store_true", default=False, help="Load the stripped benchmark dataset copy instead of original (default: False)")
    parser.add_argument("--cache-name", type=str, default=None)

    args = parser.parse_args()

    os.environ["OPENAI_API_KEY"] = credentials.ai.openai_api_key.get_secret_value()
    os.environ["COHERE_API_KEY"] = credentials.ai.cohere_api_key.get_secret_value()

    asyncio.run(main(args))
