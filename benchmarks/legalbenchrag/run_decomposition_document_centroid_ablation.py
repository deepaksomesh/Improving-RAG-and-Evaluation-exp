import argparse
import asyncio
import json
import logging
import math
import os
import pathlib
import random
import sys
import warnings
from datetime import datetime
from functools import cached_property
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, computed_field, model_validator
from sklearn.cluster import KMeans
from tqdm import tqdm
from typing_extensions import Self

# Ensure local src is prioritized over installed package
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent / "src"))

use_mini = "--use-mini-dataset" in sys.argv
if use_mini:
    os.environ["SAC_CACHE_DIR"] = str(pathlib.Path.cwd() / "data" / "cache_mini")
    os.environ["SAC_SUMMARIES_DIR"] = str(pathlib.Path.cwd() / "data" / "summary_mini")
else:
    os.environ["SAC_CACHE_DIR"] = str(pathlib.Path.cwd() / "data" / "cache")
    os.environ["SAC_SUMMARIES_DIR"] = str(pathlib.Path.cwd() / "data" / "summaries")

from sac_rag.data_models import Benchmark, Document, QAGroundTruth, RetrievedSnippet
from sac_rag.methods.baseline import BaselineRetrievalStrategy, EmbeddingInfo
from sac_rag.methods.hybrid import HybridStrategy
from sac_rag.utils.ai import AIEmbeddingType, ai_embedding, ai_rerank, set_ai_cache_name
from sac_rag.utils.chunking import Chunk, get_chunks
from sac_rag.utils.config_loader import load_strategy_from_file
from sac_rag.utils.credentials import credentials
from sac_rag.utils.stats_tracker import stats_tracker
from sac_rag.utils.utils import sanitize_filename


# ==============================================================================
# 1. CRUX Evaluation Logic
# ==============================================================================

def evaluate_crux_deterministic(qa_gt: QAGroundTruth, retrieved_snippets: list[RetrievedSnippet], k_values: list[int]) -> dict[int, dict[str, float]]:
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
        crux_metrics_by_k[k] = {
            "coverage": coverage,
            "alpha_ndcg": alpha_ndcg,
            "density": density,
        }

    return crux_metrics_by_k


# ==============================================================================
# 2. Pydantic Evaluation & Decomposition Models
# ==============================================================================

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
        return float("nan")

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


def check_overlap(chunk_span: tuple[int, int], gt_span: tuple[int, int]) -> bool:
    overlap_start = max(chunk_span[0], gt_span[0])
    overlap_end = min(chunk_span[1], gt_span[1])
    return overlap_end > overlap_start


# ==============================================================================
# 3. Embedding, Centroid, and Concatenation Helpers
# ==============================================================================

def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-10, norms)
    return (vectors / norms).astype(np.float32)


async def embed_texts_dedup(
    embedding_model: Any,
    texts: list[str],
    embedding_type: AIEmbeddingType,
    desc: str,
    memory_cache: dict[str, list[float]] | None = None,
) -> np.ndarray:
    """Embeds a list of texts with in-memory deduplication + persistent ai_cache reuse."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    local_cache = memory_cache if memory_cache is not None else {}
    embeddings: list[list[float] | None] = [None] * len(texts)
    unique_to_embed: list[str] = []
    seen_missing: dict[str, list[int]] = {}

    for i, text in enumerate(texts):
        if text in local_cache:
            embeddings[i] = local_cache[text]
        else:
            if text not in seen_missing:
                seen_missing[text] = []
                unique_to_embed.append(text)
            seen_missing[text].append(i)

    if unique_to_embed:
        progress_bar = tqdm(total=len(unique_to_embed), desc=desc, ncols=100)

        def progress_callback():
            if progress_bar:
                progress_bar.update(1)

        fetched = await ai_embedding(
            embedding_model,
            unique_to_embed,
            embedding_type,
            callback=progress_callback,
        )
        progress_bar.close()

        if len(fetched) != len(unique_to_embed):
            raise ValueError(
                f"Embedding count mismatch: expected {len(unique_to_embed)}, got {len(fetched)}."
            )

        for text, vec in zip(unique_to_embed, fetched):
            local_cache[text] = vec
            for idx in seen_missing[text]:
                embeddings[idx] = vec

    emb_np = np.array(embeddings, dtype=np.float32)
    return l2_normalize(emb_np)


def compute_document_and_cluster_centroids(
    all_chunks: list[Chunk],
    emb_np: np.ndarray,
    chunks_per_cluster: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given L2-normalized chunk embeddings `emb_np` (N, D), computes:
      1) `doc_centroids` (N, D): L2-normalized mean embedding of all chunks in each chunk's document
      2) `cluster_centroids` (N, D): L2-normalized KMeans cluster centroid within each chunk's document
         using `k = max(1, n_chunks // chunks_per_cluster)`.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore", category=UserWarning)

    doc_indices: dict[str, list[int]] = {}
    for i, chunk in enumerate(all_chunks):
        doc_indices.setdefault(chunk.file_path, []).append(i)

    doc_centroids = np.zeros_like(emb_np, dtype=np.float32)
    cluster_centroids = np.zeros_like(emb_np, dtype=np.float32)

    for _, indices in doc_indices.items():
        doc_embs = emb_np[indices]
        n_chunks = len(doc_embs)

        # 1. Document Centroid (mean of all chunks in this document, L2-normalized)
        doc_mean = np.mean(doc_embs, axis=0)
        d_norm = np.linalg.norm(doc_mean)
        if d_norm > 0:
            doc_mean = doc_mean / d_norm
        doc_centroids[indices] = doc_mean.astype(np.float32)

        # 2. Clustered Centroid (KMeans per document: 1 cluster per 5 chunks)
        k = max(1, n_chunks // chunks_per_cluster)
        if k == 1 or n_chunks < 2:
            cluster_centroids[indices] = doc_mean.astype(np.float32)
        else:
            # Ensure n_clusters does not exceed unique rows to keep KMeans stable
            n_unique = len(np.unique(doc_embs, axis=0))
            effective_k = min(k, n_unique)
            if effective_k <= 1:
                cluster_centroids[indices] = doc_mean.astype(np.float32)
            else:
                kmeans = KMeans(n_clusters=effective_k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(doc_embs)
                centers = kmeans.cluster_centers_.astype(np.float32)
                centers = l2_normalize(centers)
                for local_idx, global_idx in enumerate(indices):
                    cluster_centroids[global_idx] = centers[labels[local_idx]]

    return doc_centroids, cluster_centroids


def build_weighted_concat_matrix(components: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """
    Concatenates L2-normalized component matrices `(N, D)` scaled by `weights`,
    then L2-normalizes the concatenated vectors `(N, len(components) * D)`:
        v_i = normalize(concat(w_1 * c_1[i], w_2 * c_2[i], ...))
    When matched against normalized concatenated query `q_concat = normalize(concat(q, q, ...))`,
    cosine similarity (and L2 distance on unit sphere) weights each component's similarity
    strictly in proportion to `w_1 : w_2 : ...`.
    """
    assert len(components) == len(weights) and len(components) >= 2
    scaled_parts = [(w * comp).astype(np.float32) for comp, w in zip(components, weights)]
    concat_mat = np.concatenate(scaled_parts, axis=1)
    return l2_normalize(concat_mat)


def build_concat_queries(query_embs: np.ndarray, num_parts: int) -> np.ndarray:
    """Concatenates normalized query embeddings `num_parts` times and L2-normalizes."""
    q_concat = np.concatenate([query_embs] * num_parts, axis=1)
    return l2_normalize(q_concat)


def compute_top_k_indices_and_scores(
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    top_k: int,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes exact top-k nearest neighbors (descending cosine similarity on unit vectors,
    equivalent to ascending L2 distance in sqlite-vec) for all queries against `doc_matrix`.
    Uses PyTorch on CUDA if available for speed, falling back to CPU NumPy BLAS.
    """
    n_docs = doc_matrix.shape[0]
    effective_k = min(top_k, n_docs)

    try:
        import torch

        if torch.cuda.is_available():
            device = torch.device("cuda")
            doc_t = torch.from_numpy(doc_matrix).to(device)
            all_indices = []
            all_scores = []
            with torch.no_grad():
                for start in range(0, query_matrix.shape[0], batch_size):
                    q_batch = torch.from_numpy(query_matrix[start:start + batch_size]).to(device)
                    sims = q_batch @ doc_t.T  # (B, N)
                    vals, idxs = torch.topk(sims, k=effective_k, dim=1, largest=True, sorted=True)
                    all_scores.append(vals.cpu().numpy())
                    all_indices.append(idxs.cpu().numpy())
            del doc_t
            torch.cuda.empty_cache()
            return np.vstack(all_indices), np.vstack(all_scores)
    except Exception as e:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print(f"Note: Falling back to CPU NumPy search ({e}).")

    # CPU NumPy BLAS fallback
    all_indices = []
    all_scores = []
    for start in range(0, query_matrix.shape[0], batch_size):
        q_batch = query_matrix[start:start + batch_size]
        sims = q_batch @ doc_matrix.T  # (B, N)
        # Fast top-k using argpartition then exact sort
        part_idx = np.argpartition(-sims, effective_k - 1, axis=1)[:, :effective_k]
        row_idx = np.arange(sims.shape[0])[:, None]
        part_scores = sims[row_idx, part_idx]
        order = np.argsort(-part_scores, axis=1)
        sorted_idx = part_idx[row_idx, order]
        sorted_scores = part_scores[row_idx, order]
        all_indices.append(sorted_idx)
        all_scores.append(sorted_scores)

    return np.vstack(all_indices), np.vstack(all_scores)


# ==============================================================================
# 4. Ablation Variant Evaluation
# ==============================================================================

async def evaluate_concat_variant(
    exp_id: int,
    exp_name: str,
    variation_label: str,
    weights_label: str,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    embedding_infos: list[EmbeddingInfo],
    chunk_text_lengths: list[int],
    qa_gt_list: list[QAGroundTruth],
    strategy: Any,
    dataset_weights: list[float],
    target_candidate_k: int = 256,
) -> Tuple[Dict[str, DecompositionResult], DecompositionResult, Dict[int, BenchmarkResult]]:
    """Evaluates one weighted concatenation variant across all queries."""
    final_k_values = strategy.rerank_top_k
    if not final_k_values:
        raise ValueError("No 'rerank_top_k' list found in the strategy config.")

    fetch_k = max(target_candidate_k, max(final_k_values))
    print(f"\n  -> Searching top-{fetch_k} over {doc_matrix.shape[0]} vectors (dim={doc_matrix.shape[1]})...")
    top_indices, top_scores = await asyncio.to_thread(
        compute_top_k_indices_and_scores, doc_matrix, query_matrix, fetch_k
    )

    dataset_results = {name: DecompositionResult(name) for name in ["contractnli", "maud", "cuad", "privacy_qa"]}
    overall_result = DecompositionResult("Overall")

    full_query_results = []
    rerank_model = getattr(strategy, "rerank_model", None)
    token_limit = getattr(strategy, "token_limit", None)

    for q_idx, qa_gt in enumerate(tqdm(qa_gt_list, desc=f"Eval {exp_name} [{variation_label}]", leave=False)):
        dataset_name = "privacy_qa"
        for tag in qa_gt.tags:
            if tag in dataset_results:
                dataset_name = tag
                break

        cand_idxs = top_indices[q_idx]
        cand_scores = top_scores[q_idx]

        candidate_metas = [embedding_infos[idx] for idx in cand_idxs]
        candidate_scores = [float(s) for s in cand_scores]
        candidate_lengths = [chunk_text_lengths[idx] for idx in cand_idxs]

        # Support optional rerank_model if config specifies one
        if rerank_model is not None and candidate_metas:
            rerank_texts = [meta.processed_content for meta in candidate_metas]
            reranked_order = await ai_rerank(rerank_model, qa_gt.query, texts=rerank_texts, top_k=None)
            candidate_metas = [candidate_metas[r_i] for r_i in reranked_order]
            candidate_scores = [1.0 / (rank_i + 1) for rank_i in range(len(reranked_order))]
            candidate_lengths = [candidate_lengths[r_i] for r_i in reranked_order]

        retrieved_snippets: list[RetrievedSnippet] = []
        remaining_tokens = token_limit
        for meta, sc, raw_len in zip(candidate_metas, candidate_scores, candidate_lengths):
            if remaining_tokens is not None and remaining_tokens <= 0:
                break
            final_span = meta.span
            if remaining_tokens is not None:
                if raw_len > remaining_tokens:
                    final_span = (meta.span[0], meta.span[0] + remaining_tokens)
                remaining_tokens -= raw_len

            retrieved_snippets.append(
                RetrievedSnippet(
                    file_path=meta.document_id,
                    span=final_span,
                    score=sc,
                    full_chunk_text=meta.processed_content,
                )
            )

        # Decomposition on Top-256
        top_256 = retrieved_snippets[:256]
        for gt in qa_gt.snippets:
            found_rank = -1
            for rank_idx, chunk in enumerate(top_256):
                if chunk.file_path == gt.file_path and check_overlap(chunk.span, gt.span):
                    found_rank = rank_idx + 1
                    break
            if dataset_name in dataset_results:
                dataset_results[dataset_name].add_snippet_result(found_rank)
            overall_result.add_snippet_result(found_rank)

        crux_metrics = evaluate_crux_deterministic(qa_gt, retrieved_snippets, final_k_values)
        full_query_results.append((qa_gt, retrieved_snippets, crux_metrics))

    results_by_k: Dict[int, BenchmarkResult] = {}
    for k in final_k_values:
        qa_results_for_k: list[QAResult] = []
        for qa_gt, full_snippets, crux_metrics in full_query_results:
            metrics_for_k = crux_metrics.get(k, {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0})
            qa_results_for_k.append(
                QAResult(
                    qa_gt=qa_gt,
                    retrieved_snippets=full_snippets[:k],
                    crux_coverage=metrics_for_k["coverage"],
                    crux_alpha_ndcg=metrics_for_k["alpha_ndcg"],
                    crux_density=metrics_for_k["density"],
                )
            )

        results_by_k[k] = BenchmarkResult(
            qa_result_list=qa_results_for_k,
            weights=dataset_weights if dataset_weights is not None else [1.0] * len(qa_results_for_k),
        )

    return dataset_results, overall_result, results_by_k


# ==============================================================================
# 5. Data Setup & Summary Row Helpers
# ==============================================================================

benchmark_name_to_weight: dict[str, float] = {
    "privacy_qa": 0.25,
    "contractnli": 0.25,
    "maud": 0.25,
    "cuad": 0.25,
}


def setup_and_load_data(
    max_tests: int,
    sort_by_doc: bool,
    seed: int | None,
    use_mini_dataset: bool,
    use_stripped_dataset: bool = False,
) -> Tuple[List[Document], List[QAGroundTruth], List[float]]:
    all_tests, weights, used_doc_paths = [], [], set()

    base_dir = "./legalbenchragmini" if use_mini_dataset else "./data"
    if use_stripped_dataset:
        bench_dir = "benchmark_stripped" if use_mini_dataset else "benchmarks_stripped"
    else:
        bench_dir = "benchmark" if use_mini_dataset else "benchmarks"

    for dataset_name, weight in benchmark_name_to_weight.items():
        benchmark_file = f"{base_dir}/{bench_dir}/{dataset_name}.json"
        if not os.path.exists(benchmark_file):
            if use_stripped_dataset:
                raise FileNotFoundError(
                    f"Stripped benchmark file not found at '{benchmark_file}'. "
                    f"Please run `python benchmarks/legalbenchrag/prepare_stripped_benchmarks.py` first."
                )
            print(f"Warning: Benchmark file not found: {benchmark_file}. Skipping.")
            continue

        with open(benchmark_file, encoding="utf-8") as f:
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

    print(f"Total tests selected across all benchmarks: {len(all_tests)}")

    corpus, loaded_paths = [], set()
    print(f"Attempting to load {len(used_doc_paths)} required corpus documents...")
    for doc_path in sorted(list(used_doc_paths)):
        full_path = f"{base_dir}/corpus/{doc_path}"
        if not os.path.exists(full_path):
            print(f"Warning: Corpus file not found at '{full_path}'. Skipping.")
            continue
        with open(full_path, encoding="utf-8") as f:
            content = f.read()
            if content.strip():
                corpus.append(Document(file_path=doc_path, content=content))
                loaded_paths.add(doc_path)

    print(f"Successfully loaded {len(loaded_paths)} corpus documents.")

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

    if not final_tests:
        raise RuntimeError("No valid tests remaining after document filtering. Exiting.")

    return corpus, final_tests, final_weights


def create_summary_row(
    idx: int,
    config_path: str,
    strategy: Any,
    result: BenchmarkResult,
    top_k: int,
    exp_id: int,
    exp_name: str,
    variation_label: str,
    weights_label: str,
) -> Dict[str, Any]:
    row = {
        "i": idx,
        "experiment_id": exp_id,
        "experiment_name": exp_name,
        "variation": variation_label,
        "weights": weights_label,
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
        row.update({"method": "baseline_concat_centroid"})
    elif isinstance(strategy, HybridStrategy):
        row.update({
            "method": "hybrid_concat_centroid",
            "bm25_top_k": strategy.bm25_top_k,
            "fusion_top_k": strategy.fusion_top_k,
            "fusion_weight": strategy.fusion_weight,
        })

    for benchmark_name in benchmark_name_to_weight:
        avg_recall, avg_precision = result.get_avg_recall_and_precision(benchmark_name)
        avg_cov, avg_ndcg, avg_den = result.get_avg_crux_metrics(benchmark_name)
        row[f"{benchmark_name}|recall"] = avg_recall
        row[f"{benchmark_name}|precision"] = avg_precision
        row[f"{benchmark_name}|crux_coverage"] = avg_cov
        row[f"{benchmark_name}|crux_alpha_ndcg"] = avg_ndcg
        row[f"{benchmark_name}|crux_density"] = avg_den
        f1 = float("nan")
        if not (math.isnan(avg_precision) or math.isnan(avg_recall)) and (avg_precision + avg_recall > 0):
            f1 = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
        row[f"{benchmark_name}|f1_score"] = f1

    return row


class OutputLogger(object):
    def __init__(self, filename: str):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


# ==============================================================================
# 6. Chunking Helper
# ==============================================================================

async def build_chunks_for_corpus(corpus: list[Document], strategy: Any) -> list[Chunk]:
    stats_tracker.start_timer("chunking_and_summarization")
    chunk_strat = strategy.chunking_strategy
    print(f"Chunking {len(corpus)} documents using strategy '{chunk_strat.strategy_name}'...")

    chunking_params = {
        "strategy_name": chunk_strat.strategy_name,
        "chunk_size": chunk_strat.chunk_size,
        "chunk_overlap_ratio": chunk_strat.chunk_overlap_ratio,
    }
    if chunk_strat.strategy_name.startswith("summary_"):
        chunking_params["summarization_model"] = chunk_strat.summary_model
        chunking_params["summary_prompt_template"] = chunk_strat.summary_prompt_template
        chunking_params["prompt_target_char_length"] = chunk_strat.prompt_target_char_length
        chunking_params["summary_truncation_length"] = chunk_strat.summary_truncation_length
        chunking_params["use_cache"] = getattr(chunk_strat, "use_cache", True)

    tasks = [asyncio.create_task(get_chunks(document=doc, **chunking_params)) for doc in corpus]
    results = await asyncio.gather(*tasks)

    all_chunks: list[Chunk] = []
    for doc_chunks in results:
        all_chunks.extend(doc_chunks)

    stats_tracker.set("chunks_created", len(all_chunks))
    stats_tracker.stop_timer("chunking_and_summarization")
    print(f"Created {len(all_chunks)} chunks.")
    return all_chunks


# ==============================================================================
# 7. Main Ablation Orchestrator
# ==============================================================================

async def main(args):
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    logging.getLogger("bm25s").setLevel(logging.WARNING)

    if getattr(args, "cache_name", None):
        set_ai_cache_name(args.cache_name)
        print(f"AI Cache initialized to: {args.cache_name}")

    os.environ["OPENAI_API_KEY"] = credentials.ai.openai_api_key.get_secret_value()
    os.environ["COHERE_API_KEY"] = credentials.ai.cohere_api_key.get_secret_value()
    os.environ["VOYAGEAI_API_KEY"] = credentials.ai.voyageai_api_key.get_secret_value()

    stats_tracker.start_timer("overall_run")
    start_time = datetime.now()

    use_stripped = getattr(args, "use_stripped_dataset", False) and not getattr(args, "use_original_dataset", False)
    dataset_mode_str = "STRIPPED (document hints removed)" if use_stripped else "ORIGINAL (with document hints)"

    stats_tracker.start_timer("data_setup")
    corpus, tests, weights = setup_and_load_data(
        args.max_tests_per_benchmark,
        args.sort_by_document,
        args.seed,
        args.use_mini_dataset,
        use_stripped_dataset=use_stripped,
    )
    stats_tracker.stop_timer("data_setup")
    stats_tracker.set("documents_processed", len(corpus))
    stats_tracker.set("queries_processed", len(tests))

    run_name = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    results_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(results_dir, exist_ok=True)
    report_path = os.path.join(results_dir, "document_centroid_ablation_report.txt")
    sys.stdout = OutputLogger(report_path)

    print("================================================================================")
    print("LegalBench-RAG Document Centroid Concatenation Ablation")
    print(f"Started at:   {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Dataset Mode: {dataset_mode_str} ({len(corpus)} docs, {len(tests)} queries)")
    print(f"Experiments:  {args.experiments}")
    print(f"Results Dir:  {results_dir}")
    print("================================================================================")

    all_decomp_rows = []
    summary_rows = []
    comparison_overview_rows = []

    raw_emb_mem_cache: dict[str, list[float]] = {}
    docname_emb_mem_cache: dict[str, list[float]] = {}
    query_emb_mem_cache: dict[str, list[float]] = {}

    active_experiments = set(args.experiments)

    for i, config_path in enumerate(args.retrieval_configs):
        print(f"\n================================================================================")
        print(f"--- Running Config {i + 1}/{len(args.retrieval_configs)}: {config_path} ---")
        print("================================================================================")

        strategy = load_strategy_from_file(config_path)

        # Force Stage-1 retrieval depth to at least 256 for complete Decomposition tracking
        if hasattr(strategy, "embedding_top_k"):
            strategy.embedding_top_k = max(strategy.embedding_top_k, 256)
        if isinstance(strategy, HybridStrategy):
            strategy.fusion_top_k = max(strategy.fusion_top_k, 256)
            strategy.bm25_top_k = max(strategy.bm25_top_k, 256)

        all_chunks = await build_chunks_for_corpus(corpus, strategy)
        if not all_chunks:
            print(f"No chunks created for {config_path}. Skipping.")
            continue

        chunk_text_lengths = [len(chunk.content) for chunk in all_chunks]
        config_basename = os.path.basename(config_path)
        config_stem, _ = os.path.splitext(config_basename)

        # Embed all queries once (reused across all experiments and weight combinations)
        stats_tracker.start_timer("query_embedding")
        query_texts = [t.query for t in tests]
        query_embs_norm = await embed_texts_dedup(
            strategy.embedding_model,
            query_texts,
            AIEmbeddingType.QUERY,
            desc="Embedding Queries",
            memory_cache=query_emb_mem_cache,
        )
        stats_tracker.stop_timer("query_embedding")

        q_concat_2 = build_concat_queries(query_embs_norm, num_parts=2)
        q_concat_3 = build_concat_queries(query_embs_norm, num_parts=3)

        # Build shared representations as needed
        needs_raw = bool(active_experiments & {1, 2})
        needs_docname = bool(active_experiments & {3})

        raw_embs_norm = raw_doc_centroids = raw_cluster_centroids = raw_infos = None
        if needs_raw:
            stats_tracker.start_timer("raw_chunk_embedding")
            raw_contents = [chunk.content for chunk in all_chunks]
            raw_embs_norm = await embed_texts_dedup(
                strategy.embedding_model,
                raw_contents,
                AIEmbeddingType.DOCUMENT,
                desc="Raw Chunks: Processing Embeddings",
                memory_cache=raw_emb_mem_cache,
            )
            stats_tracker.stop_timer("raw_chunk_embedding")
            raw_doc_centroids, raw_cluster_centroids = compute_document_and_cluster_centroids(
                all_chunks, raw_embs_norm, chunks_per_cluster=args.chunks_per_cluster
            )
            raw_infos = [
                EmbeddingInfo(
                    document_id=chunk.file_path,
                    span=chunk.span,
                    processed_content=raw_contents[idx],
                )
                for idx, chunk in enumerate(all_chunks)
            ]

        docname_embs_norm = docname_cluster_centroids = docname_infos = None
        if needs_docname:
            stats_tracker.start_timer("docname_chunk_embedding")
            docname_contents = [
                f"Document Name: {os.path.basename(chunk.file_path)}\n\n{chunk.content}"
                for chunk in all_chunks
            ]
            docname_embs_norm = await embed_texts_dedup(
                strategy.embedding_model,
                docname_contents,
                AIEmbeddingType.DOCUMENT,
                desc="DocName Chunks: Processing Embeddings",
                memory_cache=docname_emb_mem_cache,
            )
            stats_tracker.stop_timer("docname_chunk_embedding")
            _, docname_cluster_centroids = compute_document_and_cluster_centroids(
                all_chunks, docname_embs_norm, chunks_per_cluster=args.chunks_per_cluster
            )
            docname_infos = [
                EmbeddingInfo(
                    document_id=chunk.file_path,
                    span=chunk.span,
                    processed_content=docname_contents[idx],
                )
                for idx, chunk in enumerate(all_chunks)
            ]

        # Build the exact list of ablation runs
        # Each tuple: (exp_id, exp_name, variation_label, weights_label, doc_matrix, query_matrix, infos)
        ablation_runs = []

        if 1 in active_experiments:
            exp1_weights = [
                ("chunk_heavy_0.75_0.25", "w_chunk=0.75, w_doc=0.25", [0.75, 0.25]),
                ("equal_0.50_0.50", "w_chunk=0.50, w_doc=0.50", [0.50, 0.50]),
                ("centroid_heavy_0.25_0.75", "w_chunk=0.25, w_doc=0.75", [0.25, 0.75]),
            ]
            for var_label, w_label, w_pair in exp1_weights:
                doc_mat = build_weighted_concat_matrix([raw_embs_norm, raw_doc_centroids], w_pair)
                ablation_runs.append((
                    1,
                    "Exp1_DocCentroid_Only_Concat",
                    var_label,
                    w_label,
                    doc_mat,
                    q_concat_2,
                    raw_infos,
                ))

        if 2 in active_experiments:
            exp2_weights = [
                ("chunk_heavy_0.75_0.125_0.125", "w_chunk=0.75, w_doc=0.125, w_cluster=0.125", [0.75, 0.125, 0.125]),
                ("balanced_0.50_0.25_0.25", "w_chunk=0.50, w_doc=0.25, w_cluster=0.25", [0.50, 0.25, 0.25]),
                ("equal_0.33_0.33_0.33", "w_chunk=0.333, w_doc=0.333, w_cluster=0.333", [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
                ("centroid_heavy_0.25_0.375_0.375", "w_chunk=0.25, w_doc=0.375, w_cluster=0.375", [0.25, 0.375, 0.375]),
                ("doc_dom_0.25_0.50_0.25", "w_chunk=0.25, w_doc=0.50, w_cluster=0.25", [0.25, 0.50, 0.25]),
                ("cluster_dom_0.25_0.25_0.50", "w_chunk=0.25, w_doc=0.25, w_cluster=0.50", [0.25, 0.25, 0.50]),
            ]
            for var_label, w_label, w_triple in exp2_weights:
                doc_mat = build_weighted_concat_matrix(
                    [raw_embs_norm, raw_doc_centroids, raw_cluster_centroids], w_triple
                )
                ablation_runs.append((
                    2,
                    "Exp2_DocCentroid_ClusterCentroid_Concat",
                    var_label,
                    w_label,
                    doc_mat,
                    q_concat_3,
                    raw_infos,
                ))

        if 3 in active_experiments:
            exp3_weights = [
                ("chunk_heavy_0.75_0.25", "w_chunk=0.75, w_cluster=0.25", [0.75, 0.25]),
                ("equal_0.50_0.50", "w_chunk=0.50, w_cluster=0.50", [0.50, 0.50]),
                ("centroid_heavy_0.25_0.75", "w_chunk=0.25, w_cluster=0.75", [0.25, 0.75]),
            ]
            for var_label, w_label, w_pair in exp3_weights:
                doc_mat = build_weighted_concat_matrix([docname_embs_norm, docname_cluster_centroids], w_pair)
                ablation_runs.append((
                    3,
                    "Exp3_DocName_ClusterCentroid_Concat",
                    var_label,
                    w_label,
                    doc_mat,
                    q_concat_2,
                    docname_infos,
                ))

        # Execute every ablation variant
        for exp_id, exp_name, var_label, w_label, doc_mat, q_mat, infos in ablation_runs:
            print(f"\n--------------------------------------------------------------------------------")
            print(f"[{exp_name}] Variation: {var_label} ({w_label})")
            print(f"--------------------------------------------------------------------------------")

            stats_tracker.start_timer(f"eval_{exp_name}_{var_label}")
            dataset_results, overall_result, results_by_k = await evaluate_concat_variant(
                exp_id=exp_id,
                exp_name=exp_name,
                variation_label=var_label,
                weights_label=w_label,
                doc_matrix=doc_mat,
                query_matrix=q_mat,
                embedding_infos=infos,
                chunk_text_lengths=chunk_text_lengths,
                qa_gt_list=tests,
                strategy=strategy,
                dataset_weights=weights,
                target_candidate_k=256,
            )
            stats_tracker.stop_timer(f"eval_{exp_name}_{var_label}")

            # 1. Print Decomposition Table
            print(f"\n--- Candidate Generation vs Ranking Decomposition: {exp_name} | {var_label} ---")
            print(f"{'Dataset':<15} | {'Gold spans':<10} | {'Gold in top-256':<15} | {'Gold absent':<12} | {'Below top-4':<12} | {'Below top-8':<12} | {'Below top-16':<12} | {'MRR@256':<8}")
            print("-" * 112)

            for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
                r = overall_result if name == "Overall" else dataset_results.get(name)
                if not r or r.total_gold_spans == 0:
                    continue

                print(
                    f"{name:<15} | {r.total_gold_spans:<10} | {r.gold_in_top_256:<15} | "
                    f"{r.gold_absent:<12} | {r.gold_buried_below[4]:<12} | "
                    f"{r.gold_buried_below[8]:<12} | {r.gold_buried_below[16]:<12} | {r.get_mrr():<8.4f}"
                )

                row = {
                    "config": config_basename,
                    "experiment_id": exp_id,
                    "experiment_name": exp_name,
                    "variation": var_label,
                    "weights": w_label,
                    "dataset": name,
                    "total_gold_spans": r.total_gold_spans,
                    "gold_in_top_256": r.gold_in_top_256,
                    "candidate_recall_256": round(r.gold_in_top_256 / r.total_gold_spans, 4) if r.total_gold_spans > 0 else 0,
                    "gold_absent (Generation Failure)": r.gold_absent,
                    "mrr_256": round(r.get_mrr(), 4),
                }
                for k_cut in [1, 2, 4, 8, 16, 32, 64, 128]:
                    row[f"gold_buried_below_{k_cut}"] = r.gold_buried_below[k_cut]
                all_decomp_rows.append(row)

            # Save gold ranks JSON for CDF plots
            ranks_file = os.path.join(results_dir, f"gold_ranks_{config_stem}_{exp_name}_{var_label}.json")
            all_ranks = {}
            for ds_name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
                r_ranks = overall_result if ds_name == "Overall" else dataset_results.get(ds_name)
                if r_ranks:
                    all_ranks[ds_name] = r_ranks.gold_ranks
            with open(ranks_file, "w", encoding="utf-8") as f:
                json.dump(all_ranks, f)

            # 2. Print & Save IR + CRUX Metrics across all k
            for k, result in results_by_k.items():
                print(f"--- Post-Processing results for k={k} ({exp_name} | {var_label}) ---")
                print(f"  Overall Avg Recall:     {100 * result.avg_recall:.2f}%")
                print(f"  Overall Avg Precision:  {100 * result.avg_precision:.2f}%")
                print(f"  Overall Avg F1-Score:   {100 * result.avg_f1_score:.2f}%")
                print(f"  Overall CRUX Coverage:  {result.avg_crux_coverage:.4f}")
                print(f"  Overall CRUX a-nDCG:    {result.avg_crux_alpha_ndcg:.4f}")
                print(f"  Overall CRUX Density:   {result.avg_crux_density:.4f}")

                result_filename = os.path.join(results_dir, f"{i}_{config_stem}_{exp_name}_{var_label}_k{k}.json")
                with open(result_filename, "w", encoding="utf-8") as f:
                    f.write(result.model_dump_json(indent=2))

                summary_rows.append(
                    create_summary_row(
                        idx=i,
                        config_path=config_path,
                        strategy=strategy,
                        result=result,
                        top_k=k,
                        exp_id=exp_id,
                        exp_name=exp_name,
                        variation_label=var_label,
                        weights_label=w_label,
                    )
                )

            # Add compact overview row at k=8 (or middle k) for quick side-by-side table
            ref_k = 8 if 8 in results_by_k else strategy.rerank_top_k[0]
            ref_res = results_by_k[ref_k]
            comparison_overview_rows.append({
                "exp": exp_name,
                "var": var_label,
                "top256": f"{overall_result.gold_in_top_256}/{overall_result.total_gold_spans}",
                "absent": overall_result.gold_absent,
                "below_4": overall_result.gold_buried_below[4],
                "below_16": overall_result.gold_buried_below[16],
                "mrr256": overall_result.get_mrr(),
                "ref_k": ref_k,
                "recall": ref_res.avg_recall,
                "precision": ref_res.avg_precision,
                "f1": ref_res.avg_f1_score,
                "crux_cov": ref_res.avg_crux_coverage,
                "crux_ndcg": ref_res.avg_crux_alpha_ndcg,
                "crux_den": ref_res.avg_crux_density,
            })

    # Print side-by-side ablation overview table
    if comparison_overview_rows:
        print("\n==========================================================================================================================================")
        print("SIDE-BY-SIDE ABLATION SUMMARY (Overall)")
        print("==========================================================================================================================================")
        print(
            f"{'Experiment':<38} | {'Variation':<32} | {'Top-256':<11} | {'Absent':<6} | {'<4':<5} | {'<16':<5} | "
            f"{'MRR':<6} | {'R@k':<7} | {'P@k':<7} | {'Cov':<6} | {'a-nDCG':<6}"
        )
        print("-" * 145)
        for ov in comparison_overview_rows:
            print(
                f"{ov['exp']:<38} | {ov['var']:<32} | {ov['top256']:<11} | {ov['absent']:<6} | {ov['below_4']:<5} | "
                f"{ov['below_16']:<5} | {ov['mrr256']:<6.4f} | {100 * ov['recall']:>6.2f}% | "
                f"{100 * ov['precision']:>6.2f}% | {ov['crux_cov']:<6.4f} | {ov['crux_ndcg']:<6.4f}"
            )

    # Save CSV outputs
    if all_decomp_rows:
        df_decomp = pd.DataFrame(all_decomp_rows)
        decomp_csv = os.path.join(results_dir, "decomposition_summary.csv")
        df_decomp.to_csv(decomp_csv, index=False)
        print(f'\nDecomposition summary saved to: "{decomp_csv}"')

    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        summary_csv = os.path.join(results_dir, "results_summary.csv")
        df_summary.to_csv(summary_csv, index=False)
        print(f'Overall Benchmark summary saved to: "{summary_csv}"')

    stats_tracker.stop_timer("overall_run")
    stats_report_content = stats_tracker.report()
    stats_path = os.path.join(results_dir, "stats.txt")
    with open(stats_path, "w", encoding="utf-8") as f:
        f.write(stats_report_content)
    print(f'\nOperational stats saved to: "{stats_path}"')
    print("\n" + stats_report_content)

    end_time = datetime.now()
    print(f"\nBenchmark run '{run_name}' finished at {end_time.strftime('%Y-%m-%d %H:%M:%S')} (Duration: {end_time - start_time})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LegalBench-RAG Document Centroid Concatenation Ablation (Decomposition, IR & CRUX)."
    )
    parser.add_argument(
        "--retrieval-configs", "-rc",
        nargs="+", required=True,
        help="One or more paths to retrieval strategy JSON config files (e.g., configs/standard_rag.json).",
    )
    parser.add_argument(
        "--max-tests-per-benchmark", "-m", type=int, default=-1,
        help="Maximum number of tests to sample from each sub-benchmark (-1 runs all).",
    )
    parser.add_argument(
        "--sort-by-document", action="store_true",
        help="Sort tests by document.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed when subsampling.",
    )
    parser.add_argument(
        "--results-dir", type=str, default="./results/decomposition_document_centroid_ablation",
        help="Base directory to save the output run folder.",
    )
    parser.add_argument(
        "--cache-name", type=str, default=None,
        help="Cache database name to use for embeddings (e.g. ai_cache or decomp_docname).",
    )
    parser.add_argument(
        "--use-mini-dataset", action="store_true",
        help="Use the legalbenchragmini dataset instead of the full dataset.",
    )
    parser.add_argument(
        "--use-stripped-dataset", action="store_true",
        help="Use the stripped benchmark dataset (with document hints removed).",
    )
    parser.add_argument(
        "--use-original-dataset", action="store_true",
        help="Explicitly use the original benchmark dataset.",
    )
    parser.add_argument(
        "--experiments", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3],
        help="Which experiments to run: 1=DocCentroid only, 2=DocCentroid+ClusterCentroid, 3=DocName+ClusterCentroid.",
    )
    parser.add_argument(
        "--chunks-per-cluster", type=int, default=5,
        help="Target chunks per KMeans cluster within each document (default: 5).",
    )

    args = parser.parse_args()
    asyncio.run(main(args))
