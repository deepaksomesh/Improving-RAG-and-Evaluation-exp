import argparse
import asyncio
import gc
import glob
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

import diskcache as dc
import numpy as np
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
else:
    os.environ["SAC_CACHE_DIR"] = str(pathlib.Path.cwd() / "data" / "cache")
    os.environ["SAC_SUMMARIES_DIR"] = str(pathlib.Path.cwd() / "data" / "summaries")

from sac_rag.data_models import Benchmark, Document, QAGroundTruth, RetrievedSnippet
from sac_rag.methods.baseline import BaselineRetrievalStrategy, EmbeddingInfo
from sac_rag.methods.hybrid import HybridStrategy
from sac_rag.utils.ai import (
    AIEmbeddingModel,
    AIEmbeddingType,
    ai_embedding,
    cache as ai_cache_proxy,
    generate_document_summary,
    get_embeddings_cache_key,
    set_ai_cache_name,
)
from sac_rag.utils.chunking import Chunk, get_chunks
from sac_rag.utils.config_loader import load_strategy_from_file
from sac_rag.utils.credentials import credentials
from sac_rag.utils.stats_tracker import stats_tracker
from sac_rag.utils.utils import sanitize_filename


# ==============================================================================
# 1. CRUX Evaluation Logic
# ==============================================================================

def evaluate_crux_deterministic(
    qa_gt: QAGroundTruth,
    retrieved_snippets: list[RetrievedSnippet],
    k_values: list[int],
) -> dict[int, dict[str, float]]:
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
        from sac_rag.data_models import sort_and_merge_spans

        retrieved_by_file = {}
        for snippet in self.retrieved_snippets:
            retrieved_by_file.setdefault(snippet.file_path, []).append(snippet.span)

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
            retrieved_by_file.setdefault(snippet.file_path, []).append(snippet.span)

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
            raise ValueError("Length mismatch")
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


def check_overlap(chunk_span: tuple[int, int], gt_span: tuple[int, int]) -> bool:
    overlap_start = max(chunk_span[0], gt_span[0])
    overlap_end = min(chunk_span[1], gt_span[1])
    return overlap_end > overlap_start


# ==============================================================================
# 3. Smart Multi-Cache Embedding & Exact Vector Search Helpers
# ==============================================================================

def discover_fallback_cache_dbs(primary_cache_name: str | None, explicit_extras: list[str] | None = None) -> list[dc.Cache]:
    """
    Opens any secondary `.db` diskcache directories in SAC_CACHE_DIR (e.g. `ai_cache`, `decomp_docname`)
    in safe read-only fallback mode so pre-existing embeddings are harvested without duplicate API costs.
    """
    cache_base = os.environ.get("SAC_CACHE_DIR", str(pathlib.Path.cwd() / "data" / "cache"))
    primary_name = primary_cache_name or "ai_cache"
    primary_path = os.path.normpath(os.path.join(cache_base, f"{primary_name}.db"))

    candidate_paths: list[str] = []
    if explicit_extras:
        for name in explicit_extras:
            p = os.path.normpath(os.path.join(cache_base, name if name.endswith(".db") else f"{name}.db"))
            if p != primary_path and os.path.exists(p):
                candidate_paths.append(p)

    for p in sorted(glob.glob(os.path.join(cache_base, "*.db"))):
        norm_p = os.path.normpath(p)
        # Skip SQLite-Vec vector DBs (`*_vec.db`) and the primary cache
        if norm_p == primary_path or norm_p.endswith("_vec.db") or not os.path.isdir(norm_p):
            continue
        if norm_p not in candidate_paths:
            candidate_paths.append(norm_p)

    opened: list[dc.Cache] = []
    for p in candidate_paths:
        try:
            opened.append(dc.Cache(p, size_limit=50 * (1024 ** 3)))
        except Exception as e:
            print(f"Note: Skipping fallback cache {os.path.basename(p)} ({e}).")
    if opened:
        names = [os.path.basename(c.directory) for c in opened]
        print(f"SmartCache: Registered fallback cache DBs: {names}")
    return opened


def _clear_ai_mem_cache() -> None:
    """Safely clears `_CacheProxy._mem_cache` if the local `ai.py` defines it."""
    mem_cache = getattr(ai_cache_proxy, "_mem_cache", None)
    if isinstance(mem_cache, dict):
        mem_cache.clear()


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-10, norms)
    return (vectors / norms).astype(np.float32)


async def fetch_embeddings_smart(
    model: AIEmbeddingModel,
    texts: list[str],
    embedding_type: AIEmbeddingType,
    desc: str,
    fallback_caches: list[dc.Cache],
    in_memory_cache: dict[str, list[float]] | None = None,
) -> np.ndarray:
    """
    Smart embedding fetcher:
      1. Deduplicates identical strings (saves API cost & disk lookups on boilerplate chunks/queries).
      2. Checks in-memory cache (if provided) and active primary `diskcache` (`ai_cache_proxy`).
      3. Probes fallback `diskcache` DBs (skipping DBs that miss 5 probe samples in <10ms!) to harvest
         embeddings created by earlier runs under other `--cache-name`s, promoting hits to primary cache.
      4. Calls `ai_embedding` ONLY for truly uncached unique strings (immediately persisted batch-by-batch).
      5. Returns compact L2-normalized `np.ndarray` of shape `(len(texts), dim)`.
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    # Step 1: Deduplicate identical texts
    unique_texts: list[str] = []
    text_to_indices: dict[str, list[int]] = {}
    for idx, t in enumerate(texts):
        if t not in text_to_indices:
            text_to_indices[t] = []
            unique_texts.append(t)
        text_to_indices[t].append(idx)

    print(f"  [{desc}] {len(texts)} total items -> {len(unique_texts)} unique strings to resolve.")

    unique_vecs: dict[str, list[float]] = {}
    missing_after_primary: list[str] = []

    # Step 2: Check in-memory cache + primary cache
    for t in unique_texts:
        if in_memory_cache is not None and t in in_memory_cache:
            unique_vecs[t] = in_memory_cache[t]
            stats_tracker.increment("embeddings_from_cache")
            continue

        ck = get_embeddings_cache_key(model, t, embedding_type, normalize=True)
        try:
            cached = ai_cache_proxy.get(ck)
        except Exception:
            cached = None
        if cached is not None:
            unique_vecs[t] = cached
            if in_memory_cache is not None:
                in_memory_cache[t] = cached
            stats_tracker.increment("embeddings_from_cache")
        else:
            missing_after_primary.append(t)

    primary_hits = len(unique_texts) - len(missing_after_primary)
    print(f"  [{desc}] Primary cache hits: {primary_hits}/{len(unique_texts)}")

    # Step 3: Check fallback caches (probing 5 sample keys first to avoid slow scans on empty/unrelated DBs)
    still_missing = missing_after_primary
    if still_missing and fallback_caches:
        for fb_cache in fallback_caches:
            if not still_missing:
                break
            sample_indices = sorted({0, len(still_missing) // 4, len(still_missing) // 2, (3 * len(still_missing)) // 4, len(still_missing) - 1})
            probe_hit = False
            for s_idx in sample_indices:
                probe_key = get_embeddings_cache_key(model, still_missing[s_idx], embedding_type, normalize=True)
                try:
                    if fb_cache.get(probe_key) is not None:
                        probe_hit = True
                        break
                except Exception:
                    break
            if not probe_hit:
                continue

            next_missing: list[str] = []
            harvested = 0
            for t in still_missing:
                ck = get_embeddings_cache_key(model, t, embedding_type, normalize=True)
                val = None
                try:
                    val = fb_cache.get(ck)
                except Exception:
                    val = None
                if val is not None:
                    unique_vecs[t] = val
                    try:
                        ai_cache_proxy.set(ck, val)
                    except Exception:
                        pass
                    if in_memory_cache is not None:
                        in_memory_cache[t] = val
                    stats_tracker.increment("embeddings_from_cache")
                    harvested += 1
                else:
                    next_missing.append(t)
            if harvested > 0:
                print(f"  [{desc}] Harvested {harvested} embeddings from fallback cache '{os.path.basename(fb_cache.directory)}'")
            still_missing = next_missing

    # Step 4: Call API only for genuinely uncached strings
    if still_missing:
        print(f"  [{desc}] Fetching {len(still_missing)} uncached embeddings from {model.company}/{model.model}...")
        pbar = tqdm(total=len(still_missing), desc=f"{desc} ({model.model})", ncols=100)

        def progress_callback():
            pbar.update(1)

        fetched = await ai_embedding(
            model,
            still_missing,
            embedding_type,
            callback=progress_callback,
            normalize=True,
        )
        pbar.close()

        if len(fetched) != len(still_missing):
            raise ValueError(f"Embedding mismatch in {desc}: expected {len(still_missing)}, got {len(fetched)}.")

        for t, vec in zip(still_missing, fetched):
            unique_vecs[t] = vec
            if in_memory_cache is not None:
                in_memory_cache[t] = vec

    # Step 5: Assemble dense float32 matrix aligned with original `texts`
    result_list = [unique_vecs[t] for t in texts]
    emb_np = np.array(result_list, dtype=np.float32)
    return l2_normalize(emb_np)


def compute_top_k_indices_and_scores(
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    top_k: int,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact top-k cosine similarity / L2 search on unit-normalized vectors.
    Identical ranking order to SQLite-Vec `vec_items` L2 distance.
    Uses GPU PyTorch if available, falling back cleanly to CPU NumPy BLAS.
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
                    sims = q_batch @ doc_t.T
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
        print(f"Note: Using CPU NumPy search ({e}).")

    all_indices = []
    all_scores = []
    for start in range(0, query_matrix.shape[0], batch_size):
        q_batch = query_matrix[start:start + batch_size]
        sims = q_batch @ doc_matrix.T
        part_idx = np.argpartition(-sims, effective_k - 1, axis=1)[:, :effective_k]
        row_idx = np.arange(sims.shape[0])[:, None]
        part_scores = sims[row_idx, part_idx]
        order = np.argsort(-part_scores, axis=1)
        all_indices.append(part_idx[row_idx, order])
        all_scores.append(part_scores[row_idx, order])

    return np.vstack(all_indices), np.vstack(all_scores)


# ==============================================================================
# 4. Data Setup & Summary Row Helpers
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
    method_label: str,
    config_path: str,
    strategy: Any,
    result: BenchmarkResult,
    top_k: int,
) -> Dict[str, Any]:
    row = {
        "i": idx,
        "ablation_method": method_label,
        "config_file": config_path,
        "recall": result.avg_recall,
        "precision": result.avg_precision,
        "f1_score": result.avg_f1_score,
        "crux_coverage": result.avg_crux_coverage,
        "crux_alpha_ndcg": result.avg_crux_alpha_ndcg,
        "crux_density": result.avg_crux_density,
        "chunk_strategy_name": strategy.chunking_strategy.strategy_name,
        "chunk_size": strategy.chunking_strategy.chunk_size,
        "chunk_overlap_ratio": strategy.chunking_strategy.chunk_overlap_ratio,
        "embedding_model_company": strategy.embedding_model.company,
        "embedding_model_name": strategy.embedding_model.model,
        "embedding_top_k": strategy.embedding_top_k,
        "rerank_model_company": strategy.rerank_model.company if strategy.rerank_model else None,
        "rerank_model_name": strategy.rerank_model.model if strategy.rerank_model else None,
        "rerank_top_k": top_k,
    }

    if isinstance(strategy, BaselineRetrievalStrategy):
        row.update({"method": method_label})
    elif isinstance(strategy, HybridStrategy):
        row.update({
            "method": f"{method_label}_hybrid",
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
# 5. Smart Chunking & Evaluation Pipeline
# ==============================================================================

async def precompute_sac_summaries(corpus: list[Document], sac_strategy: Any) -> dict[str, str]:
    """
    Precomputes/loads SAC document summaries ONCE across the entire corpus.
    Because document summaries do not depend on `chunk_size` or `embedding_model`,
    all 4 chunk sizes and both embedding models reuse these exact summaries with zero repeat API cost.
    """
    chunk_strat = sac_strategy.chunking_strategy
    summaries_dir = pathlib.Path(os.environ.get("SAC_SUMMARIES_DIR", pathlib.Path.cwd() / "data" / "summaries"))
    print(f"SmartCache: Loading/generating SAC document summaries for {len(corpus)} docs (reused across all chunk sizes & models)...")

    tasks = [
        asyncio.create_task(
            generate_document_summary(
                document_file_path=doc.file_path,
                document_content=doc.content,
                summarization_model=chunk_strat.summary_model,
                summary_prompt_template=chunk_strat.summary_prompt_template,
                prompt_target_char_length=chunk_strat.prompt_target_char_length,
                truncate_char_length=chunk_strat.summary_truncation_length,
                use_cache=getattr(chunk_strat, "use_cache", True),
                summaries_output_dir_base=summaries_dir,
            )
        )
        for doc in corpus
    ]
    results = await asyncio.gather(*tasks)
    return {doc.file_path: summary for doc, summary in zip(corpus, results)}


async def build_base_chunks_for_size(corpus: list[Document], base_strategy: Any, chunk_size: int, overlap_ratio: float) -> list[Chunk]:
    """Computes/loads RCTS chunks for a given chunk_size once, reused by Standard, DocName, and SAC."""
    tasks = [
        asyncio.create_task(
            get_chunks(
                document=doc,
                strategy_name=base_strategy.chunking_strategy.strategy_name,
                chunk_size=chunk_size,
                chunk_overlap_ratio=overlap_ratio,
            )
        )
        for doc in corpus
    ]
    results = await asyncio.gather(*tasks)
    all_chunks: list[Chunk] = []
    for doc_chunks in results:
        all_chunks.extend(doc_chunks)
    return all_chunks


async def evaluate_single_run(
    run_tag: str,
    method_label: str,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    embedding_infos: list[EmbeddingInfo],
    chunk_text_lengths: list[int],
    tests: list[QAGroundTruth],
    strategy: Any,
    weights: list[float],
    target_candidate_k: int = 256,
) -> Tuple[Dict[str, DecompositionResult], DecompositionResult, Dict[int, BenchmarkResult]]:
    final_k_values = strategy.rerank_top_k
    if not final_k_values:
        raise ValueError("No 'rerank_top_k' list found in strategy config.")

    fetch_k = max(target_candidate_k, max(final_k_values))
    top_indices, top_scores = await asyncio.to_thread(
        compute_top_k_indices_and_scores, doc_matrix, query_matrix, fetch_k
    )

    dataset_results = {name: DecompositionResult(name) for name in ["contractnli", "maud", "cuad", "privacy_qa"]}
    overall_result = DecompositionResult("Overall")
    full_query_results = []
    token_limit = getattr(strategy, "token_limit", None)

    for q_idx, qa_gt in enumerate(tqdm(tests, desc=f"Evaluating {run_tag}", leave=False)):
        dataset_name = "privacy_qa"
        for tag in qa_gt.tags:
            if tag in dataset_results:
                dataset_name = tag
                break

        cand_idxs = top_indices[q_idx]
        cand_scores = top_scores[q_idx]

        retrieved_snippets: list[RetrievedSnippet] = []
        remaining_tokens = token_limit
        for c_idx, sc in zip(cand_idxs, cand_scores):
            meta = embedding_infos[int(c_idx)]
            raw_len = chunk_text_lengths[int(c_idx)]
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
                    score=float(sc),
                    full_chunk_text=meta.processed_content,
                )
            )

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
            weights=weights if weights is not None else [1.0] * len(qa_results_for_k),
        )

    return dataset_results, overall_result, results_by_k


def parse_embedding_model_spec(spec: str) -> AIEmbeddingModel:
    """Parses 'company/model' or bare model name into an AIEmbeddingModel."""
    if "/" in spec:
        company, model = spec.split("/", 1)
        return AIEmbeddingModel(company=company.strip(), model=model.strip())
    if spec.startswith("gemini"):
        return AIEmbeddingModel(company="google", model=spec)
    return AIEmbeddingModel(company="openai", model=spec)


# ==============================================================================
# 6. Main Orchestrator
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

    corpus, tests, weights = setup_and_load_data(
        args.max_tests_per_benchmark,
        args.sort_by_document,
        args.seed,
        args.use_mini_dataset,
        use_stripped_dataset=use_stripped,
    )

    if args.resume_dir:
        results_dir = args.resume_dir
        os.makedirs(results_dir, exist_ok=True)
        run_name = os.path.basename(os.path.normpath(results_dir))
    else:
        run_name = start_time.strftime("%Y-%m-%d_%H-%M-%S")
        results_dir = os.path.join(args.results_dir, run_name)
        os.makedirs(results_dir, exist_ok=True)

    report_path = os.path.join(results_dir, "chunksize_model_ablation_report.txt")
    sys.stdout = OutputLogger(report_path)

    embedding_models = [parse_embedding_model_spec(m) for m in args.embedding_models]
    methods = [m.lower() for m in args.methods]
    chunk_sizes = args.chunk_sizes

    print("================================================================================")
    print("LegalBench-RAG Chunk Size & Embedding Model Ablation")
    print(f"Started at:       {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Dataset Mode:     {dataset_mode_str} ({len(corpus)} docs, {len(tests)} queries)")
    print(f"Methods:          {methods}")
    print(f"Chunk Sizes:      {chunk_sizes} (overlap={args.overlap_ratio})")
    print(f"Embedding Models: {[f'{m.company}/{m.model}' for m in embedding_models]}")
    print(f"Standard Config:  {args.standard_config}")
    print(f"SAC Config:       {args.sac_config}")
    print(f"Results Dir:      {results_dir}")
    print("================================================================================")

    base_standard_strategy = load_strategy_from_file(args.standard_config)
    base_sac_strategy = load_strategy_from_file(args.sac_config)

    # Open read-only fallback caches so any pre-existing embeddings in sibling cache DBs are reused
    fallback_caches = discover_fallback_cache_dbs(
        getattr(args, "cache_name", None), getattr(args, "extra_cache_names", None)
    )

    # Track completed runs for seamless --resume-dir support
    decomp_csv_path = os.path.join(results_dir, "decomposition_summary.csv")
    summary_csv_path = os.path.join(results_dir, "results_summary.csv")

    all_decomp_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    completed_run_tags: set[str] = set()

    if args.resume_dir and os.path.exists(decomp_csv_path) and os.path.exists(summary_csv_path):
        prev_decomp = pd.read_csv(decomp_csv_path)
        prev_summary = pd.read_csv(summary_csv_path)
        all_decomp_rows = prev_decomp.to_dict(orient="records")
        summary_rows = prev_summary.to_dict(orient="records")
        if "run_tag" in prev_decomp.columns:
            completed_run_tags = set(prev_decomp["run_tag"].astype(str).unique())
        print(f"Resume Mode: Found {len(completed_run_tags)} completed runs in {results_dir}. They will be skipped.")

    # Pre-compute/load SAC document summaries ONCE if SAC is requested
    doc_summaries: dict[str, str] = {}
    if "sac" in methods:
        doc_summaries = await precompute_sac_summaries(corpus, base_sac_strategy)

    # Step 1: Pre-compute and retain normalized query embeddings ONCE per embedding model
    query_texts = [t.query for t in tests]
    query_embs_by_model: dict[str, np.ndarray] = {}
    for emb_model in embedding_models:
        model_key = f"{emb_model.company}/{emb_model.model}"
        q_mem_cache: dict[str, list[float]] = {}
        query_embs_by_model[model_key] = await fetch_embeddings_smart(
            emb_model,
            query_texts,
            AIEmbeddingType.QUERY,
            desc=f"Queries [{emb_model.model}]",
            fallback_caches=fallback_caches,
            in_memory_cache=q_mem_cache,
        )
        # Keep host RAM low by clearing _CacheProxy's unbounded _mem_cache after copying to float32 ndarray
        _clear_ai_mem_cache()
        gc.collect()

    # Step 2: Run all (chunk_size -> method -> embedding_model) experiments
    # Grouping by chunk_size first computes RCTS splits only ONCE per chunk_size!
    run_idx = len(completed_run_tags)
    comparison_overview_rows: list[dict[str, Any]] = []

    for chunk_size in chunk_sizes:
        print(f"\n################################################################################")
        print(f"CHUNK SIZE = {chunk_size} (overlap = {args.overlap_ratio})")
        print(f"################################################################################")

        # Compute base RCTS chunks once per chunk size
        base_chunks = await build_base_chunks_for_size(corpus, base_standard_strategy, chunk_size, args.overlap_ratio)
        print(f"Chunking: Created {len(base_chunks)} base chunks at chunk_size={chunk_size}.")
        chunk_text_lengths = [len(c.content) for c in base_chunks]

        for method_label in methods:
            if method_label == "standard":
                template_strat = base_standard_strategy
                config_path = args.standard_config
                chunk_contents = [c.content for c in base_chunks]
            elif method_label == "docname":
                template_strat = base_standard_strategy
                config_path = args.standard_config
                chunk_contents = [
                    f"Document Name: {os.path.basename(c.file_path)}\n\n{c.content}"
                    for c in base_chunks
                ]
            elif method_label == "sac":
                template_strat = base_sac_strategy
                config_path = args.sac_config
                if base_sac_strategy.chunking_strategy.strategy_name == "summary_rcts":
                    chunk_contents = [
                        (f"[document summary] {doc_summaries[c.file_path]}\n[content] {c.content}"
                         if doc_summaries.get(c.file_path) else c.content)
                        for c in base_chunks
                    ]
                else:
                    # Fallback if a custom SAC strategy uses e.g. summary_naive
                    custom_chunks = await build_base_chunks_for_size(corpus, base_sac_strategy, chunk_size, args.overlap_ratio)
                    chunk_contents = [c.content for c in custom_chunks]
            else:
                raise ValueError(f"Unsupported method '{method_label}'. Expected standard, sac, or docname.")

            embedding_infos = [
                EmbeddingInfo(
                    document_id=c.file_path,
                    span=c.span,
                    processed_content=chunk_contents[c_i],
                )
                for c_i, c in enumerate(base_chunks)
            ]

            for emb_model in embedding_models:
                model_key = f"{emb_model.company}/{emb_model.model}"
                model_slug = emb_model.model.replace("/", "_").replace("-", "_")
                run_tag = f"{method_label}_cs{chunk_size}_{model_slug}"

                if run_tag in completed_run_tags:
                    print(f"\n[Skip] Already completed: {run_tag}")
                    continue

                print(f"\n================================================================================")
                print(f"Running [{run_tag}] -> Method={method_label.upper()} | ChunkSize={chunk_size} | Model={model_key}")
                print(f"================================================================================")

                # Construct fresh strategy clone for reporting/evaluation
                cur_strat = template_strat.model_copy(deep=True)
                cur_strat.chunking_strategy.chunk_size = chunk_size
                cur_strat.chunking_strategy.chunk_overlap_ratio = args.overlap_ratio
                cur_strat.embedding_model = emb_model
                cur_strat.embedding_top_k = max(getattr(cur_strat, "embedding_top_k", 256), 256)

                doc_matrix = await fetch_embeddings_smart(
                    emb_model,
                    chunk_contents,
                    AIEmbeddingType.DOCUMENT,
                    desc=f"Chunks [{run_tag}]",
                    fallback_caches=fallback_caches,
                    in_memory_cache=None,  # Already bounded in float32 doc_matrix + diskcache
                )
                # Clear unbounded Python list[float] cache in _CacheProxy to stay well below 40 GB node RAM
                _clear_ai_mem_cache()
                gc.collect()

                query_matrix = query_embs_by_model[model_key]

                dataset_results, overall_result, results_by_k = await evaluate_single_run(
                    run_tag=run_tag,
                    method_label=method_label,
                    doc_matrix=doc_matrix,
                    query_matrix=query_matrix,
                    embedding_infos=embedding_infos,
                    chunk_text_lengths=chunk_text_lengths,
                    tests=tests,
                    strategy=cur_strat,
                    weights=weights,
                    target_candidate_k=256,
                )

                # Release matrix memory immediately after evaluation
                del doc_matrix
                gc.collect()

                # 1. Print & Record Decomposition Table
                print(f"\n--- Candidate Generation vs Ranking Decomposition for {run_tag} ---")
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
                        "run_tag": run_tag,
                        "method": method_label,
                        "chunk_size": chunk_size,
                        "embedding_model": model_key,
                        "config": os.path.basename(config_path),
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
                ranks_file = os.path.join(results_dir, f"gold_ranks_{run_tag}.json")
                all_ranks = {
                    ds: (overall_result if ds == "Overall" else dataset_results[ds]).gold_ranks
                    for ds in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]
                    if ds == "Overall" or ds in dataset_results
                }
                with open(ranks_file, "w", encoding="utf-8") as f:
                    json.dump(all_ranks, f)

                # 2. Print & Save IR + CRUX Metrics across all k
                for k, result in results_by_k.items():
                    print(f"--- Post-Processing results for k={k} ({run_tag}) ---")
                    print(f"  Overall Avg Recall:     {100 * result.avg_recall:.2f}%")
                    print(f"  Overall Avg Precision:  {100 * result.avg_precision:.2f}%")
                    print(f"  Overall Avg F1-Score:   {100 * result.avg_f1_score:.2f}%")
                    print(f"  Overall CRUX Coverage:  {result.avg_crux_coverage:.4f}")
                    print(f"  Overall CRUX a-nDCG:    {result.avg_crux_alpha_ndcg:.4f}")
                    print(f"  Overall CRUX Density:   {result.avg_crux_density:.4f}")

                    if not args.skip_detailed_json:
                        result_filename = os.path.join(results_dir, f"{run_idx}_{run_tag}_k{k}.json")
                        with open(result_filename, "w", encoding="utf-8") as f:
                            f.write(result.model_dump_json(indent=2))

                    summary_row = create_summary_row(run_idx, method_label, config_path, cur_strat, result, k)
                    summary_row["run_tag"] = run_tag
                    summary_rows.append(summary_row)

                # Flush incremental CSVs immediately after each finished run for crash safety
                pd.DataFrame(all_decomp_rows).to_csv(decomp_csv_path, index=False)
                pd.DataFrame(summary_rows).to_csv(summary_csv_path, index=False)
                pd.DataFrame(summary_rows).to_csv(os.path.join(results_dir, "summary.csv"), index=False)

                ref_k = 8 if 8 in results_by_k else cur_strat.rerank_top_k[0]
                ref_res = results_by_k[ref_k]
                comparison_overview_rows.append({
                    "method": method_label,
                    "chunk_size": chunk_size,
                    "model": emb_model.model,
                    "top256": f"{overall_result.gold_in_top_256}/{overall_result.total_gold_spans}",
                    "absent": overall_result.gold_absent,
                    "below_4": overall_result.gold_buried_below[4],
                    "below_16": overall_result.gold_buried_below[16],
                    "mrr256": overall_result.get_mrr(),
                    "ref_k": ref_k,
                    "recall": ref_res.avg_recall,
                    "precision": ref_res.avg_precision,
                    "crux_cov": ref_res.avg_crux_coverage,
                    "crux_ndcg": ref_res.avg_crux_alpha_ndcg,
                })
                run_idx += 1

    # Close fallback cache handles cleanly
    for fb_cache in fallback_caches:
        try:
            fb_cache.close()
        except Exception:
            pass

    if comparison_overview_rows:
        print("\n=========================================================================================================================================")
        print("SIDE-BY-SIDE CHUNK SIZE & MODEL ABLATION SUMMARY (Overall)")
        print("=========================================================================================================================================")
        print(
            f"{'Method':<10} | {'Size':<6} | {'Model':<24} | {'Top-256':<11} | {'Absent':<6} | "
            f"{'<4':<5} | {'<16':<5} | {'MRR':<6} | {'R@k':<7} | {'P@k':<7} | {'Cov':<6} | {'a-nDCG':<6}"
        )
        print("-" * 138)
        for ov in comparison_overview_rows:
            print(
                f"{ov['method']:<10} | {ov['chunk_size']:<6} | {ov['model']:<24} | {ov['top256']:<11} | "
                f"{ov['absent']:<6} | {ov['below_4']:<5} | {ov['below_16']:<5} | {ov['mrr256']:<6.4f} | "
                f"{100 * ov['recall']:>6.2f}% | {100 * ov['precision']:>6.2f}% | "
                f"{ov['crux_cov']:<6.4f} | {ov['crux_ndcg']:<6.4f}"
            )

    stats_tracker.stop_timer("overall_run")
    stats_report_content = stats_tracker.report()
    stats_path = os.path.join(results_dir, "stats.txt")
    with open(stats_path, "w", encoding="utf-8") as f:
        f.write(stats_report_content)

    print(f'\nDecomposition summary saved to: "{decomp_csv_path}"')
    print(f'Overall Benchmark summary saved to: "{summary_csv_path}"')
    print(f'Operational stats saved to: "{stats_path}"')
    print("\n" + stats_report_content)

    end_time = datetime.now()
    print(f"\nAll ablation experiments finished at {end_time.strftime('%Y-%m-%d %H:%M:%S')} (Duration: {end_time - start_time})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Unified Chunk Size & Embedding Model Ablation across Standard, SAC, and DocName."
    )
    parser.add_argument(
        "--standard-config", type=str, default="configs/standard_rag.json",
        help="Config JSON path for Standard and DocName methods (default: configs/standard_rag.json).",
    )
    parser.add_argument(
        "--sac-config", type=str, default="configs/default.json",
        help="Config JSON path for SAC method (default: configs/default.json).",
    )
    parser.add_argument(
        "--methods", nargs="+", default=["standard", "sac", "docname"], choices=["standard", "sac", "docname"],
        help="Methods to include in the ablation (default: standard sac docname).",
    )
    parser.add_argument(
        "--chunk-sizes", nargs="+", type=int, default=[1000, 1400, 1800, 2200],
        help="Chunk sizes to sweep (default: 1000 1400 1800 2200).",
    )
    parser.add_argument(
        "--overlap-ratio", type=float, default=0.1,
        help="Chunk overlap ratio (default: 0.1 for 10%% overlap).",
    )
    parser.add_argument(
        "--embedding-models", nargs="+", default=["google/gemini-embedding-001", "openai/text-embedding-3-large"],
        help="Embedding models as company/model strings.",
    )
    parser.add_argument(
        "--max-tests-per-benchmark", "-m", type=int, default=-1,
        help="Maximum tests per sub-benchmark (-1 runs all 6,710).",
    )
    parser.add_argument("--sort-by-document", action="store_true", help="Sort tests by document.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed when subsampling.")
    parser.add_argument(
        "--results-dir", type=str, default="./results/decomposition_chunksize_model_ablation",
        help="Base output directory for results.",
    )
    parser.add_argument(
        "--resume-dir", type=str, default=None,
        help="Optional existing run directory to resume interrupted experiments from.",
    )
    parser.add_argument(
        "--cache-name", type=str, default=None,
        help="Primary AI cache DB name (default: ai_cache).",
    )
    parser.add_argument(
        "--extra-cache-names", nargs="+", default=None,
        help="Additional fallback cache DB names in SAC_CACHE_DIR to check before calling embedding APIs.",
    )
    parser.add_argument("--use-mini-dataset", action="store_true", help="Use legalbenchragmini instead of full dataset.")
    parser.add_argument("--use-stripped-dataset", action="store_true", help="Use stripped benchmarks copy.")
    parser.add_argument("--use-original-dataset", action="store_true", help="Explicitly use original benchmarks.")
    parser.add_argument(
        "--skip-detailed-json", action="store_true",
        help="Skip writing per-(run, k) full QAResult JSON files to save disk space.",
    )

    args = parser.parse_args()
    asyncio.run(main(args))
