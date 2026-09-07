import argparse
import asyncio
import logging
import math
import os
import pathlib
import random
from typing import List, Tuple, Dict, Any
import pandas as pd
from pydantic import BaseModel, computed_field, model_validator
from functools import cached_property
from tqdm import tqdm
from typing_extensions import Self
from datetime import datetime

import sys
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


# --- Pydantic Models for this Benchmark's Evaluation Logic ---
class QAResult(BaseModel):
    qa_gt: QAGroundTruth
    retrieved_snippets: list[RetrievedSnippet]

    @cached_property
    def _relevant_retrieved_length(self) -> int:
        """Calculates the total character overlap. Is cached after the first call."""
        overlap_len = 0
        for snippet in self.retrieved_snippets:
            for gt_snippet in self.qa_gt.snippets:
                if snippet.file_path == gt_snippet.file_path:
                    # Calculate the length of the overlapping segment
                    overlap_start = max(snippet.span[0], gt_snippet.span[0])
                    overlap_end = min(snippet.span[1], gt_snippet.span[1])
                    if overlap_end > overlap_start:
                        overlap_len += overlap_end - overlap_start
        return overlap_len

    @cached_property
    def _total_retrieved_length(self) -> int:
        """Calculates the total length of all retrieved snippets."""
        return sum(s.span[1] - s.span[0] for s in self.retrieved_snippets)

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

    @model_validator(mode="after")
    def validate_lengths(self) -> Self:
        if len(self.qa_result_list) != len(self.weights):
            raise ValueError("Length of qa_result_list and weights do not match!")
        return self


# --- Core Benchmark Execution Logic ---

async def run_strategy(
        qa_gt_list: list[QAGroundTruth],
        corpus: list[Document],
        retriever: RetrievalMethod,
        strat: Any,
        weights: list[float] | None = None,
) -> Dict[int, BenchmarkResult]:
    """Executes a benchmark run for a given retriever and test set for multiple top-k-values."""
    for document in tqdm(corpus, desc="Ingesting documents"):
        await retriever.ingest_document(document)
    await retriever.sync_all_documents()

    final_k_values = strat.rerank_top_k
    if not final_k_values:
        # Pydantic checks that rerank_top_k is a List[int] so this should not happen
        raise ValueError("No 'rerank_top_k' list found in the strategy config.")

    # This will store the full, un-truncated results for each query
    full_query_results: List[Tuple[QAGroundTruth, List[RetrievedSnippet]]] = []
    stats_tracker.start_timer('query_processing')

    query_semaphore = asyncio.Semaphore(70)

    async def run_query(qa_gt: QAGroundTruth) -> Tuple[QAGroundTruth, List[RetrievedSnippet]]:
        async with query_semaphore:
            try:
                query_response = await retriever.query(qa_gt.query)
                return qa_gt, query_response.retrieved_snippets
            except Exception as e:
                print(f"Error executing query '{qa_gt.query[:50]}...': {e}")
                return qa_gt, []

    tasks = [run_query(qa_gt) for qa_gt in qa_gt_list]
    for future in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Running queries"):
        result = await future
        full_query_results.append(result)

    await retriever.cleanup()

    stats_tracker.stop_timer('query_processing')

    # Post-process results for each top-k
    results_by_k: Dict[int, BenchmarkResult] = {}
    for k in final_k_values:
        qa_results_for_k: list[QAResult] = []
        for qa_gt, full_retrieved_snippets in full_query_results:
            # Slice the results for the current top-k
            sliced_snippets = full_retrieved_snippets[:k]
            qa_results_for_k.append(
                QAResult(qa_gt=qa_gt, retrieved_snippets=sliced_snippets)
            )

        results_by_k[k] = BenchmarkResult(
            qa_result_list=qa_results_for_k,
            weights=weights if weights is not None else [1.0] * len(qa_results_for_k),
        )

    return results_by_k


# --- Data Setup Logic ---

def setup_and_load_data(max_tests: int, sort_by_doc: bool, seed: int) -> Tuple[List[Document], List[QAGroundTruth], List[float]]:
    """Loads, samples, and prepares all data needed for the benchmark."""
    all_tests, weights, used_doc_paths = [], [], set()

    for dataset_name, weight in benchmark_name_to_weight.items():  # TODO: benchmark_name_to_weight
        benchmark_file = f"./legalbenchragmini/benchmark/{dataset_name}.json" if use_mini else f"./data/benchmarks/{dataset_name}.json"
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
        full_path = f"./legalbenchragmini/corpus/{doc_path}" if use_mini else f"./data/corpus/{doc_path}"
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


def create_summary_row(idx: int, config_path: str, strategy: Any, result: BenchmarkResult, top_k: int) -> Dict[str, Any]:
    """Creates a detailed dictionary row for the summary CSV."""

    # Start with basic info
    row = {
        "i": idx,
        "config_file": config_path,
        "recall": result.avg_recall,
        "precision": result.avg_precision,
        "f1_score": result.avg_f1_score,
        "chunk_strategy_name": strategy.chunking_strategy.strategy_name,
        "chunk_size": strategy.chunking_strategy.chunk_size,
        "embedding_model_company": strategy.embedding_model.company,
        "embedding_model_name": strategy.embedding_model.model,
        "embedding_top_k": strategy.embedding_top_k,
        "rerank_model_company": strategy.rerank_model.company if strategy.rerank_model else None,
        "rerank_model_name": strategy.rerank_model.model if strategy.rerank_model else None,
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
        row[f"{benchmark_name}|recall"] = avg_recall
        row[f"{benchmark_name}|precision"] = avg_precision

        f1 = float('nan')
        if not (math.isnan(avg_precision) or math.isnan(avg_recall)) and (avg_precision + avg_recall > 0):
            f1 = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
        row[f"{benchmark_name}|f1_score"] = f1

    return row


# --- Main Orchestrator ---


import numpy as np
import os
import asyncio
from typing import List
from tqdm import tqdm

from sac_rag.methods.baseline import BaselineRetrievalMethod, serialize_f32, EmbeddingInfo
from sac_rag.utils.chunking import get_chunks, Chunk
from sac_rag.utils.ai import ai_embedding, AIEmbeddingType, set_ai_cache_name
from sac_rag.data_models import QueryResponse

GLOBAL_RAW_EMBEDDINGS_CACHE = {}

class ClusteredCentroidBaselineRetrievalMethod(BaselineRetrievalMethod):
    def __init__(self, retrieval_strategy, cache_dir=None, alpha=1.0, db_name=None):
        super().__init__(retrieval_strategy, cache_dir, db_name=db_name)
        self.alpha = alpha

    async def sync_all_documents(self) -> None:
        stats_tracker.start_timer('chunking_and_summarization')
        print(f"ClusteredCentroidBaseline (alpha={self.alpha}): Calculating chunks using strategy '{self.retrieval_strategy.chunking_strategy.strategy_name}'...")

        chunking_params = {
            "strategy_name": "rcts", # FORCE standard chunking to remove SAC summaries completely
            "chunk_size": self.retrieval_strategy.chunking_strategy.chunk_size,
            "chunk_overlap_ratio": self.retrieval_strategy.chunking_strategy.chunk_overlap_ratio,
        }

        all_chunks_tasks = []
        for document in self.documents.values():
            task = asyncio.create_task(get_chunks(document=document, **chunking_params))
            all_chunks_tasks.append(task)

        results_of_chunking_tasks = await asyncio.gather(*all_chunks_tasks)

        all_chunks: List[Chunk] = []
        for chunk_list_for_doc in results_of_chunking_tasks:
            all_chunks.extend(chunk_list_for_doc)

        stats_tracker.set('chunks_created', len(all_chunks))
        stats_tracker.stop_timer('chunking_and_summarization')
        print(f"ClusteredCentroidBaseline: Created {len(all_chunks)} chunks.")

        if not all_chunks:
            self.embedding_infos = []
            return

        self.embedding_infos = []
        stats_tracker.start_timer('embedding_generation')
        progress_bar = tqdm(total=len(all_chunks), desc="ClusteredCentroidBaseline: Processing Embeddings", ncols=100)
        def progress_callback():
            if progress_bar:
                progress_bar.update(1)

        # GET RAW EMBEDDINGS (No prepend modifications)
        chunk_contents = [chunk.content for chunk in all_chunks]
        
        embeddings = []
        contents_to_embed = []
        indices_to_embed = []
        
        for i, content in enumerate(chunk_contents):
            if content in GLOBAL_RAW_EMBEDDINGS_CACHE:
                embeddings.append(GLOBAL_RAW_EMBEDDINGS_CACHE[content])
            else:
                embeddings.append(None)
                contents_to_embed.append(content)
                indices_to_embed.append(i)
                
        if contents_to_embed:
            new_embeddings = await ai_embedding(
                self.retrieval_strategy.embedding_model,
                contents_to_embed,
                AIEmbeddingType.DOCUMENT,
                callback=progress_callback,
            )
            for i, idx in enumerate(indices_to_embed):
                embeddings[idx] = new_embeddings[i]
                GLOBAL_RAW_EMBEDDINGS_CACHE[contents_to_embed[i]] = new_embeddings[i]

        if progress_bar:
            progress_bar.close()
        stats_tracker.stop_timer('embedding_generation')

        # === CENTROID ANCHORING LOGIC ===
        print(f"ClusteredCentroidBaseline: Performing centroid anchoring with alpha={self.alpha}...")
        
        emb_np = np.array(embeddings, dtype=np.float32)
        
        # 1. L2 Normalize chunk embeddings
        norms = np.linalg.norm(emb_np, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        emb_np = emb_np / norms

        from sklearn.cluster import KMeans
        import warnings
        os.environ["OMP_NUM_THREADS"] = "1"
        warnings.filterwarnings("ignore", category=UserWarning)

        # 2. Compute Clustered Centroids
        doc_indices = {}
        for i, chunk in enumerate(all_chunks):
            if chunk.file_path not in doc_indices:
                doc_indices[chunk.file_path] = []
            doc_indices[chunk.file_path].append(i)

        centroids = np.zeros_like(emb_np)
        for doc_id, indices in doc_indices.items():
            doc_embs = emb_np[indices]
            n_chunks = len(doc_embs)
            k = max(1, n_chunks // 5)  # 1 cluster per 5 chunks
            
            if k == 1 or n_chunks < 2:
                centroid = np.mean(doc_embs, axis=0)
                c_norm = np.linalg.norm(centroid)
                if c_norm > 0:
                    centroid = centroid / c_norm
                centroids[indices] = centroid
            else:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(doc_embs)
                cluster_centers = kmeans.cluster_centers_
                
                c_norms = np.linalg.norm(cluster_centers, axis=1, keepdims=True)
                c_norms[c_norms == 0] = 1e-10
                cluster_centers = cluster_centers / c_norms
                
                for local_idx, global_idx in enumerate(indices):
                    cluster_label = labels[local_idx]
                    centroids[global_idx] = cluster_centers[cluster_label]
            
        # 3. Blend vectors
        anchored_np = self.alpha * emb_np + (1.0 - self.alpha) * centroids
        
        # 4. Re-normalize anchored vectors
        a_norms = np.linalg.norm(anchored_np, axis=1, keepdims=True)
        a_norms[a_norms == 0] = 1e-10
        anchored_np = anchored_np / a_norms
        
        final_embeddings = anchored_np.tolist()
        # ================================

        print(f"ClusteredCentroidBaseline: Start indexing anchored embeddings into SQLite...")
        
        import sqlite3
        import sqlite_vec
        from sac_rag.methods.baseline import serialize_f32, EmbeddingInfo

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
            if final_embeddings:
                self.sqlite_db.execute(
                    f"CREATE VIRTUAL TABLE vec_items USING vec0(embedding float[{len(final_embeddings[0])}])"
                )

        if not final_embeddings:
            return

        with self.sqlite_db:
            for i, emb in enumerate(final_embeddings):
                self.sqlite_db.execute(
                    "INSERT INTO vec_items(rowid, embedding) VALUES (?, ?)",
                    (i + 1, serialize_f32(emb)),
                )
                chunk = all_chunks[i]
                self.embedding_infos.append(
                    EmbeddingInfo(
                        document_id=chunk.file_path,
                        span=chunk.span,
                        processed_content=chunk.content,
                    )
                )

        print(f"ClusteredCentroidBaseline: Finished indexing {len(self.embedding_infos)} embeddings.")

    async def query(self, query: str) -> QueryResponse:
        import logging
        from sac_rag.methods.baseline import serialize_f32
        logger = logging.getLogger(__name__)
        
        if self.sqlite_db is None or self.embedding_infos is None:
            logger.error("Baseline RetrievalMethod not properly synchronized.")
            raise ValueError("Sync documents before querying!")

        if not self.embedding_infos:
            return QueryResponse(retrieved_snippets=[])

        query_embedding_raw = (
            await ai_embedding(
                self.retrieval_strategy.embedding_model, [query], AIEmbeddingType.QUERY
            )
        )[0]
        
        # === QUERY NORMALIZATION ===
        q_np = np.array(query_embedding_raw, dtype=np.float32)
        q_norm = np.linalg.norm(q_np)
        if q_norm > 0:
            q_np = q_np / q_norm
        query_embedding = q_np.tolist()
        # ===========================

        rows = self.sqlite_db.execute(
            """
            SELECT
                rowid,
                distance
            FROM vec_items
            WHERE embedding MATCH ?
            ORDER BY distance ASC
            LIMIT ?
            """,
            [serialize_f32(query_embedding), self.retrieval_strategy.embedding_top_k],
        ).fetchall()

        retrieved_metadatas = []
        for row_id_sqlite, _ in rows:
            meta_index = int(row_id_sqlite) - 1
            if 0 <= meta_index < len(self.embedding_infos):
                retrieved_metadatas.append(self.embedding_infos[meta_index])
            else:
                logger.warning(
                    f"WARNING - Invalid rowid {row_id_sqlite} from SQLite query."
                )

        final_metadatas = retrieved_metadatas
        if self.retrieval_strategy.rerank_model is not None and retrieved_metadatas:
            from sac_rag.utils.ai import ai_rerank
            initial_texts_for_reranking = [meta.processed_content for meta in retrieved_metadatas]
            reranked_indices_map = await ai_rerank(
                self.retrieval_strategy.rerank_model,
                query,
                texts=initial_texts_for_reranking,
                top_k=None,
            )
            final_metadatas = [
                retrieved_metadatas[i] for i in reranked_indices_map
            ]

        remaining_tokens = self.retrieval_strategy.token_limit
        retrieved_snippets = []
        for i, metadata in enumerate(final_metadatas):
            if remaining_tokens is not None and remaining_tokens <= 0:
                break
            
            span = metadata.span
            text_content = metadata.processed_content
            current_len = len(text_content)
            current_full_chunk_text = metadata.processed_content

            final_span = span
            if remaining_tokens is not None:
                if current_len > remaining_tokens:
                    final_span = (span[0], span[0] + remaining_tokens)
                remaining_tokens -= current_len

            retrieved_snippets.append(
                RetrievedSnippet(
                    file_path=metadata.document_id,
                    span=final_span,
                    score=1.0 / (i + 1),
                    full_chunk_text=current_full_chunk_text
                )
            )

        return QueryResponse(retrieved_snippets=retrieved_snippets)
async def main(args):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logging.getLogger("bm25s").setLevel(logging.WARNING)
    
    if args.cache_name:
        set_ai_cache_name(args.cache_name)

    stats_tracker.start_timer('overall_run')
    start_time = datetime.now()
    print(f"Starting Legalbench-RAG Clustered Centroid benchmark run at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    os.environ["OPENAI_API_KEY"] = credentials.ai.openai_api_key.get_secret_value()
    os.environ["COHERE_API_KEY"] = credentials.ai.cohere_api_key.get_secret_value()
    os.environ["VOYAGEAI_API_KEY"] = credentials.ai.voyageai_api_key.get_secret_value()

    # 1. Setup and load all data once
    stats_tracker.start_timer('data_setup')
    corpus, tests, weights = setup_and_load_data(args.max_tests_per_benchmark, args.sort_by_document, args.seed)
    stats_tracker.stop_timer('data_setup')
    stats_tracker.set('documents_processed', len(corpus))
    stats_tracker.set('queries_processed', len(tests))

    run_name = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    results_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(results_dir, exist_ok=True)
    print(f"Benchmark results will be saved to: {results_dir}")

    # Sweep alpha values
    alpha_values = [0.25, 0.75]

    for alpha in alpha_values:
        alpha_results_dir = os.path.join(results_dir, f"alpha_{alpha}")
        os.makedirs(alpha_results_dir, exist_ok=True)
        print(f"\n=======================================================")
        print(f"Starting Sweep for Alpha = {alpha}")
        print(f"=======================================================")

        summary_rows = []

        for i, config_path in enumerate(args.retrieval_configs):
            print(f"\n--- Running Config {i + 1}/{len(args.retrieval_configs)}: {config_path} ---")

            try:
                strategy = load_strategy_from_file(config_path)

                # Monkey-patch the retriever factory to use our custom class with the current alpha
                class CurrentCentroidMethod(ClusteredCentroidBaselineRetrievalMethod):
                    def __init__(self, retrieval_strategy, cache_dir=None, db_name=None):
                        super().__init__(retrieval_strategy, cache_dir, alpha=alpha, db_name=db_name or args.cache_name)
                
                import sac_rag.utils.retriever_factory
                sac_rag.utils.retriever_factory.BaselineRetrievalMethod = CurrentCentroidMethod

                retriever = create_retriever(strategy)

                # Execute the benchmark
                results_by_k = await run_strategy(tests, corpus, retriever, strat=strategy, weights=weights)

                # Loop through the results for each k and save/summarize
                for k, result in results_by_k.items():
                    print(f"--- Post-Processing results for k={k} ---")

                    # Save detailed JSON result for this run and top-k
                    config_basename, _ = os.path.splitext(os.path.basename(config_path))
                    result_filename = os.path.join(alpha_results_dir, f"{i}_{config_basename}_k{k}.json")
                    with open(result_filename, "w", encoding='utf-8') as f:
                        f.write(result.model_dump_json(indent=2))

                    # Prepare the DETAILED summary row
                    row = create_summary_row(i, config_path, strategy, result, k)
                    summary_rows.append(row)

                    print(f"  Overall Avg Recall:    {100 * result.avg_recall: .2f}%")
                    print(f"  Overall Avg Precision: {100 * result.avg_precision: .2f}%")
                    print(f"  Overall Avg F1-Score:  {100 * result.avg_f1_score: .2f}%")

            except Exception as e:
                import traceback
                print(f"!!!!!!!!!!!! ERROR running benchmark for config {config_path} !!!!!!!!!!!!")
                print(f"Error: {e}")
                traceback.print_exc()
                summary_rows.append(
                    {"config_file": config_path, "recall": "ERROR", "precision": "ERROR", "f1_score": "ERROR"})

        # Save final summary CSV and STATS for this alpha
        if summary_rows:
            df = pd.DataFrame(summary_rows)
            summary_path = os.path.join(alpha_results_dir, "results_summary.csv")
            df.to_csv(summary_path, index=False)
            print(f'\nAlpha {alpha} summary saved to: "{summary_path}"')

    stats_tracker.stop_timer('overall_run')
    stats_report_content = stats_tracker.report()
    stats_path = os.path.join(results_dir, "stats.txt")
    try:
        with open(stats_path, "w", encoding='utf-8') as f:
            f.write(stats_report_content)
    except Exception as e:
        print(f"Error saving stats report: {e}. Skipping...")

    print(f"\nBenchmark run '{run_name}' finished.")

    end_time = datetime.now()
    print(f"Run finished at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {end_time - start_time}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LegalBench-RAG-mini Centroid Evaluation")
    parser.add_argument(
        "--retrieval-configs", "-rc",
        nargs='+', required=True,
        help="One or more paths to retrieval strategy JSON config files."
    )
    parser.add_argument(
        "--max-tests-per-benchmark", "-m", type=int, default=-1,
        help="Maximum number of tests to sample from each sub-benchmark (e.g., cuad, maud)."
    )
    parser.add_argument(
        "--sort-by-document", action="store_true",
        help="Enable sorting by document to potentially speed up ingestion during testing."
    )
    parser.add_argument(
        "--seed", type=int, default=None
    )
    parser.add_argument(
        "--results-dir", type=str, default="./results/legalbenchrag_clustered_centroid_pure",
        help="Base directory to save the output run folder."
    )
    parser.add_argument(
        "--cache-name", type=str, default="ai_cache_clustered_centroid_pure",
        help="Custom name for the AI embedding cache and SQLite database to prevent overwriting between methods."
    )
    parser.add_argument(
        "--use-mini-dataset", action="store_true",
        help="Use the mini dataset instead of the full corpus."
    )

    args = parser.parse_args()
    asyncio.run(main(args))
