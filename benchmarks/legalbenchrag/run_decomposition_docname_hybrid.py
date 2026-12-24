import argparse
import asyncio
import logging
import math
import os
import random
import json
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
else:
    os.environ["SAC_CACHE_DIR"] = str(pathlib.Path.cwd() / "data" / "cache")
    os.environ["SAC_SUMMARIES_DIR"] = str(pathlib.Path.cwd() / "data" / "summaries")

from sac_rag.data_models import Benchmark, Document, QAGroundTruth, RetrievalMethod, RetrievedSnippet
from sac_rag.utils.credentials import credentials
from sac_rag.utils.config_loader import load_strategy_from_file
from sac_rag.utils.retriever_factory import create_retriever
from sac_rag.methods.baseline import BaselineRetrievalStrategy
from sac_rag.methods.hybrid import HybridStrategy, HybridRetrievalMethod
from sac_rag.utils.utils import sanitize_filename
from sac_rag.utils.stats_tracker import stats_tracker
from sac_rag.utils.chunking import Chunk, get_chunks
from sac_rag.utils.ai import ai_embedding, AIEmbeddingType, set_ai_cache_name
import sac_rag.utils.retriever_factory

from llama_index.core.schema import TextNode
from llama_index.core import VectorStoreIndex, Settings
from llama_index.retrievers.bm25 import BM25Retriever

logger = logging.getLogger(__name__)


# --- DocName Hybrid Retrieval Method (Blends Dense + Sparse with DocName Injection) ---
class DocNameHybridRetrievalMethod(HybridRetrievalMethod):
    async def sync_all_documents(self) -> None:
        """Process documents, inject Document Name into chunk texts, create cached embeddings, build Chroma and BM25 indices."""

        stats_tracker.start_timer('chunking_and_summarization')
        print(f"DocNameHybrid: Calculating chunks using strategy '{self.retrieval_strategy.chunking_strategy.strategy_name}'...")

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

        all_chunks_tasks: List[asyncio.Task[List[Chunk]]] = []
        for document in self.documents.values():
            task = asyncio.create_task(get_chunks(document=document, **chunking_params))
            all_chunks_tasks.append(task)

        results_of_chunking_tasks = await asyncio.gather(*all_chunks_tasks)
        all_chunks: List[Chunk] = []
        for chunk_list_for_doc in results_of_chunking_tasks:
            all_chunks.extend(chunk_list_for_doc)

        stats_tracker.set('chunks_created', len(all_chunks))
        stats_tracker.stop_timer('chunking_and_summarization')
        print(f"DocNameHybrid: Created {len(all_chunks)} chunks.")

        if not all_chunks:
            print("DocNameHybrid: No chunks created, skipping index creation.")
            return

        # 1. Fetch embeddings using ai_embedding (utilizes cache) only if we need them
        use_vector = self.retrieval_strategy.fusion_weight > 0.0
        embeddings = []
        
        # ====== THE DOCNAME INJECTION ======
        chunk_contents = [
            f"Document Name: {os.path.basename(chunk.file_path)}\n\n{chunk.content}" 
            for chunk in all_chunks
        ]
        # ===================================
        
        if use_vector:
            stats_tracker.start_timer('embedding_generation')
            model_config = self.retrieval_strategy.embedding_model

            pbar = tqdm(total=len(chunk_contents), desc="DocNameHybrid Embeddings", ncols=100)

            def progress_callback():
                pbar.update(1)

            embeddings = await ai_embedding(
                model=model_config,
                texts=chunk_contents,
                embedding_type=AIEmbeddingType.DOCUMENT,
                callback=progress_callback,
            )
            pbar.close()
            stats_tracker.stop_timer('embedding_generation')

            if len(embeddings) != len(all_chunks):
                logger.error(
                    f"Hybrid Critical Error: Mismatch between chunks ({len(all_chunks)}) and embeddings ({len(embeddings)}) count.")
                raise ValueError(f"Hybrid Error: Mismatch between number of chunks and obtained embeddings.")

        # 2. Create LlamaIndex TextNodes and INGEST IN BATCHES
        print("DocNameHybrid: Creating nodes with DocName injection...")
        if use_vector:
            print("DocNameHybrid: Ingesting nodes into ChromaDB in batches...")

        batch_size = 512
        for i in tqdm(range(0, len(all_chunks), batch_size), desc="Building nodes"):
            batch_chunks = all_chunks[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size] if use_vector else [None] * len(batch_chunks)
            batch_injected_contents = chunk_contents[i:i + batch_size]
            batch_nodes = []

            for chunk, embedding, injected_content in zip(batch_chunks, batch_embeddings, batch_injected_contents):
                node_id = f"{chunk.file_path}_{chunk.span[0]}_{chunk.span[1]}"
                node = TextNode(
                    id_=node_id,
                    text=injected_content,
                    metadata={
                        "file_path": chunk.file_path,
                        "original_span_start": chunk.span[0],
                        "original_span_end": chunk.span[1],
                    },
                )
                if use_vector and embedding is not None:
                    node.embedding = embedding
                batch_nodes.append(node)

            # Add the batch of nodes to the persistent vector store
            if use_vector:
                await self.vector_store.async_add(batch_nodes)

            # Also keep them for BM25 (in-memory)
            self._bm25_nodes.extend(batch_nodes)

        if use_vector:
            print(f"DocNameHybrid: Finished ingesting {len(all_chunks)} nodes into ChromaDB.")

        # 3. Set the global LlamaIndex embedding model (needed for query time)
        embed_model = None
        if use_vector:
            print("DocNameHybrid: Getting LlamaIndex embedding model instance...")
            embed_model = self._get_llama_embed_model()
            Settings.embed_model = embed_model
            print("Query Embed Model:", str(embed_model))

        # 4. Build Vector Index from the persistent store
        if use_vector:
            print("DocNameHybrid: Building vector index from persistent ChromaDB store...")
            self.vector_index = VectorStoreIndex.from_vector_store(
                vector_store=self.vector_store,
                embed_model=embed_model
            )
            print("DocNameHybrid: Vector index built.")
        else:
            self.vector_index = None

        # 5. Build BM25 Retriever
        print("DocNameHybrid: Building BM25 retriever...")
        if not self._bm25_nodes:
            print("DocNameHybrid: WARNING: No nodes for BM25.")
            self.bm25_retriever = None
        else:
            self.bm25_retriever = BM25Retriever.from_defaults(
                nodes=self._bm25_nodes,
                similarity_top_k=self.retrieval_strategy.bm25_top_k
            )
        print("DocNameHybrid: BM25 retriever built.")


sac_rag.utils.retriever_factory.HybridRetrievalMethod = DocNameHybridRetrievalMethod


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


# --- Core Run Logic (DocName + Hybrid Retrieval) ---
async def run_strategy(qa_gt_list, corpus, retriever, strat, weights=None, concurrency=70):
    print(f"Ingesting {len(corpus)} documents with DocName Hybrid pipeline...")
    for document in tqdm(corpus, desc="Ingesting documents"):
        await retriever.ingest_document(document)
    await retriever.sync_all_documents()

    final_k_values = strat.rerank_top_k
    if not final_k_values:
        raise ValueError("No 'rerank_top_k' list found in the strategy config.")

    print(f"Executing {len(qa_gt_list)} queries for DocName Hybrid decomposition...")
    stats_tracker.start_timer('query_processing')

    query_semaphore = asyncio.Semaphore(concurrency)
    full_query_results: List[Tuple[int, QAGroundTruth, str, List[RetrievedSnippet], Dict[int, Dict[str, float]]]] = []

    async def run_query(idx, qa_gt):
        async with query_semaphore:
            dataset_name = "privacy_qa"
            valid_datasets = ["privacy_qa", "maud", "cuad", "contractnli"]
            for tag in qa_gt.tags:
                if tag in valid_datasets:
                    dataset_name = tag
                    break
                    
            try:
                # 1. RETRIEVE TOP 256 (Dense + Sparse Hybrid with DocName)
                query_response = await retriever.query(qa_gt.query)
                retrieved_snippets = query_response.retrieved_snippets
            except Exception as e:
                print(f"Error executing query '{qa_gt.query[:50]}...': {e}")
                retrieved_snippets = []
                
        # 2. CALCULATE CRUX
        try:
            crux_metrics = evaluate_crux_deterministic(qa_gt, retrieved_snippets, final_k_values)
        except Exception as e:
            print(f"Error evaluating CRUX for query: {e}")
            crux_metrics = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}
            
        return idx, qa_gt, dataset_name, retrieved_snippets, crux_metrics

    tasks = [run_query(idx, qa_gt) for idx, qa_gt in enumerate(qa_gt_list)]
    for future in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Running DocName Hybrid queries"):
        full_query_results.append(await future)
        
    # Sort results by original index to ensure weights align correctly
    full_query_results.sort(key=lambda x: x[0])

    await retriever.cleanup()
    stats_tracker.stop_timer('query_processing')

    # --- 3. Process Decomposition Results (on full 256) ---
    dataset_results = {name: DecompositionResult(name) for name in ["contractnli", "maud", "cuad", "privacy_qa"]}
    overall_result = DecompositionResult("Overall")
    
    for _, qa_gt, dataset_name, retrieved_snippets, _ in full_query_results:
        top_256 = retrieved_snippets[:256]
        for gt in qa_gt.snippets:
            found_rank = -1
            for rank_idx, chunk in enumerate(top_256):
                if chunk.file_path == gt.file_path:
                    if check_overlap(chunk.span, gt.span):
                        found_rank = rank_idx + 1 # 1-indexed
                        break
            
            if dataset_name in dataset_results:
                dataset_results[dataset_name].add_snippet_result(found_rank)
            overall_result.add_snippet_result(found_rank)

    # --- 4. Process Standard Benchmark Results (per K cutoff) ---
    results_by_k: Dict[int, BenchmarkResult] = {}
    for k in final_k_values:
        qa_results_for_k: list[QAResult] = []
        for _, qa_gt, _, full_retrieved_snippets, crux_metrics in full_query_results:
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

    return dataset_results, overall_result, results_by_k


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


def create_summary_row(idx: int, config_path: str, strategy: Any, result: BenchmarkResult, top_k: int) -> Dict[str, Any]:
    row = {
        "i": idx, "config_file": config_path,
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
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("bm25s").setLevel(logging.WARNING)

    # Set AI cache name if provided
    if getattr(args, 'cache_name', None):
        set_ai_cache_name(args.cache_name)
        print(f"AI Cache initialized to: {args.cache_name}")

    start_time = datetime.now()
    results_dir = args.results_dir if args.results_dir else f"./results/decomposition_docname_hybrid/{start_time.strftime('%Y-%m-%d_%H-%M-%S')}"
    os.makedirs(results_dir, exist_ok=True)
    
    sys.stdout = OutputLogger(os.path.join(results_dir, "docname_hybrid_report.txt"))

    print("Loading benchmark data and corpus...")
    max_tests = args.max_tests if args.max_tests > 0 else 0
    corpus, tests, weights = setup_and_load_data(max_tests, args.sort_by_doc, args.seed, args.use_mini_dataset)
    print(f"Loaded {len(corpus)} documents and {len(tests)} test queries.")

    all_csv_rows = []
    summary_rows = []

    for i, config_path in enumerate(args.configs):
        print(f"\n==============================================")
        print(f"--- Running Config {i + 1}/{len(args.configs)}: {config_path} ---")
            
        strategy = load_strategy_from_file(config_path)

        # Ensure Hybrid strategy model is used:
        # If given a BaselineRetrievalStrategy, automatically wrap it into HybridStrategy
        if isinstance(strategy, BaselineRetrievalStrategy):
            fusion_weight = args.fusion_weight if args.fusion_weight is not None else 0.5
            print(f"Converting BaselineRetrievalStrategy to HybridStrategy with fusion_weight={fusion_weight}...")
            strategy = HybridStrategy(
                chunking_strategy=strategy.chunking_strategy,
                embedding_model=strategy.embedding_model,
                embedding_top_k=256,
                bm25_top_k=256,
                fusion_top_k=256,
                fusion_weight=fusion_weight,
                rerank_model=strategy.rerank_model,
                rerank_top_k=strategy.rerank_top_k if strategy.rerank_top_k else [1, 2, 4, 8, 16, 32, 64],
                token_limit=strategy.token_limit
            )
        elif isinstance(strategy, HybridStrategy):
            if args.fusion_weight is not None:
                strategy.fusion_weight = args.fusion_weight
                print(f"Overridden fusion_weight: {strategy.fusion_weight}")
        
        # Override factory to strictly use DocNameHybridRetrievalMethod
        print("Applying DocName Hybrid augmentation override...")
        sac_rag.utils.retriever_factory.HybridRetrievalMethod = DocNameHybridRetrievalMethod
        
        # FORCE RETRIEVAL TO 256 for decomposition benchmark
        print("Forcing retrieval to fetch K=256 candidates...")
        strategy.embedding_top_k = 256
        strategy.bm25_top_k = 256
        strategy.fusion_top_k = 256
            
        retriever = create_retriever(strategy, db_name=getattr(args, 'cache_name', None))

        dataset_results, overall_result, results_by_k = await run_strategy(tests, corpus, retriever, strat=strategy, weights=weights)
        
        # 1. Summarize Decomposition Table
        print(f"\n--- Candidate Generation vs Ranking Decomposition for {os.path.basename(config_path)} ---")
        print(f"{'Dataset':<15} | {'Gold spans':<10} | {'Gold in top-256':<15} | {'Gold absent':<12} | {'Below top-4':<12} | {'Below top-16':<12}")
        print("-" * 85)
        
        for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
            r = overall_result if name == "Overall" else dataset_results.get(name)
            if not r or r.total_gold_spans == 0: continue
            
            print(f"{name:<15} | {r.total_gold_spans:<10} | {r.gold_in_top_256:<15} | {r.gold_absent:<12} | {r.gold_buried_below[4]:<12} | {r.gold_buried_below[16]:<12}")
            
            row = {
                "config": os.path.basename(config_path),
                "dataset": name,
                "total_gold_spans": r.total_gold_spans,
                "gold_in_top_256": r.gold_in_top_256,
                "candidate_recall_256": round(r.gold_in_top_256 / r.total_gold_spans, 4) if r.total_gold_spans > 0 else 0,
                "gold_absent (Generation Failure)": r.gold_absent,
            }
            for k in [1, 2, 4, 8, 16, 32, 64, 128]:
                row[f"gold_buried_below_{k}"] = r.gold_buried_below.get(k, 0)
            all_csv_rows.append(row)

        # Save gold ranks for CDF
        config_basename = os.path.basename(config_path)
        ranks_file = os.path.join(results_dir, f"gold_ranks_{config_basename}.json")
        all_ranks = {}
        for ds_name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
            r_ranks = overall_result if ds_name == "Overall" else dataset_results.get(ds_name)
            if r_ranks:
                all_ranks[ds_name] = r_ranks.gold_ranks
        with open(ranks_file, "w") as f:
            json.dump(all_ranks, f)

        # 2. Summarize Standard Results across cutoffs K
        for k, result in results_by_k.items():
            print(f"--- Post-Processing results for k={k} ---")
            print(f"  Overall Avg Recall:     {100 * result.avg_recall:.2f}%")
            print(f"  Overall Avg Precision:  {100 * result.avg_precision:.2f}%")
            print(f"  Overall Avg F1-Score:   {100 * result.avg_f1_score:.2f}%")
            print(f"  Overall CRUX Coverage:  {result.avg_crux_coverage:.4f}")
            print(f"  Overall CRUX a-nDCG:    {result.avg_crux_alpha_ndcg:.4f}")
            print(f"  Overall CRUX Density:   {result.avg_crux_density:.4f}")
            
            # Save detailed JSON result for this run and top-k
            config_basename_no_ext, _ = os.path.splitext(os.path.basename(config_path))
            result_filename = os.path.join(results_dir, f"{i}_{config_basename_no_ext}_k{k}.json")
            with open(result_filename, "w", encoding='utf-8') as f:
                f.write(result.model_dump_json(indent=2))
                
            summary_rows.append(create_summary_row(i, config_path, strategy, result, k))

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
        df.to_csv(os.path.join(results_dir, "summary.csv"), index=False)

    print(f"\nAll experiments finished. Results saved in: {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DocName Hybrid Decomposition Benchmark (Dense + Sparse Fusion).")
    parser.add_argument("--configs", "--retrieval-configs", "-rc", dest="configs", nargs='+', required=True, help="Path to config files.")
    parser.add_argument("--results-dir", dest="results_dir", default=None, help="Directory to save benchmark results.")
    parser.add_argument("--max-tests", "--max-tests-per-benchmark", "-m", dest="max_tests", type=int, default=0, help="Max queries to run per dataset (0 or -1 runs all).")
    parser.add_argument("--sort-by-doc", "--sort-by-document", dest="sort_by_doc", action="store_true", default=False, help="Sort queries by document.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--use-mini-dataset", action="store_true", help="Use mini dataset.")
    parser.add_argument("--cache-name", "--cache_name", dest="cache_name", type=str, default=None, help="Name for the AI embedding cache database.")
    parser.add_argument("--fusion-weight", "--fusion_weight", dest="fusion_weight", type=float, default=None, help="Override fusion weight: 0.0=pure BM25, 0.5=Hybrid, 1.0=pure dense.")
    
    os.environ["OPENAI_API_KEY"] = credentials.ai.openai_api_key.get_secret_value()
    os.environ["COHERE_API_KEY"] = credentials.ai.cohere_api_key.get_secret_value()
    
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"NOTE: Ignored unknown arguments: {unknown}")

    asyncio.run(main(args))
