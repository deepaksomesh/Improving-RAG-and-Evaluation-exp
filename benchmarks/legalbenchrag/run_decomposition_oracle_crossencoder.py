import argparse
import asyncio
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
import pathlib
import sys
import contextlib
import io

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

# CrossEncoder wrapper
cross_encoder_model = None
cross_encoder_lock = asyncio.Lock()

class HFCrossEncoder:
    """Wrapper to load and run standard Huggingface CrossEncoder models using sentence-transformers."""
    def __init__(self, model_name: str, max_length: int = 512):
        import logging
        logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
        from sentence_transformers import CrossEncoder
        print(f"Loading HuggingFace CrossEncoder model {model_name}...")
        self.model = CrossEncoder(model_name, max_length=max_length, trust_remote_code=True)
        
    def predict(self, pairs: list[list[str]]) -> list[float]:
        return self.model.predict(pairs, show_progress_bar=False).tolist()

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

    def print_summary(self):
        print(f"\n=======================================================")
        print(f" DECOMPOSITION ANALYSIS: {self.dataset_name.upper()}")
        print(f"=======================================================")
        print(f"Total Gold Ground Truth Spans: {self.total_gold_spans}")
        if self.total_gold_spans == 0:
            print("No spans evaluated.")
            return

        gen_fail_rate = (self.gold_absent / self.total_gold_spans) * 100
        print(f"\n1. GENERATION FAILURE (Chunk Indexing/Filtering Bottleneck):")
        print(f"   - Spans ABSENT from Top-256 : {self.gold_absent} ({gen_fail_rate:.2f}%)")
        print(f"   - Spans PRESENT in Top-256  : {self.gold_in_top_256} ({(100 - gen_fail_rate):.2f}%)")

        print(f"\n2. RANKING FAILURE (Present in Top-256 but ranked lower than K):")
        for k in sorted(self.gold_buried_below.keys()):
            rank_fail_count = self.gold_buried_below[k]
            rank_fail_rate = (rank_fail_count / self.total_gold_spans) * 100
            total_fail = ((self.gold_absent + rank_fail_count) / self.total_gold_spans) * 100
            hit_rate = 100.0 - total_fail
            print(f"   - @ K={k:<3} | Rank Fail: {rank_fail_count:>4} ({rank_fail_rate:>5.2f}%) | Hit Rate: {hit_rate:>5.2f}%")
        print(f"=======================================================\n")


def check_overlap(chunk_span, gt_span):
    overlap_start = max(chunk_span[0], gt_span[0])
    overlap_end = min(chunk_span[1], gt_span[1])
    return overlap_end > overlap_start


# --- Core Benchmark Execution Logic (Oracle + CrossEncoder) ---
async def run_strategy(
        qa_gt_list: list[QAGroundTruth],
        corpus: list[Document],
        strat: Any,
        weights: list[float] | None = None,
        results_dir: str = "",
        config_basename: str = "",
        run_index: int = 0
) -> Tuple[Dict[str, DecompositionResult], DecompositionResult, Dict[int, BenchmarkResult]]:
    
    final_k_values = strat.rerank_top_k
    if not final_k_values:
        raise ValueError("No 'rerank_top_k' list found in the strategy config.")

    full_query_results = []
    corpus_dict = {doc.file_path: doc for doc in corpus}
    
    # In decomposition benchmark, candidate pool size is top-256
    target_candidate_k = 256
    if hasattr(strat, "bm25_top_k") and strat.bm25_top_k is not None:
        target_candidate_k = max(256, strat.bm25_top_k)

    print(f"Executing {len(qa_gt_list)} queries sequentially (Oracle + Cross-Encoder Mode)...")
    stats_tracker.start_timer("query_processing")

    dataset_results = {name: DecompositionResult(name) for name in ["contractnli", "maud", "cuad", "privacy_qa"]}
    overall_result = DecompositionResult("Overall")

    current_oracle_doc_key = None
    current_retriever = None

    for idx, qa_gt in enumerate(tqdm(qa_gt_list, desc="Running Oracle queries")):
        dataset_name = "privacy_qa"
        valid_datasets = ["privacy_qa", "maud", "cuad", "contractnli"]
        for tag in qa_gt.tags:
            if tag in valid_datasets:
                dataset_name = tag
                break

        # 1. Oracle Document Filtering (Isolate single target document containing answer)
        gold_paths = sorted(list(set(s.file_path for s in qa_gt.snippets)))
        oracle_corpus = [corpus_dict[p] for p in gold_paths if p in corpus_dict]
        
        if not oracle_corpus:
            print(f"WARNING: No oracle corpus found for query '{qa_gt.query[:50]}...'. Skipping.")
            full_query_results.append((qa_gt, dataset_name, [], {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}))
            continue
            
        # 2. Check if we can reuse retriever for consecutive queries on the same document
        oracle_doc_key = tuple(gold_paths)
        if oracle_doc_key == current_oracle_doc_key and current_retriever is not None:
            retriever = current_retriever
        else:
            if current_retriever is not None:
                with contextlib.redirect_stdout(io.StringIO()):
                    await current_retriever.cleanup()
            
            with contextlib.redirect_stdout(io.StringIO()):
                retriever = create_retriever(strat)
                for document in oracle_corpus:
                    await retriever.ingest_document(document)
                await retriever.sync_all_documents()
            
            current_oracle_doc_key = oracle_doc_key
            current_retriever = retriever

        # 3. Dynamic similarity_top_k clamping to avoid bm25s crash when num_chunks < k
        num_chunks = len(getattr(retriever, "_bm25_nodes", []))
        if num_chunks == 0:
            snippets = []
        else:
            safe_k = min(target_candidate_k, num_chunks)
            if retriever.bm25_retriever is not None:
                retriever.bm25_retriever.similarity_top_k = safe_k
            if hasattr(retriever, "retrieval_strategy"):
                retriever.retrieval_strategy.bm25_top_k = safe_k
                retriever.retrieval_strategy.fusion_top_k = safe_k
                if hasattr(retriever.retrieval_strategy, "embedding_top_k"):
                    retriever.retrieval_strategy.embedding_top_k = safe_k

            try:
                query_response = await retriever.query(qa_gt.query)
                snippets = query_response.retrieved_snippets
            except Exception as e:
                print(f"Error executing query '{qa_gt.query[:50]}...': {e}")
                snippets = []

        # 4. Second-Stage Cross-Encoder Reranking (lxyuan/LegalBenchRAG-Ettin-150M-Reranker)
        if snippets and cross_encoder_model is not None:
            pairs = []
            for chunk in snippets:
                # Provide clean chunk text as expected by the cross-encoder
                pure_text = chunk.full_chunk_text.split("\n\n", 1)[-1] if "Document Name:" in chunk.full_chunk_text else chunk.full_chunk_text
                pairs.append([qa_gt.query, pure_text])
            
            async with cross_encoder_lock:
                scores = await asyncio.to_thread(cross_encoder_model.predict, pairs)
            
            scored_snippets = list(zip(scores, snippets))
            scored_snippets.sort(key=lambda x: x[0], reverse=True)
            snippets = [item[1] for item in scored_snippets]

        # 5. CRUX Metrics
        try:
            crux_metrics = evaluate_crux_deterministic(qa_gt, snippets, final_k_values)
        except Exception as e:
            crux_metrics = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}
            
        full_query_results.append((qa_gt, dataset_name, snippets, crux_metrics))
        
        # 6. Decomposition tracking (Top 256)
        top_256 = snippets[:256]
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

    if current_retriever is not None:
        with contextlib.redirect_stdout(io.StringIO()):
            await current_retriever.cleanup()

    stats_tracker.stop_timer("query_processing")

    # --- Process Standard Benchmark Results per K cutoff ---
    results_by_k: Dict[int, BenchmarkResult] = {}
    for k in final_k_values:
        qa_results_for_k = []
        for qa_gt, _, full_retrieved_snippets, crux_metrics in full_query_results:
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
    # Set AI cache name if provided
    if getattr(args, 'cache_name', None):
        set_ai_cache_name(args.cache_name)
        print(f"AI Cache initialized to: {args.cache_name}")

    # Load Cross-Encoder model once
    global cross_encoder_model
    if args.cross_encoder_model:
        cross_encoder_model = HFCrossEncoder(args.cross_encoder_model)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = args.results_dir if args.results_dir else f"./results/oracle_crossencoder_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)

    # Attach OutputLogger to tee logs to report file
    report_file_path = os.path.join(results_dir, "oracle_crossencoder_report.txt")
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

        dataset_results, overall_result, results_by_k = await run_strategy(
            tests, corpus, strategy, weights, results_dir, os.path.basename(config_path), idx
        )

        # Print Table matching standard decomposition format
        print(f"\n--- Candidate Generation vs Ranking Decomposition for {os.path.basename(config_path)} ---")
        print(f"{'Dataset':<15} | {'Gold spans':<10} | {'Gold in top-256':<15} | {'Gold absent':<12} | {'Below top-4':<12} | {'Below top-16':<12}")
        print("-" * 85)

        for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
            r = overall_result if name == "Overall" else dataset_results.get(name)
            if not r or r.total_gold_spans == 0: continue

            print(f"{name:<15} | {r.total_gold_spans:<10} | {r.gold_in_top_256:<15} | {r.gold_absent:<12} | {r.gold_buried_below[4]:<12} | {r.gold_buried_below[16]:<12}")

            # Save to CSV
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

        for k, result in results_by_k.items():
            print(f"--- Post-Processing results for k={k} ---")
            print(f"  Overall Avg Recall:     {100 * result.avg_recall:.2f}%")
            print(f"  Overall Avg Precision:  {100 * result.avg_precision:.2f}%")
            print(f"  Overall Avg F1-Score:   {100 * result.avg_f1_score:.2f}%")
            print(f"  Overall CRUX Coverage:  {result.avg_crux_coverage:.4f}")
            print(f"  Overall CRUX a-nDCG:    {result.avg_crux_alpha_ndcg:.4f}")
            print(f"  Overall CRUX Density:   {result.avg_crux_density:.4f}")

            summary_row = create_summary_row(idx, config_path, strategy, result, k)
            summary_rows.append(summary_row)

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

    parser = argparse.ArgumentParser(description="Run Oracle BM25/Hybrid with Ettin Cross-Encoder Reranker.")
    parser.add_argument("--configs", "--retrieval-configs", "-rc", dest="configs", nargs="+", required=True, help="Path to config files.")
    parser.add_argument("--max-tests", "--max-tests-per-benchmark", "-m", dest="max_tests", type=int, default=0, help="Max queries to run per dataset (0 or -1 runs all).")
    parser.add_argument("--sort-by-doc", "--sort-by-document", dest="sort_by_doc", action="store_true", default=True, help="Sort queries by document.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--use-mini-dataset", action="store_true", help="Use mini dataset.")
    parser.add_argument("--cross-encoder-model", "--cross_encoder_model", dest="cross_encoder_model", type=str, default="lxyuan/LegalBenchRAG-Ettin-150M-Reranker", help="CrossEncoder HuggingFace model.")
    parser.add_argument("--fusion-weight", "--fusion_weight", dest="fusion_weight", type=float, default=None, help="Override fusion weight: 0.0=pure BM25, 0.5=Hybrid, 1.0=pure dense.")
    parser.add_argument("--cache-name", "--cache_name", dest="cache_name", type=str, default=None, help="Name for the AI embedding cache database.")
    parser.add_argument("--results-dir", "--results_dir", dest="results_dir", type=str, default=None, help="Directory to save benchmark results.")

    # parse_known_args ensures extra or unexpected cluster flags never crash execution:
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"NOTE: Ignored unknown arguments: {unknown}")

    asyncio.run(main(args))

