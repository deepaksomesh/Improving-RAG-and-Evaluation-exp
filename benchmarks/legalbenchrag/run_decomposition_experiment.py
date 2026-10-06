import argparse
import asyncio
import logging
import math
import os
import random
from typing import List, Tuple, Dict, Any
import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm
from datetime import datetime
import pathlib
import sys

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

# For DocName/HyDE if needed
from sac_rag.utils.chunking import get_chunks
from sac_rag.utils.ai import ai_embedding, AIEmbeddingType, set_ai_cache_name
from sac_rag.utils.hyde import generate_legal_hypothesis
import sqlite3
import sqlite_vec
import sac_rag.utils.retriever_factory
from sac_rag.methods.baseline import BaselineRetrievalMethod, serialize_f32, EmbeddingInfo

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
            if progress_bar: progress_bar.update(1)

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

        if progress_bar: progress_bar.close()

        if self.sqlite_db is None:
            if os.path.exists(self.sqlite_db_file_path): os.remove(self.sqlite_db_file_path)
            self.sqlite_db = sqlite3.connect(self.sqlite_db_file_path, check_same_thread=False)
            self.sqlite_db.enable_load_extension(True)
            sqlite_vec.load(self.sqlite_db)
            self.sqlite_db.enable_load_extension(False)
            self.sqlite_db.execute(f"PRAGMA mmap_size = {3 * 1024 * 1024 * 1024}")
            if embeddings:
                self.sqlite_db.execute(f"CREATE VIRTUAL TABLE vec_items USING vec0(embedding float[{len(embeddings[0])}])")

        if not embeddings: return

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
        self.gold_in_top_128 = 0
        self.gold_absent = 0
        self.gold_buried_below = {k: 0 for k in [1, 2, 4, 8, 16, 32, 64]}

    def add_snippet_result(self, rank: int):
        self.total_gold_spans += 1
        if rank == -1:
            self.gold_absent += 1
        else:
            self.gold_in_top_128 += 1
            for k in self.gold_buried_below.keys():
                if rank > k:
                    self.gold_buried_below[k] += 1

def check_overlap(chunk_span, gt_span):
    overlap_start = max(chunk_span[0], gt_span[0])
    overlap_end = min(chunk_span[1], gt_span[1])
    return overlap_end > overlap_start


async def run_strategy(qa_gt_list, corpus, retriever, strat, use_docname_hyde=False):
    for document in tqdm(corpus, desc="Ingesting documents"):
        await retriever.ingest_document(document)
    await retriever.sync_all_documents()

    print(f"Executing {len(qa_gt_list)} queries for decomposition...")
    query_semaphore = asyncio.Semaphore(70)

    async def run_query(qa_gt):
        async with query_semaphore:
            dataset_name = "privacy_qa"
            valid_datasets = ["privacy_qa", "maud", "cuad", "contractnli"]
            for tag in qa_gt.tags:
                if tag in valid_datasets:
                    dataset_name = tag
                    break
                    
            try:
                if use_docname_hyde:
                    hypothesis = await generate_legal_hypothesis(qa_gt.query, dataset_name)
                    combined_query = f"{qa_gt.query}\n\n{hypothesis}"
                    query_response = await retriever.query(combined_query)
                else:
                    query_response = await retriever.query(qa_gt.query)
                return qa_gt, dataset_name, query_response.retrieved_snippets
            except Exception as e:
                print(f"Error executing query '{qa_gt.query[:50]}...': {e}")
                return qa_gt, dataset_name, []

    tasks = [run_query(qa_gt) for qa_gt in qa_gt_list]
    results = []
    for future in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Running queries"):
        results.append(await future)

    await retriever.cleanup()

    # Analyze Decomposition
    dataset_results = {name: DecompositionResult(name) for name in ["contractnli", "maud", "cuad", "privacy_qa"]}
    overall_result = DecompositionResult("Overall")
    
    for qa_gt, dataset_name, retrieved_snippets in results:
        # We need top 128
        top_128 = retrieved_snippets[:128]
        
        for gt in qa_gt.snippets:
            found_rank = -1
            for rank_idx, chunk in enumerate(top_128):
                if chunk.file_path == gt.file_path:
                    if check_overlap(chunk.span, gt.span):
                        found_rank = rank_idx + 1 # 1-indexed rank
                        break
            
            if dataset_name in dataset_results:
                dataset_results[dataset_name].add_snippet_result(found_rank)
            overall_result.add_snippet_result(found_rank)

    return dataset_results, overall_result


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
    corpus, tests, weights = setup_and_load_data(args.max_tests_per_benchmark, args.sort_by_document, args.seed, args.use_mini_dataset)

    run_name = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    results_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(results_dir, exist_ok=True)
    
    sys.stdout = OutputLogger(os.path.join(results_dir, "decomposition_report.txt"))

    all_csv_rows = []

    for i, config_path in enumerate(args.retrieval_configs):
        print(f"\n==============================================")
        print(f"--- Running Config {i + 1}/{len(args.retrieval_configs)}: {config_path} ---")
        
        # Check if we should override with DocName logic based on file name or a flag
        use_docname_hyde = "docname" in config_path.lower() or "hyde" in config_path.lower() or getattr(args, 'force_docname_hyde', False)
        
        if use_docname_hyde:
            print("Detected DocName/HyDE config. Applying overrides...")
            sac_rag.utils.retriever_factory.BaselineRetrievalMethod = DocNameBaselineRetrievalMethod
        else:
            # Ensure standard retrieval method is restored if running multiple in same script
            sac_rag.utils.retriever_factory.BaselineRetrievalMethod = BaselineRetrievalMethod
            
        strategy = load_strategy_from_file(config_path)
        
        # FORCE RETRIEVAL TO 128
        print("Forcing retrieval to fetch K=128 candidates...")
        if hasattr(strategy, 'embedding_top_k'):
            strategy.embedding_top_k = 128
        if isinstance(strategy, HybridStrategy):
            strategy.fusion_top_k = 128
            strategy.bm25_top_k = 128
            
        retriever = create_retriever(strategy, db_name=getattr(args, 'cache_name', None))

        dataset_results, overall_result = await run_strategy(tests, corpus, retriever, strat=strategy, use_docname_hyde=use_docname_hyde)
        
        # Print Table
        print(f"\n--- Candidate Generation vs Ranking Decomposition for {os.path.basename(config_path)} ---")
        print(f"{'Dataset':<15} | {'Gold spans':<10} | {'Gold in top-128':<15} | {'Gold absent':<12} | {'Below top-4':<12} | {'Below top-16':<12}")
        print("-" * 85)
        
        for name in ["contractnli", "maud", "cuad", "privacy_qa", "Overall"]:
            r = overall_result if name == "Overall" else dataset_results.get(name)
            if not r or r.total_gold_spans == 0: continue
            
            print(f"{name:<15} | {r.total_gold_spans:<10} | {r.gold_in_top_128:<15} | {r.gold_absent:<12} | {r.gold_buried_below[4]:<12} | {r.gold_buried_below[16]:<12}")
            
            # Save to CSV
            row = {
                "config": os.path.basename(config_path),
                "dataset": name,
                "total_gold_spans": r.total_gold_spans,
                "gold_in_top_128": r.gold_in_top_128,
                "candidate_recall_128": round(r.gold_in_top_128 / r.total_gold_spans, 4) if r.total_gold_spans > 0 else 0,
                "gold_absent (Generation Failure)": r.gold_absent,
            }
            for k in [1, 2, 4, 8, 16, 32, 64]:
                row[f"gold_buried_below_{k}"] = r.gold_buried_below[k]
                
            all_csv_rows.append(row)

    if all_csv_rows:
        df = pd.DataFrame(all_csv_rows)
        csv_path = os.path.join(results_dir, "decomposition_summary.csv")
        df.to_csv(csv_path, index=False)
        print(f"\nDecomposition summary saved to: {csv_path}")

    print(f"\nAll experiments finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-configs", "-rc", nargs='+', required=True)
    parser.add_argument("--results-dir", default="results/decomposition")
    parser.add_argument("--max-tests-per-benchmark", "-m", type=int, default=-1)
    parser.add_argument("--sort-by-document", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use-mini-dataset", action="store_true")
    parser.add_argument("--cache-name", type=str, default=None)
    parser.add_argument("--force-docname-hyde", action="store_true", help="Force applying the DocName/HyDE logic regardless of filename")
    
    os.environ["OPENAI_API_KEY"] = credentials.ai.openai_api_key.get_secret_value()
    os.environ["COHERE_API_KEY"] = credentials.ai.cohere_api_key.get_secret_value()
    
    args = parser.parse_args()
    asyncio.run(main(args))
