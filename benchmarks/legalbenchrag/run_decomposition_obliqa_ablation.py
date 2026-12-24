import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import pathlib
import random
import re
import sqlite3
import sys
import zipfile
from datetime import datetime
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import sqlite_vec
from pydantic import BaseModel, computed_field, model_validator
from tqdm import tqdm
from typing_extensions import Self

# Ensure local src is prioritized over installed package
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent / "src"))

from sac_rag.data_models import Document, QAGroundTruth, RetrievedSnippet, Snippet
from sac_rag.methods.baseline import (
    BaselineRetrievalMethod,
    BaselineRetrievalStrategy,
    EmbeddingInfo,
    serialize_f32,
)
from sac_rag.methods.hybrid import HybridStrategy
from sac_rag.utils.ai import AIEmbeddingType, ai_embedding, cache, get_ai_connection, set_ai_cache_name
from sac_rag.utils.chunking import get_chunks
from sac_rag.utils.config_loader import load_strategy_from_file
from sac_rag.utils.credentials import credentials
from sac_rag.utils.retriever_factory import create_retriever
from sac_rag.utils.stats_tracker import stats_tracker
import sac_rag.utils.retriever_factory

logger = logging.getLogger(__name__)

# Save original BaselineRetrievalMethod so we can cleanly switch between Standard RAG and DocName
_ORIGINAL_BASELINE_RETRIEVAL_METHOD = sac_rag.utils.retriever_factory.BaselineRetrievalMethod


# --- Regulatory-Aligned Legal-HyDE for ObliQA ---
async def generate_obliqa_legal_hypothesis(query: str) -> str:
    """
    Generates a concise formal regulatory compliance hypothesis tailored to ObliQA
    (financial regulatory rulebooks, statutory obligations, compliance rules).
    Uses the same model (openai/gpt-4o-mini), temperature (0.0), length constraint (120-150 chars),
    and dual diskcache + .txt caching pattern as LegalBench-RAG's Legal-Context HyDE.
    """
    ai_conn = await get_ai_connection()
    if ai_conn.openrouter_client is None:
        raise ValueError("OpenRouter client is not initialized. Please set openrouter_api_key in credentials.")

    prompt = f"""SYSTEM:
You are an expert financial regulatory compliance lawyer. The user will ask a question regarding an unspecified financial regulatory rulebook or statutory framework.
First, analyze the query to implicitly determine its likely regulatory domain (e.g., Anti-Money Laundering, Conduct of Business, Prudential Rules, Market Rules, Governance, Financial Services Regulations).
Then, generate a highly realistic, factual, formal regulatory rule or obligation clause that contains the exact answer.
Do NOT explain your categorization. Do NOT answer the question directly. Do NOT add conversational noise.
Write ONLY the sharp, realistic regulatory rule paragraph that perfectly aligns with the semantic structure of a formal financial regulation document containing the answer.
CRITICAL INSTRUCTION: The generated hypothetical answer MUST be extremely concise, strictly between 120 and 150 characters long. Do not exceed 150 characters.

USER:
{query}

HYPOTHETICAL ANSWER:
"""

    hash_input = f"obliqa_legal_hyde_v1|||{query}"
    cache_key = hashlib.md5(hash_input.encode("utf-8")).hexdigest()

    # 1. Check diskcache safely
    try:
        cached_hypothesis = cache.get(cache_key)
        if cached_hypothesis is not None:
            return cached_hypothesis
    except Exception as e:
        logger.debug(f"Diskcache get failed in generate_obliqa_legal_hypothesis: {e}")

    # 2. Check local txt file cache
    cache_dir_base = os.environ.get("SAC_CACHE_DIR", str(pathlib.Path.cwd() / "data" / "cache"))
    hyde_cache_dir = pathlib.Path(cache_dir_base) / "obliqa_legal_hyde"
    hyde_cache_dir.mkdir(parents=True, exist_ok=True)

    txt_cache_file = hyde_cache_dir / f"{cache_key}.txt"
    if txt_cache_file.exists():
        try:
            with open(txt_cache_file, "r", encoding="utf-8") as f:
                hypothesis = f.read().strip()
                if hypothesis:
                    try:
                        cache.set(cache_key, hypothesis)
                    except Exception:
                        pass
                    return hypothesis
        except Exception as e:
            logger.debug(f"Failed reading txt cache {txt_cache_file}: {e}")

    # 3. Generate using OpenRouter (gpt-4o-mini)
    logger.info(f"Generating ObliQA Legal-HyDE for query: '{query[:40]}...'")

    for attempt in range(3):
        try:
            response = await ai_conn.openrouter_client.chat.completions.create(
                model="openai/gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.0,
            )
            hypothesis = response.choices[0].message.content.strip()

            try:
                with open(txt_cache_file, "w", encoding="utf-8") as f:
                    f.write(hypothesis)
            except Exception as e:
                logger.debug(f"Failed writing txt cache {txt_cache_file}: {e}")

            try:
                cache.set(cache_key, hypothesis)
            except Exception as e:
                logger.debug(f"Diskcache set failed in generate_obliqa_legal_hypothesis: {e}")

            return hypothesis
        except Exception as e:
            logger.warning(f"ObliQA Legal-HyDE generation failed (attempt {attempt + 1}/3): {e}")
            await asyncio.sleep(2 ** attempt)

    logger.error("Failed to generate ObliQA Legal-HyDE after 3 attempts. Returning original query.")
    return query


# --- DocName Retriever Override ---
class DocNameBaselineRetrievalMethod(BaselineRetrievalMethod):
    async def sync_all_documents(self) -> None:
        stats_tracker.start_timer("chunking_and_summarization")
        print(
            f"DocNameBaseline: Calculating chunks using strategy "
            f"'{self.retrieval_strategy.chunking_strategy.strategy_name}'..."
        )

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
            chunking_params["use_cache"] = getattr(self.retrieval_strategy.chunking_strategy, "use_cache", True)

        all_chunks_tasks = []
        for document in self.documents.values():
            task = asyncio.create_task(get_chunks(document=document, **chunking_params))
            all_chunks_tasks.append(task)

        results_of_chunking_tasks = await asyncio.gather(*all_chunks_tasks)

        all_chunks = []
        for chunk_list_for_doc in results_of_chunking_tasks:
            all_chunks.extend(chunk_list_for_doc)

        stats_tracker.set("chunks_created", len(all_chunks))
        stats_tracker.stop_timer("chunking_and_summarization")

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
                self.sqlite_db.execute(
                    f"CREATE VIRTUAL TABLE vec_items USING vec0(embedding float[{len(embeddings[0])}])"
                )

        if not embeddings:
            return

        with self.sqlite_db:
            for i, emb in enumerate(embeddings):
                self.sqlite_db.execute(
                    "INSERT INTO vec_items(rowid, embedding) VALUES (?, ?)", (i + 1, serialize_f32(emb))
                )
                chunk = all_chunks[i]
                self.embedding_infos.append(
                    EmbeddingInfo(document_id=chunk.file_path, span=chunk.span, processed_content=chunk_contents[i])
                )


# --- CRUX Evaluation Logic (Identical to LegalBench-RAG scripts) ---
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


# --- Pydantic Models for Standard Benchmark (Identical to LegalBench-RAG scripts) ---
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
            i
            for i, qa_result in enumerate(self.qa_result_list)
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
            i
            for i, qa_result in enumerate(self.qa_result_list)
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


# --- Official ObliQA Document ID -> Human-Readable Title Map ---
# Sourced directly from RegNLP/ObliQADataset/scripts/DocumentMap.rtf
OFFICIAL_OBLIQA_DOC_TITLES: Dict[str, str] = {
    "1": "Anti-Money Laundering and Sanctions Rules and Guidance (AML)",
    "2": "Captive Insurance Business Rules (CIB)",
    "3": "Conduct of Business Rulebook (COBS)",
    "4": "Fees Rules (FEES)",
    "5": "Fund Passporting Rules (FP)",
    "6": "Fund Rules (FUNDS)",
    "7": "General Rulebook (GEN)",
    "8": "Glossary (GLO)",
    "9": "Islamic Finance Rules (IFR)",
    "10": "Market Infrastructure Rulebook (MIR)",
    "11": "Market Rules (MKT)",
    "12": "Prudential - Insurance Business (PIN)",
    "13": "Prudential - Investment, Insurance Intermediation and Banking Rules (PRU)",
    "14": "Bank Recovery and Resolution Regulations 2018 (BRR)",
    "15": "Common Reporting Standard Regulations 2017 (CRS)",
    "16": "Foreign Account Tax Compliance Regulations 2022",
    "17": "Financial Services and Markets Regulations 2015 (FSMR)",
    "18": "Guidance - Regulatory Framework for Fund Managers of Venture Capital Funds",
    "19": "Guidance - Regulation of Virtual Asset Activities in ADGM",
    "20": "Guidance - Application of English Laws in ADGM",
    "21": "Guidance - Application Programming Interfaces (APIs) in ADGM",
    "22": "Code of Market Conduct (CMC)",
    "23": "FSRA Confidentiality Policy (CONF)",
    "24": "Guiding Principles for the FSRA Approach to Virtual Asset Regulation and Supervision",
    "25": "Environmental Social and Governance (ESG) Disclosures Guidance",
    "26": "FinTech Regulatory Laboratory (RegLab) Guidance",
    "27": "Guidance & Policies Manual (GPM)",
    "28": "Guidance - Continuous Disclosure",
    "29": "Guidance - Regulation of Digital Security Offerings and Virtual Assets under FSMR",
    "30": "Guidance - Disclosure Requirements for Mining Reporting Entities",
    "31": "Guidance - Disclosure Requirements for Petroleum Reporting Entities",
    "32": "Supplementary Guidance - Private Credit Funds",
    "33": "Guidance - Regulation of Digital Securities Activities in ADGM",
    "34": "Guidance - Regulation of Spot Commodity Activities in ADGM",
    "35": "Guidance - Regulatory Framework for Private Financing Platforms and MTFs dealing with Private Capital Markets",
    "36": "Guidance - Principles for the Effective Management of Climate-related Financial Risks",
    "37": "Supplementary Guidance - Authorisation of Digital Investment Management (Robo-advisory) Activities",
    "38": "Supplementary Guidance - Regulatory Framework for Authorised Persons dealing in OTC Leveraged Products for Retail Clients",
    "39": "Supplementary Guidance - Sustainable Finance Regulatory Framework",
    "40": "Guidance Notes for the Common Reporting Standard (CRS) United Arab Emirates",
}


# --- Official ObliQA Data Loader ---
def _extract_document_title(
    doc_id: str,
    json_filename: str,
    passages: List[Dict[str, Any]],
    custom_titles: Optional[Dict[str, str]] = None,
) -> str:
    """
    Resolves the official human-readable ADGM regulatory document title for ObliQA
    so DocName injects the real document name (matching LegalBench-RAG's DocName).
    """
    if custom_titles and str(doc_id) in custom_titles:
        return custom_titles[str(doc_id)].strip()

    if str(doc_id) in OFFICIAL_OBLIQA_DOC_TITLES:
        return OFFICIAL_OBLIQA_DOC_TITLES[str(doc_id)]

    stem = pathlib.Path(json_filename).stem
    if not re.fullmatch(r"(?:doc(?:ument)?[_-]?)?\d+", stem, flags=re.IGNORECASE):
        clean_stem = re.sub(r"[_-]+", " ", stem).strip()
        if clean_stem:
            return clean_stem

    return f"ADGM_Regulatory_Document_{doc_id}"


def _locate_structured_docs_dir(obliqa_dir: pathlib.Path) -> pathlib.Path:
    """Finds or auto-extracts StructuredRegulatoryDocuments inside obliqa_dir."""
    candidates = [
        obliqa_dir / "StructuredRegulatoryDocuments",
        obliqa_dir / "StructuredRegulatoryDocuments" / "StructuredRegulatoryDocuments",
    ]
    for c in candidates:
        if c.is_dir() and list(c.glob("*.json")):
            return c

    zip_path = obliqa_dir / "StructuredRegulatoryDocuments.zip"
    if zip_path.exists():
        extract_target = obliqa_dir / "StructuredRegulatoryDocuments"
        print(f"Extracting {zip_path} to {extract_target}...")
        extract_target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_target)
        for c in candidates:
            if c.is_dir() and list(c.glob("*.json")):
                return c
        # Check any nested directory created by the zip
        for p in extract_target.rglob("*.json"):
            return p.parent

    raise FileNotFoundError(
        f"Could not find ObliQA 'StructuredRegulatoryDocuments' folder or 'StructuredRegulatoryDocuments.zip' "
        f"in '{obliqa_dir}'.\n"
        f"Please clone the official dataset first:\n"
        f"  git clone https://github.com/RegNLP/ObliQADataset.git {obliqa_dir}"
    )


def setup_and_load_obliqa(
    obliqa_dir: str,
    split: str = "test",
    max_tests: int = -1,
    sort_by_doc: bool = False,
    seed: Optional[int] = None,
    doc_titles_json: Optional[str] = None,
) -> Tuple[List[Document], List[QAGroundTruth], List[float]]:
    """
    Loads the official RegNLP/ObliQADataset corpus and QA split, reconstructing each
    full regulatory document while tracking exact character spans for every (DocumentID, PassageID)
    so span-level IR, CRUX, and Top-256 Decomposition metrics are 100% comparable to LegalBench-RAG.
    """
    obliqa_path = pathlib.Path(obliqa_dir)
    split_file = obliqa_path / f"ObliQA_{split}.json"
    if not split_file.exists():
        raise FileNotFoundError(
            f"ObliQA split file not found at '{split_file}'.\n"
            f"Please clone the official dataset first:\n"
            f"  git clone https://github.com/RegNLP/ObliQADataset.git {obliqa_dir}"
        )

    docs_dir = _locate_structured_docs_dir(obliqa_path)

    custom_titles: Optional[Dict[str, str]] = None
    if doc_titles_json and os.path.exists(doc_titles_json):
        with open(doc_titles_json, "r", encoding="utf-8") as f:
            raw_titles = json.load(f)
            custom_titles = {str(k): str(v) for k, v in raw_titles.items()}

    # 1. Load all structured regulatory documents and record exact spans per passage
    corpus: List[Document] = []
    doc_id_to_file_path: Dict[str, str] = {}
    # Store list of (file_path, span, passage_text) per (doc_id, passage_id) to handle duplicate PassageIDs cleanly
    passage_spans_by_doc_pid: Dict[Tuple[str, str], List[Tuple[str, Tuple[int, int], str]]] = {}
    passage_span_by_uuid: Dict[str, Tuple[str, Tuple[int, int]]] = {}
    doc_full_text_by_id: Dict[str, Tuple[str, str]] = {}

    json_files = sorted(docs_dir.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 999999)
    print(f"Loading {len(json_files)} ObliQA structured regulatory documents from '{docs_dir}'...")

    # Materialize reconstructed ObliQA docs under data/corpus/obliqa/ so sac_rag.data_models.Snippet.answer
    # (which reads {cwd}/data/corpus/{file_path} during Pydantic JSON serialization) works natively,
    # while os.path.basename(file_path) still yields the clean ADGM document title for DocName.
    obliqa_corpus_mirror_dir = pathlib.Path.cwd() / "data" / "corpus" / "obliqa"
    obliqa_corpus_mirror_dir.mkdir(parents=True, exist_ok=True)

    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            entries = json.load(f)

        if not isinstance(entries, list) or not entries:
            continue

        # Determine DocumentID from entries (fallback to filename stem)
        raw_doc_id = entries[0].get("DocumentID", jf.stem)
        doc_id = str(raw_doc_id)

        # Build safe display name under obliqa/ subfolder (os.path.basename keeps exact clean title)
        raw_title = _extract_document_title(doc_id, jf.name, entries, custom_titles)
        safe_title = re.sub(r'[\\/:*?"<>|]+', "_", raw_title).strip()
        file_path_key = f"obliqa/{safe_title}"

        parts: List[str] = []
        cursor = 0
        for entry in entries:
            passage_text = str(entry.get("Passage", ""))
            if not passage_text.strip():
                continue
            if parts:
                parts.append("\n\n")
                cursor += 2
            start = cursor
            parts.append(passage_text)
            cursor += len(passage_text)
            end = cursor

            pid = str(entry.get("PassageID", "")).strip()
            uid = str(entry.get("ID", "")).strip()
            entry_doc_id = str(entry.get("DocumentID", doc_id))

            if pid:
                passage_spans_by_doc_pid.setdefault((entry_doc_id, pid), []).append(
                    (file_path_key, (start, end), passage_text.strip())
                )
            if uid:
                passage_span_by_uuid[uid] = (file_path_key, (start, end))

        full_text = "".join(parts)
        if full_text.strip():
            mirror_file = obliqa_corpus_mirror_dir / safe_title
            if not mirror_file.exists() or mirror_file.stat().st_size != len(full_text.encode("utf-8")):
                with open(mirror_file, "w", encoding="utf-8") as mf:
                    mf.write(full_text)
            corpus.append(Document(file_path=file_path_key, content=full_text))
            doc_id_to_file_path[doc_id] = file_path_key
            doc_full_text_by_id[doc_id] = (file_path_key, full_text)

    print(f"Loaded {len(corpus)} ObliQA documents. Official DocumentID -> DocName mapping:")
    for did in sorted(doc_id_to_file_path.keys(), key=lambda x: int(x) if x.isdigit() else 999999):
        print(f"  DocumentID {did:>2} -> {doc_id_to_file_path[did]}")

    # 2. Load QA split and map every gold passage to its exact span
    with open(split_file, "r", encoding="utf-8") as f:
        raw_qa_items = json.load(f)

    all_tests: List[QAGroundTruth] = []
    skipped_passages = 0
    skipped_queries = 0

    for item in raw_qa_items:
        question = str(item.get("Question", "")).strip()
        raw_passages = item.get("Passages", [])
        if not question or not raw_passages:
            skipped_queries += 1
            continue

        snippets: List[Snippet] = []
        seen_spans = set()
        for p in raw_passages:
            p_doc_id = str(p.get("DocumentID", "")).strip()
            p_pid = str(p.get("PassageID", "")).strip()
            p_uid = str(p.get("ID", "")).strip()
            p_text = str(p.get("Passage", "")).strip()

            resolved = None
            if p_uid and p_uid in passage_span_by_uuid:
                resolved = passage_span_by_uuid[p_uid]
            elif (p_doc_id, p_pid) in passage_spans_by_doc_pid:
                candidates = passage_spans_by_doc_pid[(p_doc_id, p_pid)]
                if len(candidates) == 1:
                    resolved = (candidates[0][0], candidates[0][1])
                else:
                    # Disambiguate duplicate (DocumentID, PassageID) using exact passage text
                    for fp_c, span_c, txt_c in candidates:
                        if txt_c == p_text or (p_text and p_text in txt_c):
                            resolved = (fp_c, span_c)
                            break
                    if resolved is None:
                        resolved = (candidates[0][0], candidates[0][1])
            elif p_doc_id in doc_full_text_by_id and p_text:
                # Exact substring fallback inside the target document
                fp, doc_text = doc_full_text_by_id[p_doc_id]
                pos = doc_text.find(p_text)
                if pos != -1:
                    resolved = (fp, (pos, pos + len(p_text)))

            if resolved is None:
                skipped_passages += 1
                continue

            fp, span = resolved
            if (fp, span) not in seen_spans:
                seen_spans.add((fp, span))
                snippets.append(Snippet(file_path=fp, span=span))

        if not snippets:
            skipped_queries += 1
            continue

        tag = "obliqa_multi" if len(snippets) > 1 else "obliqa_single"
        all_tests.append(
            QAGroundTruth(
                query=question,
                snippets=snippets,
                tags=["obliqa", tag],
            )
        )

    if skipped_passages or skipped_queries:
        print(
            f"[ObliQA Loader] Resolved {len(all_tests)}/{len(raw_qa_items)} queries "
            f"(skipped {skipped_queries} queries, {skipped_passages} unmatched passages)."
        )
    else:
        print(f"[ObliQA Loader] Resolved 100% of {len(all_tests)} queries and all gold passages.")

    # Optional subsampling matching LegalBench-RAG flags
    sampled_tests = all_tests
    if 0 < max_tests < len(all_tests):
        if sort_by_doc:
            all_tests = sorted(all_tests, key=lambda t: t.snippets[0].file_path if t.snippets else "")
        else:
            random.seed(seed if seed is not None else f"obliqa_{split}_{max_tests}")
            random.shuffle(all_tests)
        sampled_tests = all_tests[:max_tests]

    weights = [1.0 / len(sampled_tests)] * len(sampled_tests) if sampled_tests else []
    return corpus, sampled_tests, weights


# --- Core Run Logic (Supports standard_rag, docname, docname_hyde) ---
async def run_method(
    method_name: str,
    qa_gt_list: List[QAGroundTruth],
    corpus: List[Document],
    retriever: Any,
    strat: Any,
    weights: Optional[List[float]] = None,
):
    use_hyde = method_name in {"docname_hyde", "standard_hyde"}

    for document in tqdm(corpus, desc=f"[{method_name}] Ingesting documents"):
        await retriever.ingest_document(document)
    await retriever.sync_all_documents()

    final_k_values = strat.rerank_top_k
    if not final_k_values:
        raise ValueError("No 'rerank_top_k' list found in the strategy config.")

    print(f"Executing {len(qa_gt_list)} ObliQA queries for method '{method_name}' (use_hyde={use_hyde})...")
    query_semaphore = asyncio.Semaphore(70)

    full_query_results: List[Tuple[int, QAGroundTruth, str, List[RetrievedSnippet], Dict[int, Dict[str, float]]]] = []

    async def run_query(idx: int, qa_gt: QAGroundTruth):
        async with query_semaphore:
            sub_tag = "obliqa_multi" if "obliqa_multi" in qa_gt.tags else "obliqa_single"
            try:
                if use_hyde:
                    hypothesis = await generate_obliqa_legal_hypothesis(qa_gt.query)
                    query_text = f"{qa_gt.query}\n\n{hypothesis}"
                else:
                    query_text = qa_gt.query

                query_response = await retriever.query(query_text)
                retrieved_snippets = query_response.retrieved_snippets
            except Exception as e:
                print(f"Error executing query '{qa_gt.query[:50]}...': {e}")
                retrieved_snippets = []

        try:
            crux_metrics = evaluate_crux_deterministic(qa_gt, retrieved_snippets, final_k_values)
        except Exception as e:
            print(f"Error evaluating CRUX for query: {e}")
            crux_metrics = {k: {"coverage": 0.0, "alpha_ndcg": 0.0, "density": 0.0} for k in final_k_values}

        return idx, qa_gt, sub_tag, retrieved_snippets, crux_metrics

    tasks = [run_query(idx, qa_gt) for idx, qa_gt in enumerate(qa_gt_list)]
    for future in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"[{method_name}] Running queries"):
        full_query_results.append(await future)

    # Sort results by original index to ensure weights align correctly
    full_query_results.sort(key=lambda x: x[0])

    await retriever.cleanup()

    # --- Process Decomposition Results (on full 256) ---
    subset_results = {name: DecompositionResult(name) for name in ["obliqa_single", "obliqa_multi"]}
    overall_result = DecompositionResult("Overall")

    for _, qa_gt, sub_tag, retrieved_snippets, _ in full_query_results:
        top_256 = retrieved_snippets[:256]
        for gt in qa_gt.snippets:
            found_rank = -1
            for rank_idx, chunk in enumerate(top_256):
                if chunk.file_path == gt.file_path:
                    if check_overlap(chunk.span, gt.span):
                        found_rank = rank_idx + 1  # 1-indexed
                        break

            if sub_tag in subset_results:
                subset_results[sub_tag].add_snippet_result(found_rank)
            overall_result.add_snippet_result(found_rank)

    # --- Process Standard Benchmark Results (per K cutoff) ---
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
                    crux_density=metrics_for_k["density"],
                )
            )

        results_by_k[k] = BenchmarkResult(
            qa_result_list=qa_results_for_k,
            weights=weights if weights is not None else [1.0] * len(qa_results_for_k),
        )

    return subset_results, overall_result, results_by_k


def create_summary_row(
    idx: int,
    config_path: str,
    method_name: str,
    strategy: Any,
    result: BenchmarkResult,
    top_k: int,
) -> Dict[str, Any]:
    row = {
        "i": idx,
        "config_file": config_path,
        "ablation_method": method_name,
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

    for subset_name in ["obliqa_single", "obliqa_multi"]:
        avg_recall, avg_precision = result.get_avg_recall_and_precision(subset_name)
        avg_cov, avg_ndcg, avg_den = result.get_avg_crux_metrics(subset_name)
        row[f"{subset_name}|recall"] = avg_recall
        row[f"{subset_name}|precision"] = avg_precision
        row[f"{subset_name}|crux_coverage"] = avg_cov
        row[f"{subset_name}|crux_alpha_ndcg"] = avg_ndcg
        row[f"{subset_name}|crux_density"] = avg_den
        f1 = float("nan")
        if not (math.isnan(avg_precision) or math.isnan(avg_recall)) and (avg_precision + avg_recall > 0):
            f1 = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
        row[f"{subset_name}|f1_score"] = f1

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
    if getattr(args, "cache_name", None):
        set_ai_cache_name(args.cache_name)

    start_time = datetime.now()
    run_name = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    results_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(results_dir, exist_ok=True)

    sys.stdout = OutputLogger(os.path.join(results_dir, "obliqa_ablation_report.txt"))

    corpus, tests, weights = setup_and_load_obliqa(
        obliqa_dir=args.obliqa_dir,
        split=args.split,
        max_tests=args.max_tests,
        sort_by_doc=args.sort_by_document,
        seed=args.seed,
        doc_titles_json=args.doc_titles_json,
    )

    print(
        f"\n[ObliQA Benchmark] Split: {args.split} | Documents: {len(corpus)} | "
        f"Queries: {len(tests)} | Ablation Methods: {args.methods}"
    )

    all_csv_rows = []
    summary_rows = []

    for i, config_path in enumerate(args.retrieval_configs):
        config_basename = os.path.basename(config_path)
        config_stem, _ = os.path.splitext(config_basename)

        for method_name in args.methods:
            print(f"\n==============================================================")
            print(
                f"--- Running Config {i + 1}/{len(args.retrieval_configs)}: {config_path} "
                f"| Method: {method_name} ---"
            )

            strategy = load_strategy_from_file(config_path)

            # Switch retriever class cleanly per ablation method
            if method_name in {"docname", "docname_hyde"}:
                print("Applying DocName augmentation override...")
                sac_rag.utils.retriever_factory.BaselineRetrievalMethod = DocNameBaselineRetrievalMethod
            else:
                print("Using standard BaselineRetrievalMethod (no DocName override)...")
                sac_rag.utils.retriever_factory.BaselineRetrievalMethod = _ORIGINAL_BASELINE_RETRIEVAL_METHOD

            # FORCE RETRIEVAL TO 256 (matching LegalBench-RAG decomposition protocol)
            print("Forcing retrieval to fetch K=256 candidates...")
            if hasattr(strategy, "embedding_top_k"):
                strategy.embedding_top_k = 256
            if isinstance(strategy, HybridStrategy):
                strategy.fusion_top_k = 256
                strategy.bm25_top_k = 256

            db_prefix = getattr(args, "cache_name", None) or "obliqa"
            retriever = create_retriever(strategy, db_name=f"{db_prefix}_{method_name}_{os.getpid()}")

            subset_results, overall_result, results_by_k = await run_method(
                method_name=method_name,
                qa_gt_list=tests,
                corpus=corpus,
                retriever=retriever,
                strat=strategy,
                weights=weights,
            )

            # 1. Summarize Decomposition
            print(
                f"\n--- Candidate Generation vs Ranking Decomposition for {config_basename} "
                f"(Method: {method_name}) ---"
            )
            print(
                f"{'Subset':<15} | {'Gold spans':<10} | {'Gold in top-256':<15} | "
                f"{'Gold absent':<12} | {'Below top-4':<12} | {'Below top-16':<12} | {'MRR@256':<8}"
            )
            print("-" * 98)

            for name in ["obliqa_single", "obliqa_multi", "Overall"]:
                r = overall_result if name == "Overall" else subset_results.get(name)
                if not r or r.total_gold_spans == 0:
                    continue

                mrr_val = r.get_mrr()
                print(
                    f"{name:<15} | {r.total_gold_spans:<10} | {r.gold_in_top_256:<15} | "
                    f"{r.gold_absent:<12} | {r.gold_buried_below[4]:<12} | {r.gold_buried_below[16]:<12} | "
                    f"{mrr_val:<8.4f}"
                )

                row = {
                    "config": config_basename,
                    "ablation_method": method_name,
                    "dataset": name,
                    "total_gold_spans": r.total_gold_spans,
                    "gold_in_top_256": r.gold_in_top_256,
                    "candidate_recall_256": round(r.gold_in_top_256 / r.total_gold_spans, 4)
                    if r.total_gold_spans > 0
                    else 0,
                    "gold_absent (Generation Failure)": r.gold_absent,
                    "mrr_256": round(mrr_val, 4),
                }
                for k in [1, 2, 4, 8, 16, 32, 64, 128]:
                    row[f"gold_buried_below_{k}"] = r.gold_buried_below[k]
                all_csv_rows.append(row)

            # Save gold ranks for CDF
            ranks_file = os.path.join(results_dir, f"gold_ranks_{method_name}_{config_basename}.json")
            all_ranks = {}
            for ds_name in ["obliqa_single", "obliqa_multi", "Overall"]:
                r_ranks = overall_result if ds_name == "Overall" else subset_results.get(ds_name)
                if r_ranks:
                    all_ranks[ds_name] = r_ranks.gold_ranks
            with open(ranks_file, "w", encoding="utf-8") as f:
                json.dump(all_ranks, f)

            # 2. Summarize Standard Results (IR + CRUX) and save per-query JSONs
            for k, result in results_by_k.items():
                print(f"--- Post-Processing results for k={k} (Method: {method_name}) ---")
                print(f"  Overall Avg Recall:     {100 * result.avg_recall:.2f}%")
                print(f"  Overall Avg Precision:  {100 * result.avg_precision:.2f}%")
                print(f"  Overall Avg F1-Score:   {100 * result.avg_f1_score:.2f}%")
                print(f"  Overall CRUX Coverage:  {result.avg_crux_coverage:.4f}")
                print(f"  Overall CRUX a-nDCG:    {result.avg_crux_alpha_ndcg:.4f}")
                print(f"  Overall CRUX Density:   {result.avg_crux_density:.4f}")

                result_filename = os.path.join(results_dir, f"{i}_{config_stem}_{method_name}_k{k}.json")
                with open(result_filename, "w", encoding="utf-8") as f:
                    f.write(result.model_dump_json(indent=2))

                summary_rows.append(create_summary_row(i, config_path, method_name, strategy, result, k))

    # Restore original class at exit
    sac_rag.utils.retriever_factory.BaselineRetrievalMethod = _ORIGINAL_BASELINE_RETRIEVAL_METHOD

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

    print(f"\nAll ObliQA experiments finished. Results saved in: {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run ObliQA generalization ablation (Standard RAG vs DocName + Regulatory Legal-HyDE)."
    )
    parser.add_argument("--retrieval-configs", "-rc", nargs="+", required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["standard_rag", "docname_hyde"],
        choices=["standard_rag", "docname", "standard_hyde", "docname_hyde"],
        help="Ablation methods to run (default: standard_rag docname_hyde)",
    )
    parser.add_argument(
        "--obliqa-dir",
        type=str,
        default="./data/obliqa",
        help="Path to cloned RegNLP/ObliQADataset directory (default: ./data/obliqa)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "dev", "test"],
        help="Official ObliQA split to evaluate (default: test)",
    )
    parser.add_argument(
        "--doc-titles-json",
        type=str,
        default=None,
        help="Optional JSON mapping DocumentID -> human-readable document title for DocName",
    )
    parser.add_argument("--results-dir", default="results/decomposition_obliqa_ablation")
    parser.add_argument("--max-tests", "-m", type=int, default=-1, help="Optional cap on number of queries (-1 = all)")
    parser.add_argument("--sort-by-document", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cache-name", type=str, default="obliqa_ablation")

    args = parser.parse_args()

    os.environ["OPENAI_API_KEY"] = credentials.ai.openai_api_key.get_secret_value()
    os.environ["COHERE_API_KEY"] = credentials.ai.cohere_api_key.get_secret_value()

    asyncio.run(main(args))
