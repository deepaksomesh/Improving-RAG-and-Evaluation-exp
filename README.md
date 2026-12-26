# Beyond Document Mismatch: Diagnosing and Reducing Retrieval Failures in Legal RAG

> **MSc Computer Science Thesis — Leiden Institute of Advanced Computer Science (LIACS), Leiden University**  
> **Author:** Deepak Somesh Kumar Jyothi  
> **Supervisors:** Dr. Gijs Wijnholds, Prof. Dr. Suzan Verberne

---

## Overview

Retrieval-Augmented Generation (RAG) in legal domains depends on surfacing the exact governing clause from hundreds of structurally similar agreements. When a retriever fails to return the right passage in the top $k$, aggregate recall alone cannot tell you *why* it failed—whether the evidence was never retrieved into the candidate pool at all, or whether it was retrieved but buried below the cutoff.

This repository accompanies the thesis *Beyond Document Mismatch: Diagnosing and Reducing Retrieval Failures in Legal RAG*. Built on top of the [Summary-Augmented Chunking (SAC)](https://github.com/DevelopedByMarkus/summary-augmented-chunking) codebase and evaluated on **LegalBench-RAG** (ContractNLI, CUAD, MAUD, PrivacyQA), this project introduces a diagnostic evaluation framework and systematically tests interventions at three points in the retrieval pipeline:

1. **Document-side context (Indexing):** Comparing standard chunking, BM25 / weighted RRF hybrid retrieval, Summary-Augmented Chunking (SAC), zero-cost filename prepending (**DocName**), and embedding-level document/cluster centroids.
2. **Query-side transformation (First-stage query):** Generating short hypothetical legal clauses (**Legal-HyDE**) and comparing original queries ($Q$), hypotheses alone ($H$), and concatenated queries ($Q+H$).
3. **Second-stage reranking:** Contrasting an off-the-shelf cross-encoder (`BAAI/bge-reranker-v2-m3`) against zero-shot LLM **Setwise Heapsort** reranking (`Qwen2.5-14B/32B-Instruct-AWQ`).

Alongside standard character-level IR metrics (`Recall`, `Precision`, `F1`) and Document-Level Retrieval Mismatch (`DRM`), every experiment decomposes missed gold spans at $k = 256$ into **candidate-generation misses** (absent from the top-256 pool) and **ranking misses** (present in top-256, ranked below $k$), tracks span-level **CRUX** metrics (`Coverage`, `α-nDCG`, `Density`), and compares against an **oracle-document upper bound** that restricts search to the gold document(s).

---

## Setup

### 1. Environment & Dependencies

Python 3.10+ is recommended. Create a virtual environment (or Conda environment) and install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Most decomposition scripts automatically prepend `src/` to `sys.path`. For scripts that import `sac_rag` directly (such as `run_benchmark_oracle.py`), run from the repository root with `PYTHONPATH=src`:

```bash
export PYTHONPATH=src            # On Windows PowerShell: $env:PYTHONPATH="src"
```

### 2. API Credentials

Copy the credentials template and add your API keys:

```bash
cp credentials/credentials.example.toml credentials/credentials.toml
```

Edit [`credentials/credentials.toml`](credentials/credentials.example.toml):
- **`openrouter_base_url` & `openai_openrouter_api_key`** — Used for `google/gemini-embedding-001` embeddings and `openai/gpt-4o-mini` (SAC document summaries & Legal-HyDE hypothetical clauses) via OpenRouter (`https://openrouter.ai/api/v1`).
- **`openai_api_key`** — Required if running OpenAI embeddings (`text-embedding-3-large`) or direct OpenAI models.
- **`cohere_api_key` / `voyageai_api_key`** — Optional; only needed if you configure Cohere or Voyage models.
- **`[dropbox] token`** — Required only if using the bundled Dropbox download script below.

Embeddings, document summaries, and Legal-HyDE outputs are cached locally via `diskcache` under `data/cache/` so repeated experiments reuse prior API calls.

### 3. Download the LegalBench-RAG Dataset

Download the benchmark corpus and query files into `data/legalbenchrag/` (or place the official LegalBench-RAG `corpus/` and `benchmarks/` folders there directly):

```bash
PYTHONPATH=src python benchmarks/legalbenchrag/setup/download_legalbenchrag.py
```

> **Note on corpus completeness:** The LegalBench-RAG benchmark contains 714 documents and 6,889 queries (10,928 gold spans). Sixteen MAUD filenames contain `||` characters and one CUAD filename (`LECLANCHÉ`) has a Unicode NFC/NFD normalization mismatch. [`src/sac_rag/utils/utils.py`](src/sac_rag/utils/utils.py) resolves both automatically on Linux/macOS so all 714 documents and 6,889 queries load cleanly. On Windows NTFS (where `|` is disallowed in filenames), 698 documents load (including the Unicode-fixed CUAD file).

### 4. Optional: Local vLLM Server for Setwise Reranking

Setwise LLM reranking queries an OpenAI-compatible local server (default `http://localhost:8000/v1`). To run the thesis 32B or 14B Setwise configurations on a GPU node with vLLM:

```bash
vllm serve Qwen/Qwen2.5-32B-Instruct-AWQ \
  --quantization awq_marlin \
  --dtype half \
  --max-model-len 8192 \
  --port 8000
```

Override the endpoint or model at runtime with `--llm-url`, `--llm-model`, `--setwise-k`, `--setwise-window`, and `--setwise-c`.

---

## Interactive Pipeline & Code Map

The diagram below mirrors **Figure 3.1** of the thesis. Click any stage or component underneath it to inspect the exact runnable scripts, internal `src/sac_rag/` dependencies, JSON configurations, and CLI commands.

```mermaid
flowchart LR
    subgraph IDX["Indexing & Document Context"]
        direction TB
        C["LegalBench-RAG Corpus<br/>(CUAD, MAUD, ContractNLI, PrivacyQA)"]
        CH["Recursive Character Chunking<br/>(1,800 chars, 10% overlap)"]
        I1["(1) Document-Side Context<br/>Standard · BM25/Hybrid · SAC · DocName · Centroids"]
        VDB[("Vector & BM25 Index<br/>(sqlite-vec + bm25s)")]
        C --> CH --> I1 --> VDB
    end

    subgraph RET["First-Stage Retrieval & Reranking"]
        direction TB
        Q["Benchmark Query (Q)"]
        I2["(2) Query Transformation<br/>Q · Legal-HyDE (H) · Concatenated (Q+H)"]
        FS["First-Stage Retrieval<br/>(Top-256 Candidate Pool)"]
        I3["(3) Second-Stage Reranking<br/>bge-reranker-v2-m3 · Setwise Qwen2.5"]
        Q --> I2 --> FS --> I3
    end

    subgraph EVAL["Diagnostic Evaluation"]
        direction TB
        DEC["Error Decomposition @256<br/>(Candidate Misses vs. Ranking Misses)"]
        IR["Character-Level IR & DRM<br/>(Recall, Precision, F1, DRM@k)"]
        CRUX["Span-Level CRUX Metrics<br/>(Coverage, α-nDCG, Density)"]
        ORC["Oracle-Document Upper Bound<br/>(Within-Document Search Only)"]
    end

    VDB --> FS
    FS --> DEC
    I3 --> DEC
    DEC --> IR
    DEC --> CRUX
    VDB -.-> ORC
```

### Click a Pipeline Stage to Expand Files, Dependencies & Commands

<details>
<summary><strong>0. Core Shared Library — <code>src/sac_rag/</code> (Common Dependencies Across All Scripts)</strong></summary>

Every benchmark script builds on this shared package:

| Module | Role in Pipeline | Key Symbols |
| :--- | :--- | :--- |
| [`src/sac_rag/data_models.py`](src/sac_rag/data_models.py) | Benchmark, document, span, and retriever interfaces | `Document`, `QAGroundTruth`, `Snippet`, `RetrievedSnippet`, `RetrievalMethod`, `sort_and_merge_spans` |
| [`src/sac_rag/utils/chunking.py`](src/sac_rag/utils/chunking.py) | Recursive character splitting (`rcts`) and SAC summary prepending (`summary_rcts`) | `Chunk`, `ChunkingStrategy`, `get_chunks` |
| [`src/sac_rag/utils/ai.py`](src/sac_rag/utils/ai.py) | Batched embedding & LLM calls with persistent `diskcache` storage | `ai_embedding`, `AIEmbeddingType`, `generate_document_summary`, `set_ai_cache_name` |
| [`src/sac_rag/utils/hyde.py`](src/sac_rag/utils/hyde.py) | Legal-HyDE clause generator (`gpt-4o-mini`, 120–150 char legal clause, cached) | `generate_legal_context_hypothesis` |
| [`src/sac_rag/methods/baseline.py`](src/sac_rag/methods/baseline.py) | Dense vector indexing and cosine search in `sqlite-vec` | `BaselineRetrievalStrategy`, `BaselineRetrievalMethod`, `EmbeddingInfo` |
| [`src/sac_rag/methods/hybrid.py`](src/sac_rag/methods/hybrid.py) | Dense + BM25 (`bm25s`) retrieval fused with weighted Reciprocal Rank Fusion | `HybridStrategy`, `HybridRetrievalMethod` |
| [`src/sac_rag/utils/config_loader.py`](src/sac_rag/utils/config_loader.py) & [`src/sac_rag/utils/retriever_factory.py`](src/sac_rag/utils/retriever_factory.py) | Parses JSON configs and instantiates the matching retriever | `load_strategy_from_file`, `create_retriever` |
| [`src/sac_rag/utils/utils.py`](src/sac_rag/utils/utils.py) | Filename sanitization & cross-platform corpus path resolution (NFC/NFD + MAUD `||`) | `sanitize_filename`, `resolve_corpus_file_path` |
| [`src/sac_rag/utils/credentials.py`](src/sac_rag/utils/credentials.py) & [`src/sac_rag/utils/stats_tracker.py`](src/sac_rag/utils/stats_tracker.py) | TOML credential loader and timing/cost instrumentation | `credentials`, `stats_tracker` |

</details>

<details>
<summary><strong>Config Selection — Chunk Size & Embedding Model Ablation (Section 4.2 / Appendix B)</strong></summary>

Evaluates chunk sizes (`1000`, `1400`, `1800`, `2200` chars at 10% overlap) and embedding models (`google/gemini-embedding-001` vs. `text-embedding-3-large`) across Standard, SAC, and DocName to select the shared backbone (`1,800` chars, `gemini-embedding-001`).

- **Script:** [`benchmarks/legalbenchrag/run_decomposition_chunksize_model_ablation.py`](benchmarks/legalbenchrag/run_decomposition_chunksize_model_ablation.py)
- **Configs:** [`configs/standard_rag.json`](configs/standard_rag.json), [`configs/default.json`](configs/default.json)
- **Depends on:** `sac_rag.methods.baseline`, `sac_rag.utils.chunking`, `sac_rag.utils.ai`, `sac_rag.utils.config_loader`, `sac_rag.utils.retriever_factory`, `sac_rag.utils.utils`
- **Run:**
  ```bash
  python benchmarks/legalbenchrag/run_decomposition_chunksize_model_ablation.py \
    --standard-config configs/standard_rag.json \
    --sac-config configs/default.json \
    --methods standard sac docname \
    --chunk-sizes 1000 1400 1800 2200 \
    --embedding-models gemini-embedding-001 text-embedding-3-large
  ```

</details>

<details>
<summary><strong>Intervention (1): Document-Side Context & First-Stage Indexing (Sections 4.3 – 4.4 / Appendices C, E)</strong></summary>

Tests how different document representations and lexical/dense signals resolve candidate-generation misses:

1. **Standard Dense, SAC, BM25-only, and Standard Hybrid**
   - **Script:** [`benchmarks/legalbenchrag/run_decomposition_experiment.py`](benchmarks/legalbenchrag/run_decomposition_experiment.py)
   - **Configs:**
     - Standard dense: [`configs/standard_rag.json`](configs/standard_rag.json)
     - Summary-Augmented Chunking (SAC): [`configs/default.json`](configs/default.json)
     - BM25 sparse-only (`fusion_weight=0.0`): [`configs/hybrid_naive.json`](configs/hybrid_naive.json)
     - Standard hybrid (`fusion_weight=0.8`): [`configs/hybrid_docname.json`](configs/hybrid_docname.json)
   - **Depends on:** `sac_rag.data_models`, `sac_rag.methods.baseline`, `sac_rag.methods.hybrid`, `sac_rag.utils.config_loader`, `sac_rag.utils.retriever_factory`, `sac_rag.utils.ai`, `sac_rag.utils.utils`
   - **Run:**
     ```bash
     # Standard RAG & SAC
     python benchmarks/legalbenchrag/run_decomposition_experiment.py -rc configs/standard_rag.json --cache-name decomp_std
     python benchmarks/legalbenchrag/run_decomposition_experiment.py -rc configs/default.json --cache-name decomp_sac

     # BM25-only & Standard Hybrid (w=0.8)
     python benchmarks/legalbenchrag/run_decomposition_experiment.py -rc configs/hybrid_naive.json --cache-name decomp_bm25
     python benchmarks/legalbenchrag/run_decomposition_experiment.py -rc configs/hybrid_docname.json --cache-name decomp_std_hybrid
     ```

2. **DocName & DocName Hybrid (Zero-Cost Filename Prepending)**
   - **Scripts:**
     - Dense DocName: [`benchmarks/legalbenchrag/run_decomposition_docname.py`](benchmarks/legalbenchrag/run_decomposition_docname.py)
     - Hybrid DocName (dense + BM25 RRF weight sweep): [`benchmarks/legalbenchrag/run_decomposition_docname_hybrid.py`](benchmarks/legalbenchrag/run_decomposition_docname_hybrid.py)
   - **Configs:** [`configs/standard_rag.json`](configs/standard_rag.json) (dense), [`configs/hybrid_docname.json`](configs/hybrid_docname.json) (hybrid)
   - **Depends on:** Subclasses `BaselineRetrievalMethod` / `HybridRetrievalMethod` to prepend `Document Name: <basename>\n\n` before embedding/indexing; imports `sac_rag.utils.chunking`, `sac_rag.utils.ai`, `sac_rag.utils.config_loader`, `sac_rag.utils.retriever_factory`
   - **Run:**
     ```bash
     python benchmarks/legalbenchrag/run_decomposition_docname.py -rc configs/standard_rag.json --cache-name decomp_docname
     python benchmarks/legalbenchrag/run_decomposition_docname_hybrid.py -rc configs/hybrid_docname.json --fusion-weight 0.8 --cache-name decomp_docname_hybrid
     ```

3. **Document-Selection Control: Stripped Queries (Figure 4.2)**
   - Evaluates Standard, SAC, and DocName when document-identifying preambles are removed from queries.
   - **Scripts:** [`benchmarks/legalbenchrag/run_decomposition_experiment_stripped.py`](benchmarks/legalbenchrag/run_decomposition_experiment_stripped.py), [`benchmarks/legalbenchrag/run_decomposition_docname_stripped.py`](benchmarks/legalbenchrag/run_decomposition_docname_stripped.py)
   - **Configs:** [`configs/standard_rag.json`](configs/standard_rag.json), [`configs/default.json`](configs/default.json)
   - **Run:**
     ```bash
     python benchmarks/legalbenchrag/run_decomposition_experiment_stripped.py -rc configs/standard_rag.json configs/default.json
     python benchmarks/legalbenchrag/run_decomposition_docname_stripped.py -rc configs/standard_rag.json
     ```

4. **Embedding-Level Document & Cluster Centroids (Figure 4.4 / Appendix C)**
   - Concatenates weighted chunk embeddings with document-mean and within-document K-Means cluster centroids in vector space.
   - **Script:** [`benchmarks/legalbenchrag/run_decomposition_document_centroid_ablation.py`](benchmarks/legalbenchrag/run_decomposition_document_centroid_ablation.py)
   - **Config:** [`configs/standard_rag.json`](configs/standard_rag.json)
   - **Depends on:** `sac_rag.methods.baseline`, `sac_rag.utils.chunking`, `sac_rag.utils.ai`, `scikit-learn` (`KMeans`), `sqlite-vec`
   - **Run:**
     ```bash
     python benchmarks/legalbenchrag/run_decomposition_document_centroid_ablation.py \
       -rc configs/standard_rag.json --experiments 1 2 3 --chunks-per-cluster 5
     ```

</details>

<details>
<summary><strong>Intervention (2): Query-Side Transformation — Q, Legal-HyDE (H), and Q+H (Section 4.5 / Appendix G)</strong></summary>

Generates a concise hypothetical legal clause (`H`) via [`src/sac_rag/utils/hyde.py`](src/sac_rag/utils/hyde.py) (`openai/gpt-4o-mini`) and compares original query (`Q`), hypothesis alone (`H`), and concatenated query (`Q+H`) on Standard, SAC, and DocName indexes.

- **Scripts:**
  - Standard & SAC (`Q`, `H`, `Q+H` ablation): [`benchmarks/legalbenchrag/run_decomposition_pure_hyde_ablation.py`](benchmarks/legalbenchrag/run_decomposition_pure_hyde_ablation.py)
  - DocName (`Q`, `H`, `Q+H` ablation): [`benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde_ablation.py`](benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde_ablation.py)
  - Standalone `Q+H` runs: [`benchmarks/legalbenchrag/run_decomposition_pure_hyde.py`](benchmarks/legalbenchrag/run_decomposition_pure_hyde.py) (Standard/SAC), [`benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde.py`](benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde.py) (DocName + Legal-HyDE — best first-stage configuration)
- **Configs:** [`configs/standard_rag.json`](configs/standard_rag.json) (Standard & DocName), [`configs/default.json`](configs/default.json) (SAC)
- **Depends on:** `sac_rag.utils.hyde` (`generate_legal_context_hypothesis`), `sac_rag.methods.baseline`, `sac_rag.utils.chunking`, `sac_rag.utils.ai`, `sac_rag.utils.config_loader`, `sac_rag.utils.retriever_factory`
- **Run:**
  ```bash
  # Standard & SAC: Q vs H vs Q+H
  python benchmarks/legalbenchrag/run_decomposition_pure_hyde_ablation.py -rc configs/standard_rag.json --cache-name decomp_std
  python benchmarks/legalbenchrag/run_decomposition_pure_hyde_ablation.py -rc configs/default.json --cache-name decomp_sac

  # DocName: Q vs H vs Q+H
  python benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde_ablation.py -rc configs/standard_rag.json --cache-name decomp_docname

  # Best first stage (DocName + Q+H)
  python benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde.py -rc configs/standard_rag.json --cache-name decomp_docname
  ```

</details>

<details>
<summary><strong>Intervention (3): Second-Stage Reranking — Cross-Encoder & Setwise Heapsort (Section 4.6 / Appendix I)</strong></summary>

Reranks first-stage candidates on both the **Standard** baseline and the **DocName + Q+H** first stage, logging both Stage-1 and Stage-2 decomposition, character-level IR, and CRUX metrics side by side.

1. **Generic Cross-Encoder (`BAAI/bge-reranker-v2-m3`, reranks all 256 candidates)**
   - **Scripts:**
     - Standard + Cross-Encoder: [`benchmarks/legalbenchrag/run_decomposition_experiment_reranker.py`](benchmarks/legalbenchrag/run_decomposition_experiment_reranker.py)
     - DocName Q+H + Cross-Encoder: [`benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde_crux_reranker.py`](benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde_crux_reranker.py)
   - **Config:** [`configs/standard_rag.json`](configs/standard_rag.json)
   - **Depends on:** `sentence_transformers.CrossEncoder`, `sac_rag.methods.baseline`, `sac_rag.utils.hyde` (for DocName Q+H), `sac_rag.utils.ai`, `sac_rag.utils.chunking`
   - **Run:**
     ```bash
     python benchmarks/legalbenchrag/run_decomposition_experiment_reranker.py \
       -rc configs/standard_rag.json --reranker-model BAAI/bge-reranker-v2-m3

     python benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde_crux_reranker.py \
       -rc configs/standard_rag.json --reranker-model BAAI/bge-reranker-v2-m3
     ```

2. **Setwise Heapsort LLM Reranking (`Qwen2.5-14B / 32B-Instruct-AWQ`, top-64 window, branching factor `c = 8`, extracts top 8 or top 16)**
   - **Scripts:**
     - Standard + Setwise: [`benchmarks/legalbenchrag/run_decomposition_setwise.py`](benchmarks/legalbenchrag/run_decomposition_setwise.py)
     - DocName Q+H + Setwise: [`benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde_crux_setwise.py`](benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde_crux_setwise.py)
   - **Config:** [`configs/standard_rag.json`](configs/standard_rag.json)
   - **Depends on:** `openai.AsyncOpenAI` (pointing to local vLLM), `sac_rag.methods.baseline`, `sac_rag.utils.hyde` (for DocName Q+H), `sac_rag.utils.ai`, `sac_rag.utils.chunking`
   - **Run (requires local vLLM server):**
     ```bash
     python benchmarks/legalbenchrag/run_decomposition_docname_legal_hyde_crux_setwise.py \
       -rc configs/standard_rag.json \
       --llm-url http://localhost:8000/v1 \
       --llm-model Qwen/Qwen2.5-32B-Instruct-AWQ \
       --setwise-k 8 --setwise-window 64 --setwise-c 8
     ```

</details>

<details>
<summary><strong>Diagnostic Evaluation — Oracle-Document Upper Bound & DRM Analysis (Section 3.3, Figure 4.3, Appendix H)</strong></summary>

1. **Oracle-Document Condition (within-document ranking upper bound)**
   - Restricts candidate search exclusively to the gold document(s) for each query so document mismatch is eliminated and within-document ranking can be measured directly.
   - **Scripts:**
     - Oracle Standard / SAC: [`benchmarks/legalbenchrag/run_benchmark_oracle.py`](benchmarks/legalbenchrag/run_benchmark_oracle.py)
     - Oracle Standard `Q / H / Q+H`: [`benchmarks/legalbenchrag/run_decomposition_oracle_pure_hyde.py`](benchmarks/legalbenchrag/run_decomposition_oracle_pure_hyde.py)
     - Oracle DocName `Q / Q+H` (with names & `--use-stripped-dataset` without names): [`benchmarks/legalbenchrag/run_decomposition_oracle_docname_ablation.py`](benchmarks/legalbenchrag/run_decomposition_oracle_docname_ablation.py)
   - **Configs:** [`configs/standard_rag.json`](configs/standard_rag.json), [`configs/default.json`](configs/default.json)
   - **Run:**
     ```bash
     PYTHONPATH=src python benchmarks/legalbenchrag/run_benchmark_oracle.py -rc configs/standard_rag.json configs/default.json
     python benchmarks/legalbenchrag/run_decomposition_oracle_pure_hyde.py -rc configs/standard_rag.json
     python benchmarks/legalbenchrag/run_decomposition_oracle_docname_ablation.py -rc configs/standard_rag.json
     ```

2. **Document-Level Retrieval Mismatch (DRM)**
   - Computes the percentage of top-$k$ retrieved chunks originating from documents outside the query's gold document set (both per-corpus and overall) from any saved per-query `*_k4.json` result file.
   - **Scripts:** [`benchmarks/legalbenchrag/plot/analyze_retrieval.py`](benchmarks/legalbenchrag/plot/analyze_retrieval.py), [`benchmarks/legalbenchrag/plot/plot_retrieval_analysis.py`](benchmarks/legalbenchrag/plot/plot_retrieval_analysis.py)
   - **Run:**
     ```bash
     python benchmarks/legalbenchrag/plot/analyze_retrieval.py <path/to/0_standard_rag_k4.json>
     ```

</details>

---

## Key Results

All headline metrics below are from **Chapter 4** of the thesis (1,800-character recursive chunks, 10% overlap, `google/gemini-embedding-001`). Character-level, span-level, and DRM values are macro-averaged across the four LegalBench-RAG corpora (in %); **Cand.** and **Rank.** are the percentages of gold spans missed in candidate generation (absent from top 256) or buried below the cutoff.

### First-Stage Retrieval & Query Transformation ($k = 4$)

| Configuration | Cand. ↓ | Rank. ↓ | R@4 ↑ | P@4 ↑ | F1@4 ↑ | α-nDCG@4 ↑ | Den@4 ↑ | DRM@4 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard (dense) | 18.0 | 49.5 | 39.5 | 5.0 | 8.8 | 37.8 | 16.4 | 31.8 |
| BM25 | 31.2 | 54.6 | 18.8 | 2.2 | 4.0 | 17.7 | 6.8 | 84.6 |
| Standard, hybrid ($w = 0.8$) | 20.5 | 49.5 | 30.8 | 4.3 | 7.5 | 30.8 | 12.8 | 65.8 |
| SAC (LLM document summary) | 0.7 | 44.1 | 64.8 | 9.8 | 17.0 | 63.3 | 25.6 | 9.8 |
| **DocName** (filename prefix) | **0.6** | 42.7 | 69.1 | 9.5 | 16.6 | 65.6 | 27.2 | **7.7** |
| DocName, hybrid ($w = 0.8$) | 1.0 | 53.5 | 59.0 | 7.8 | 13.8 | 54.4 | 23.0 | 10.0 |
| Standard, Q+H | 16.7 | 48.6 | 40.1 | 5.4 | 9.6 | 40.5 | 17.4 | 43.4 |
| SAC, Q+H | 0.8 | 37.0 | 70.5 | **11.0** | **19.0** | 70.0 | 28.0 | 13.8 |
| **DocName, Q+H** | 0.9 | **36.8** | **73.2** | 10.4 | 18.2 | **71.5** | **28.9** | 14.4 |

### Second-Stage Reranking ($k = 8$ and $R@1$)

| Configuration | Rank.@8 ↓ | R@1 ↑ | R@4 ↑ | R@8 ↑ | α-nDCG@8 ↑ | Den@8 ↑ | LLM Calls / Query |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard (dense) | 37.5 | 17.6 | 39.5 | 49.5 | 41.8 | 11.1 | — |
| Standard + `bge-reranker-v2-m3` | 43.5 | 13.9 | 32.8 | 41.6 | 34.4 | 9.4 | — |
| Standard + Setwise (`Qwen2.5-32B`, top 8) | 35.1 | 23.8 | 40.6 | 48.2 | 44.6 | 10.8 | 23.5 |
| DocName, Q+H (first stage) | 24.2 | 41.0 | 73.2 | 84.3 | 76.2 | 16.4 | — |
| DocName, Q+H + `bge-reranker-v2-m3` | 33.8 | 28.9 | 57.7 | 70.4 | 60.1 | 14.3 | — |
| **DocName, Q+H + Setwise (`Qwen2.5-32B`, top 8)** | **18.4** | **55.4** | **78.8** | **86.1** | **85.3** | **17.9** | 23.9 |

**Takeaways in brief:**
- **Document context solves candidate generation, not ranking:** Prepending the document name cuts candidate-generation misses from **18.0% → 0.6%** (matching SAC's 0.7% at zero LLM indexing cost), leaving **ranking misses (42.7%)** as the main remaining bottleneck.
- **Query expansion works once the right document is anchored:** Legal-HyDE (`Q+H`) barely moves Standard retrieval (+0.6 pp `R@4`), but paired with DocName it cuts ranking misses from 42.7% → 36.8% and lifts `R@4` to **73.2%**. Under the oracle-document condition, hypotheses alone (`H`) reach **75.9% `R@4`** vs. 60.8% for `Q`.
- **Generic cross-encoders hurt legal ranking; Setwise LLM reranking helps:** `bge-reranker-v2-m3` degrades both Standard and DocName Q+H, whereas Setwise Heapsort (`Qwen2.5-32B`) lifts `R@1` from **41.0% → 55.4%** and `α-nDCG@8` from **76.2% → 85.3%**.

---

## Disclaimer on Generalizability

These findings should be interpreted within the scope of **LegalBench-RAG** and should not be assumed to transfer automatically to every legal or enterprise RAG setting:

- **Dependence on descriptive filenames and document-scoped queries:** LegalBench-RAG queries are generated from templates that explicitly reference the target contract or policy, and corpus files carry meaningful titles. **DocName** exploits that exact structure: when document-identifying preambles are stripped from queries, DocName `R@4` drops sharply from **69.1% to 11.2%**. In corpora with opaque filenames (e.g., UUIDs or scan numbers) or open-ended queries that do not name a document, prepending raw filenames will not help—structured metadata (parties, agreement type, jurisdiction, date) or LLM-generated summaries (**SAC**) are the safer choice.
- **Collection heterogeneity:** Overall benchmark averages can hide regressions on specific document types. In particular, on **ContractNLI** (short, uniform NDAs), both Legal-HyDE (`Q+H`) and Setwise reranking reduce top-4 gold span retrieval (Setwise lowers ContractNLI top-4 gold spans from 83% to 75%), even while delivering large gains on CUAD, MAUD, and PrivacyQA. Any production deployment should validate interventions per collection rather than relying on an aggregate score.
- **Retrieval-only evaluation:** This work measures evidence retrieval quality (character overlap, span coverage, rank, and DRM) and does not evaluate end-to-end answer generation, faithfulness, or hallucination rates in a downstream LLM.
- **Language, domain, and model specificity:** All experiments cover English-language contracts and privacy policies using a specific embedding backbone (`gemini-embedding-001`), hypothesis generator (`gpt-4o-mini`), and open-weight reranker family (`Qwen2.5`). Behavior may differ on statutory/case-law corpora, non-English documents, or domain-fine-tuned retrievers and rerankers.

---

## Credits & Upstream Attribution

This project builds directly on the open-source **Summary-Augmented Chunking (SAC)** repository:

- **Upstream Codebase:** [DevelopedByMarkus/summary-augmented-chunking](https://github.com/DevelopedByMarkus/summary-augmented-chunking) (MIT License; see [`LICENSE`](LICENSE))  
  Markus Reuter, Tobias Lingenberg, et al. — *Towards Reliable Retrieval in RAG Systems for Large Legal Datasets*, Proceedings of the Natural Legal Language Processing (NLLP) Workshop 2025.

We also gratefully acknowledge the datasets and methods used throughout this thesis:
- **LegalBench-RAG:** Nicholas Pipitone & Ghita Houir Alami (2024), *LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation in the Legal Domain*.
- **CRUX Span-Level Metrics:** Jia-Huei Ju et al. (EMNLP 2025), *CRUX: Context-Aware Retrieval Utility Evaluation*.
- **HyDE & Query2doc:** Luyu Gao et al. (ACL 2023) & Liang Wang et al. (EMNLP 2023).
- **Setwise LLM Reranking:** Shengyao Zhuang et al. (SIGIR 2024), *A Setwise Approach for Effective and Highly Efficient Zero-shot Ranking with Large Language Models*.

---

## Citation & License

If you build upon this thesis work or diagnostic scripts, please cite the thesis alongside the upstream SAC paper:

```bibtex
@mastersthesis{jyothi2026beyond,
  author  = {Deepak Somesh Kumar Jyothi},
  title   = {Beyond Document Mismatch: Diagnosing and Reducing Retrieval Failures in Legal RAG},
  school  = {Leiden Institute of Advanced Computer Science (LIACS), Leiden University},
  year    = {2026}
}
```

This repository is released under the MIT License — see [`LICENSE`](LICENSE) for details.
