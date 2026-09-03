import os
import json
import subprocess
import concurrent.futures
from typing import List, Dict, Any

# --- Configuration Space ---
USE_MINI_DATASET = False  # Set to True to do a quick test run on the mini dataset
CHUNK_SIZES = [1000, 1300, 1500, 1800]
RETRIEVAL_TYPES = ["dense", "hybrid", "sparse"]
EMBEDDING_MODELS = [
    {"company": "google", "model": "gemini-embedding-001"},
    {"company": "openai", "model": "text-embedding-3-large"}
]

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(BASE_DIR, "configs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
BENCHMARK_SCRIPT = os.path.join(BASE_DIR, "run_benchmark_standard_ablation.py")

os.makedirs(CONFIGS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def generate_configs() -> List[Dict[str, str]]:
    """Generates configuration files and returns a list of execution specs."""
    execution_specs = []

    for chunk_size in CHUNK_SIZES:
        for retrieval_type in RETRIEVAL_TYPES:
            # Sparse (BM25) does not use an embedding model, so we only need to run it once per chunk size.
            models_to_run = [None] if retrieval_type == "sparse" else EMBEDDING_MODELS

            for emb_model in models_to_run:
                config = {
                    "strategy_type": "hybrid" if retrieval_type == "hybrid" else "baseline",
                    "chunking_strategy": {
                        "strategy_name": "rcts",
                        "chunk_size": chunk_size,
                        "chunk_overlap_ratio": 0.1,
                        "use_cache": True
                    },
                    "embedding_top_k": 128,
                    "rerank_model": None,
                    "rerank_top_k": [1, 2, 4, 8, 16, 32, 64],
                    "token_limit": None
                }

                if retrieval_type == "sparse":
                    config["embedding_model"] = None
                    emb_str = "none"
                    # For purely sparse baseline, we just use a baseline strategy with a null embedding model.
                    # Wait, standard_rag supports BM25 via hybrid with fusion_weight=0.0?
                    # The retriever_factory handles "baseline" with embedding_model=None?
                    # Let's use hybrid config with fusion_weight 0 for pure BM25 if baseline doesn't support it.
                    # Actually, standard RAG `retriever_factory` raises error if Baseline has no embedding_model.
                    # So for purely Sparse (BM25), we MUST use HybridStrategy with fusion_weight = 0.0
                    config["strategy_type"] = "hybrid"
                    config["embedding_model"] = EMBEDDING_MODELS[0] # dummy
                    config["bm25_top_k"] = 128
                    config["fusion_top_k"] = 128
                    config["fusion_weight"] = 0.0 # 100% BM25
                elif retrieval_type == "hybrid":
                    config["embedding_model"] = emb_model
                    config["bm25_top_k"] = 128
                    config["fusion_top_k"] = 128
                    config["fusion_weight"] = 0.5 # 50/50 BM25 + Dense
                    emb_str = emb_model["model"]
                else:
                    # Pure dense
                    config["embedding_model"] = emb_model
                    emb_str = emb_model["model"]

                # Generate unique config name
                config_name = f"ablation_{chunk_size}_{retrieval_type}_{emb_str}.json"
                config_path = os.path.join(CONFIGS_DIR, config_name)
                
                # Generate a unique cache name for this chunk_size + embedding model combo
                # BM25 uses standard chunking, so it doesn't strictly need a separate cache, but we'll isolate it anyway
                cache_name = f"cache_{chunk_size}_{emb_str}"

                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(config, f, indent=2)

                execution_specs.append({
                    "config_path": config_path,
                    "cache_name": cache_name,
                    "name": config_name
                })

    return execution_specs


def run_benchmark(spec: Dict[str, str], use_mini: bool = False) -> str:
    """Executes a single benchmark run."""
    print(f"[STARTING] {spec['name']}")
    
    import sys
    cmd = [
        sys.executable, BENCHMARK_SCRIPT,
        "-rc", spec["config_path"],
        "--results-dir", RESULTS_DIR,
        "--cache-name", spec["cache_name"]
    ]
    if use_mini:
        cmd.append("--use-mini-dataset")

    try:
        # We capture output to avoid terminal spaghetti from 8 concurrent tqdm bars
        repo_root = os.path.dirname(BASE_DIR)
        
        # Set PYTHONPATH so it can find src/sac_rag
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{os.path.join(repo_root, 'src')}{os.pathsep}{env.get('PYTHONPATH', '')}"
        
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=repo_root, env=env)
        print(f"[SUCCESS] {spec['name']} finished successfully.")
        
        # Save the log for this specific run
        log_path = os.path.join(RESULTS_DIR, f"{spec['name']}.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(result.stdout)
            
        return spec['name']
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] {spec['name']} failed with code {e.returncode}")
        log_path = os.path.join(RESULTS_DIR, f"{spec['name']}_error.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(e.stdout + "\n\n" + e.stderr)
        return spec['name']


def main():
    import sys
    
    # Use the hardcoded variable, but also allow overriding via CLI argument
    use_mini = USE_MINI_DATASET or ("--use-mini-dataset" in sys.argv)
    
    if use_mini:
        print("NOTE: Running in MINI DATASET mode.")
        
    print("Generating ablation configurations...")
    specs = generate_configs()
    print(f"Generated {len(specs)} configurations to run.")
    
    # Run concurrently (max 8 workers based on user's 32 cores, to avoid hitting rate limits or memory bounds)
    max_workers = 8
    print(f"Executing {len(specs)} runs with {max_workers} concurrent workers...")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_benchmark, spec, use_mini) for spec in specs]
        
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"A worker encountered an unexpected exception: {e}")
                
    print("All ablation runs completed!")


if __name__ == "__main__":
    main()
