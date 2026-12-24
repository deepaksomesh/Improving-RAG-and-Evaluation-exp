#!/bin/bash
#SBATCH --job-name=legalbench_qwen
#SBATCH --output=/home/s4587243/Improving-RAG-and-Evaluation-exp/logs/legalbench_qwen_doc_hyde_setwise_%j.out
#SBATCH --error=/home/s4587243/Improving-RAG-and-Evaluation-exp/logs/legalbench_qwen_doc_hyde_setwise_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=160:00:00
#SBATCH --partition=gpu-mig-40g
#SBATCH --gres=gpu:4g.40gb:1

echo "========================================"

module purge
module load ALICE/default
module load CUDA/12.4.0
module load Miniconda3/24.7.1-0

# Load conda environment
source /easybuild/software/Miniconda3/24.7.1-0/etc/profile.d/conda.sh

# Change to the correct workspace directory
cd /home/s4587243/Improving-RAG-and-Evaluation-exp

# Make sure you export your API key so embeddings/HyDE still work!
# export OPENAI_API_KEY="sk-your-key-here"

# ==========================================
# 1. Start vLLM server using qwen_env
# ==========================================
conda activate legal_rag
echo "Starting vLLM server in the background..."

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH


# Added --max-model-len 8192 so it doesn't run out of memory from 70 concurrent requests!
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-32B-Instruct-AWQ --max-model-len 8192 --gpu-memory-utilization 0.95 &
VLLM_PID=$!

# ==========================================
# 2. Wait for vLLM server to be fully ready
# ==========================================
echo "Waiting for vLLM server to start on http://localhost:8000/v1 ..."
while ! curl -s http://localhost:8000/v1/models > /dev/null; do
    sleep 5
    # Check if the vLLM process crashed
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "Error: vLLM server failed to start."
        exit 1
    fi
done

mkdir -p credentials
cat <<EOF > credentials/credentials.toml
[ai]
openai_base_url = "https://openrouter.ai/api/v1"
openrouter_base_url = "https://openrouter.ai/api/v1"
openai_api_key = "${MY_SECRET_OPENROUTER_KEY}"
openai_openrouter_api_key = "${MY_SECRET_OPENROUTER_KEY}"
anthropic_api_key = "${MY_SECRET_COHERE}"
cohere_api_key = "${MY_SECRET_OPENROUTER_KEY}"
voyageai_api_key = "${MY_SECRET_COHERE}"

[dropbox]
token = "DROPBOX_TOKEN"
EOF

# ==========================================
# 3. Run the benchmark script using sac_rag
# ==========================================
export PYTHONPATH="src"

echo "Running legalbenchrag benchmark..."
python benchmarks/legalbenchrag/run_benchmark_docname_legal_hyde_crux_setwise.py --retrieval-configs configs/standard_rag.json --cache-name decomp_docname

echo "Job finished: $(date)"

# 4. Clean up the vLLM server process
kill $VLLM_PID
