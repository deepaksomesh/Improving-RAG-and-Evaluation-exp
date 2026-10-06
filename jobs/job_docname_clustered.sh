#!/bin/bash
#SBATCH --job-name=legalbench_crossencoder
#SBATCH --output=/home/s4587243/Improving-RAG-and-Evaluation-exp/logs/legalbench_docname_clustered_centroid_%j.out
#SBATCH --error=/home/s4587243/Improving-RAG-and-Evaluation-exp/logs/legalbench_docname_clustered_centroid_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=40G
#SBATCH --time=32:00:00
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

# Activate your legal_rag environment
conda activate legal_rag
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# ==========================================
# 1. Setup API Credentials (Still needed for SAC summaries & Legal-HyDE)
# ==========================================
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
# 2. Run the Benchmark Script
# ==========================================
export PYTHONPATH="src"

echo "Running legalbenchrag benchmark ablations with just document clustered centroid approach..."
python benchmarks/legalbenchrag/run_decomposition_docname_clustered_centroid.py \
    --retrieval-configs configs/standard_rag.json \
    --cache-name docname_clustered_centroid

echo "Job finished: $(date)"
