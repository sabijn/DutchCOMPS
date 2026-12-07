#!/bin/bash
#SBATCH --job-name=base-eval-100M
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out

export WORKING_DIR="$HOME/DutchCOMPS"
export CODE_TEMP_DIR="/scratch-shared/$USER/DutchCOMPS/$SLURM_JOB_ID"
export HF_HOME="/scratch-shared/sperdijk/hf_cache"
export HF_TOKEN_PATH="~/.cache/huggingface/token"

# Create temp running dir
mkdir -p "$CODE_TEMP_DIR"
rsync -a --exclude='.git' "$WORKING_DIR/" "$CODE_TEMP_DIR/"

# Switch working dir
cd "$CODE_TEMP_DIR"

module purge
module load 2023
module load Miniconda3/23.5.2-0
source activate babylm2026

# Evaluate babylm models on
torchrun run_babylm2026.py --versions deduped_v30112026 original --trust-remote-code --delete-after
