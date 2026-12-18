#!/bin/bash
#SBATCH --job-name=sw7_cascade_high
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# same cascade test, but only the three high-specificity rules may block (Section 9.4): --rules high
# for Prompt Guard 2 and for ProtectAI, on the frozen fresh prompts.
# run from the project folder (the one with src/, scripts/, models/). Needs there: fresh_prompts.csv,
# src/tier1/rules.py, scripts/cascade_ablation.py, tests/test_cascade_ablation.py

cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p results logs
export PYTHONUNBUFFERED=1
export HF_TOKEN="$(cat "$HOME/.hf_token")"   # for Prompt Guard 2

SIF="$(ls -t /ceph/container/pytorch/*.sif | head -1)"
echo "container: $SIF"
date
sha256sum fresh_prompts.csv

singularity exec --nv "$SIF" bash -c '
set -u
pip install --user -q fastapi httpx pydantic sentence-transformers datasets transformers scikit-learn scipy joblib langdetect pandas 2>&1 | tail -3

echo "--- check: unit tests of the cascade script"
python -m unittest tests.test_cascade_ablation 2>&1 | tail -4

echo "--- check: tier 1 model loads"
if ! python -c "from src.tier1.char_svm import CharSvmTier1; CharSvmTier1.load(\"models/tier1_char_svm_more_data.joblib\")"; then
  echo "the saved tier 1 model does not load here, training it again (about a minute)"
  python -m src.tier1.train --more-data
fi

echo "--- cascade test: both guards, five setups"
python -m scripts.cascade_ablation --fresh fresh_prompts.csv --guards prompt-guard-2 protectai --device cuda --rules high --out results/cascade_high 2>&1 | tee results/cascade_high_log.txt
echo "--- finished"
'
date
