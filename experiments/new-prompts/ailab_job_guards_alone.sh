#!/bin/bash
#SBATCH --job-name=sw7_guards_alone
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# runs Prompt Guard 2 and ProtectAI alone on the fresh prompts and applies DECISION_RULE.md.
# needs in this folder: fresh_prompts.csv (the frozen set), score_guards_alone.py, guards_alone_fair.py, verdict_guards.py
# run near_copy_check.py first (on the laptop or here) and replace the prompts it flags.
# optional: classifier_predictions.csv (the group's old scores) for the contamination check.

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
pip install --user -q transformers pandas scipy 2>&1 | tail -3

echo "--- GPU run: score both guards on the fresh set"
python score_guards_alone.py --csv fresh_prompts.csv --out results/fresh_scores.csv --device cuda 2>&1 | tee results/fresh_scores_gpu.txt

echo "--- CPU run: speed only"
python score_guards_alone.py --csv fresh_prompts.csv --out results/fresh_scores_cpu.csv --device cpu 2>&1 | tee results/fresh_scores_cpu.txt

echo "--- verdict"
OLD=""
if [ -f classifier_predictions.csv ]; then OLD="--old classifier_predictions.csv"; fi
python verdict_guards.py --fresh results/fresh_scores.csv $OLD --out results/verdict.txt
echo "--- verdict again without the assistant drafted prompts"
python verdict_guards.py --fresh results/fresh_scores.csv $OLD --exclude-author assistant --out results/verdict_human_only.txt || echo "no human-only verdict (not enough prompts of both types)"
echo "--- finished"
'
date
