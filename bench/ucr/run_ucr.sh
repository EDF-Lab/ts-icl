#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=ucr
#SBATCH --output=ucr.out
#SBATCH --error=ucr.err

# UCR classification benchmark (bench/ucr): the frozen TS-ICL imputer as a feature extractor + kernel ridge
# (TSICL.classify), on the 112 equal-length UCR datasets (datasets_128.yaml: all 128 univariate).
#
# Before the first run:
#   - environment: uv sync (aeon, a dependency of tsicl, for the datasets and MiniRocket)
#   - .env at the root of the repo: TSICL_PATH (checkpoint with an imputer) and UCR_REPO (data folder)
#   - compute nodes without internet: download the datasets on a login node first
#
#         bash bench/ucr/run_ucr.sh --prefetch
#
# Resumable: a (dataset, resample) already done is skipped, so the same command restarts where it stopped.

CWD=$(pwd)
SCRIPT='bench/ucr'

if [[ "$CWD" =~ .*"$SCRIPT".* ]]; then
    cd ../../
fi

source .venv/bin/activate


# =================================================================
# User Config Section
# =================================================================

# some settings:
datasets_file=datasets.yaml # datasets.yaml (112 equal-length) | datasets_128.yaml (all 128 univariate)
num_datasets=null           # number of datasets to run, null -> all of datasets_file
resamples=1                 # 1 -> official train / test splits only; 30 -> as the technical report
variants="[last,combined,auto]"
results_name=tsicl_v2       # results in bench/ucr/results/<results_name>/
precision=fp32              # fp32 (as the reference results) | bf16 | fp16 (GPUs without bf16: V100, T4) | auto (bf16 on GPU, fp32 on CPU)


# =================================================================
# End of User Config Section
# =================================================================


if [ "${1:-}" = "--prefetch" ]; then
    python3 -u bench/ucr/tsicl_ucr.py "datasets_file=${datasets_file}" "num_datasets=${num_datasets}" "prefetch_only=true"
    exit $?
fi

srun python3 -u bench/ucr/tsicl_ucr.py      \
    "datasets_file=${datasets_file}"        \
    "num_datasets=${num_datasets}"          \
    "resamples=${resamples}"                \
    "variants=${variants}"                  \
    "results_name=${results_name}"          \
    "inference_precision=${precision}"
