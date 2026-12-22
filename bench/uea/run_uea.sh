#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=uea
#SBATCH --output=uea.out
#SBATCH --error=uea.err

# UEA multivariate classification benchmark (bench/uea): the frozen TS-ICL imputer as a feature extractor + kernel
# ridge (TSICL.classify), on the 26 equal-length UEA datasets.
#
# Before the first run:
#   - environment: uv sync (aeon, a dependency of tsicl, for the datasets and MiniRocket)
#   - .env at the root of the repo: TSICL_PATH (checkpoint with an imputer) and UEA_REPO (data folder)
#   - compute nodes without internet: download the datasets on a login node first
#
#         bash bench/uea/run_uea.sh --prefetch
#
# Memory: the features of a dataset are held in host memory; DuckDuckGeese (1345 channels, ~52 GB) and PEMS-SF (963,
# ~164 GB) would need a lot of it. The script prints an estimate per dataset; above stream_above_gb the kernels are
# built channel by channel instead (one channel's features in memory). max_memory_gb skips, when not streaming.
#
# Resumable: a (dataset, resample) already done is skipped, so the same command restarts where it stopped.

CWD=$(pwd)
SCRIPT='bench/uea'

if [[ "$CWD" =~ .*"$SCRIPT".* ]]; then
    cd ../../
fi

source .venv/bin/activate


# =================================================================
# User Config Section
# =================================================================

# some settings:
num_datasets=null           # number of datasets to run, null -> all 26
resamples=1                 # 1 -> official train / test splits only; 30 -> as the technical report
variants="[last,combined,auto]"
multivariate=cov            # cov -> other channels as covariates (max_cov at most) | ind -> channels read alone
max_cov=24
stream_above_gb=8           # features above this estimate (GB): kernels channel by channel, null -> never
max_memory_gb=null          # without streaming: skip the datasets whose features would need more, null -> no limit
results_name=tsicl          # results in bench/uea/results/<results_name>/
precision=fp32              # fp32 (as UCR) | bf16 | fp16 (GPUs without bf16: V100, T4) | auto (bf16 on GPU, fp32 on CPU)


# =================================================================
# End of User Config Section
# =================================================================


if [ "${1:-}" = "--prefetch" ]; then
    python3 -u bench/uea/tsicl_uea.py "num_datasets=${num_datasets}" "prefetch_only=true"
    exit $?
fi

srun python3 -u bench/uea/tsicl_uea.py      \
    "num_datasets=${num_datasets}"          \
    "resamples=${resamples}"                \
    "variants=${variants}"                  \
    "multivariate=${multivariate}"          \
    "max_cov=${max_cov}"                    \
    "stream_above_gb=${stream_above_gb}"    \
    "max_memory_gb=${max_memory_gb}"        \
    "results_name=${results_name}"          \
    "inference_precision=${precision}"
