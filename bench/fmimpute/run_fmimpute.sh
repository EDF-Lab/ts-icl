#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --job-name=fmimpute
#SBATCH --output=fmimpute.out
#SBATCH --error=fmimpute.err

CWD=$(pwd)
SCRIPT='bench/fmimpute'

if [[ "$CWD" =~ .*"$SCRIPT".* ]]; then
    cd ../../
fi

source .venv/bin/activate


# =================================================================
# User Config Section 
# =================================================================

# choose which bench to run:
run_univariate=true         # standard univariate benchmark
run_covar=true              # with covariates benchmark

# some settings:
context_len=auto            # max lookback length: auto -> the checkpoint's maximum, or an int
inference=fast              # fast (bf16 on GPU, fp32 on CPU, token budget) | legacy (fp32, batches of batch_size windows)
token_budget=default        # default -> the preset's | auto | <int> tokens per batch | null
num_tasks=null              # number of tasks to run, null -> all
batch_size=16               # batch size
make_plots=false            # whether to plot some forecasts
nb_plots=3                  # how many plots
overwrite=false             # false -> skip the (task, setting) already done (resume); true -> recompute them


# =================================================================
# End of User Config Section 
# =================================================================


# =================================================================
# Run inference scripts
# =================================================================

# runs one inference script and reports how it ended: run <name> <script> <options...>
failed=()
run() {
    local name=$1; shift
    echo -e "\n[$(date '+%F %T')] ===== $name: $*"
    if srun python3 -u "$@"; then
        echo "[$(date '+%F %T')] ===== $name done"
    else
        echo "[$(date '+%F %T')] ===== $name FAILED (see the log), next run"
        failed+=("$name")
    fi
}

# token budget: only passed when set, so that the preset's applies by default
token_budget_arg=""
[ "$token_budget" != default ] && token_budget_arg="++token_budget=${token_budget}"

runs=()
[ $run_univariate = true ] && runs+=("univariate")
[ $run_covar = true ] && runs+=("covar-none covar-sparse covar")
echo "[$(date '+%F %T')] job ${SLURM_JOB_ID:-local}: ${runs[*]}"

# univariate benchmark
if [ $run_univariate = true ]; then

    run univariate bench/fmimpute/tsicl_univar.py     \
        "context_length=${context_len}"               \
        "++inference=${inference}"                    \
        ${token_budget_arg}                           \
        "num_tasks=${num_tasks}"                      \
        "batch_size=${batch_size}"                    \
        "++make_plots=${make_plots}"                  \
        "++nb_plots=${nb_plots}"                      \
        "++overwrite=${overwrite}"

fi

# =================================================================

# covariate benchmark
if [ $run_covar = true ]; then

    # run with univariate target and no covariate:
    run covar-none bench/fmimpute/tsicl_covar.py      \
        "context_length=${context_len}"               \
        "++inference=${inference}"                    \
        ${token_budget_arg}                           \
        "num_tasks=${num_tasks}"                      \
        "batch_size=${batch_size}"                    \
        "use_covariates=false"                        \
        "++make_plots=false"                          \
        "++nb_plots=${nb_plots}"                      \
        "++overwrite=${overwrite}"

    # run with sparse covariates:
    run covar-sparse bench/fmimpute/tsicl_covar.py    \
        "context_length=${context_len}"               \
        "++inference=${inference}"                    \
        ${token_budget_arg}                           \
        "num_tasks=${num_tasks}"                      \
        "batch_size=${batch_size}"                    \
        "use_covariates=true"                         \
        "++make_plots=false"                          \
        "++use_sparse_covariates=true"                \
        "++nb_plots=${nb_plots}"                      \
        "++overwrite=${overwrite}"

    # run with covariates:
    run covar bench/fmimpute/tsicl_covar.py           \
        "context_length=${context_len}"               \
        "++inference=${inference}"                    \
        ${token_budget_arg}                           \
        "num_tasks=${num_tasks}"                      \
        "batch_size=${batch_size}"                    \
        "use_covariates=true"                         \
        "++make_plots=${make_plots}"                  \
        "++nb_plots=${nb_plots}"                      \
        "++overwrite=${overwrite}"

fi

# =================================================================

echo -e "\n[$(date '+%F %T')] all runs processed"
if [ ${#failed[@]} -gt 0 ]; then
    echo "failed: ${failed[*]}"
    exit 1
fi
exit 0
