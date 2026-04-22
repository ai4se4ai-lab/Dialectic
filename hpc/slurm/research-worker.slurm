#!/bin/bash
# ============================================================
# research-worker.slurm
# CPU Slurm job that sources the endpoint file written by
# ollama-serve.slurm and runs a headless research completion
# task using tools/llm_complete.py.
#
# Usage:
#   # First submit the GPU job and note its JOBID:
#   GPU_JOB=$(sbatch --parsable hpc/slurm/ollama-serve.slurm)
#
#   # Then submit this worker with a dependency so it starts
#   # only after the GPU job is running (not just queued):
#   sbatch --dependency=after:${GPU_JOB} \
#          hpc/slurm/research-worker.slurm
#
# Alternatively, if both jobs are allocated in a single
# multi-node job, export LLM_BASE_URL directly from the batch
# script and skip sourcing the endpoint file.
# ============================================================

# --- Resource directives (CPU only) -------------------------
#SBATCH --job-name=dialectic-worker
#SBATCH --output=logs/slurm/dialectic-worker_%j.out
#SBATCH --error=logs/slurm/dialectic-worker_%j.err
#SBATCH --time=05:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32768M
#SBATCH --mail-type=END,FAIL
# ============================================================

set -euo pipefail

# Prefer SLURM_SUBMIT_DIR because Slurm often executes a copy from /var/spool
# where BASH_SOURCE no longer points to your repository checkout.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]] && [[ -f "${SLURM_SUBMIT_DIR}/tools/llm_complete.py" ]]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
if [[ ! -f "${REPO_ROOT}/tools/llm_complete.py" ]]; then
    echo "[dialectic] ERROR: tools/llm_complete.py not found under REPO_ROOT=${REPO_ROOT}" >&2
    echo "[dialectic] Hint: submit from repo root so SLURM_SUBMIT_DIR points to this checkout." >&2
    exit 1
fi

# --- Load .env from repo root --------------------------------
if [[ -n "${DIALECTIC_ENV_FILE:-}" && -f "$DIALECTIC_ENV_FILE" ]]; then
    set -a; source "$DIALECTIC_ENV_FILE"; set +a
elif [[ -f "$REPO_ROOT/.env" ]]; then
    set -a; source "$REPO_ROOT/.env"; set +a
fi

# --- Source endpoint file written by the GPU job -------------
ENDPOINT_DIR="${DIALECTIC_ENDPOINT_DIR:-${SLURM_SUBMIT_DIR:-.}}"
ENDPOINT_FILE="${ENDPOINT_DIR}/llm_endpoint.env"

if [[ ! -f "$ENDPOINT_FILE" ]]; then
    echo "[dialectic] ERROR: Endpoint file not found: $ENDPOINT_FILE" >&2
    echo "[dialectic] Start the GPU job first with: sbatch hpc/slurm/ollama-serve.slurm" >&2
    exit 1
fi

echo "[dialectic] Sourcing endpoint file: $ENDPOINT_FILE"
# shellcheck disable=SC1090
source "$ENDPOINT_FILE"
echo "[dialectic] LLM_BASE_URL=$LLM_BASE_URL"
echo "[dialectic] LLM_MODEL=$LLM_MODEL"

# --- Optional: wait for the endpoint to be reachable --------
echo "[dialectic] Checking LLM endpoint …"
READY=0
for i in $(seq 1 24); do
    if curl -sf "${LLM_BASE_URL%/v1}/v1/models" >/dev/null 2>&1 || \
       curl -sf "${LLM_BASE_URL}/models" >/dev/null 2>&1; then
        READY=1
        break
    fi
    echo "  … attempt $i/24 not ready, sleeping 10 s"
    sleep 10
done
if [[ $READY -eq 0 ]]; then
    echo "[dialectic] ERROR: LLM endpoint not reachable after 4 minutes." >&2
    exit 1
fi
echo "[dialectic] Endpoint reachable."

# --- Activate Python environment if needed ------------------
# Uncomment and adapt to your virtualenv or conda env:
# source "$REPO_ROOT/.venv/bin/activate"
# module load python/3.11

# --- Run research task via llm_complete.py ------------------
# Edit PROMPT or pass via a file / environment variable.
PROMPT="${DIALECTIC_PROMPT:-Summarise the key contributions of attention mechanisms in transformers in three concise bullet points.}"
OUTPUT_FILE="${DIALECTIC_OUTPUT_FILE:-${SLURM_SUBMIT_DIR}/research_output_${SLURM_JOB_ID}.md}"

echo "[dialectic] Running llm_complete …"
python3 "$REPO_ROOT/tools/llm_complete.py" \
    --prompt "$PROMPT" \
    --output "$OUTPUT_FILE"

echo "[dialectic] Output written to: $OUTPUT_FILE"
