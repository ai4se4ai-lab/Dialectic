#!/bin/bash
# ============================================================
# ollama-serve.slurm
# GPU Slurm job that starts an Ollama server on a GPU node and
# writes an endpoint discovery file to shared storage so that
# worker/research jobs can connect to it.
#
# Usage (from repo root):
#   cp .env.example .env          # fill in OLLAMA_MODEL etc.
#   sbatch hpc/slurm/ollama-serve.slurm
#
# The job writes  $DIALECTIC_ENDPOINT_DIR/llm_endpoint.env
# (defaults to $SLURM_SUBMIT_DIR/llm_endpoint.env).
# Source that file in your worker job before calling any
# Dialectic tooling:
#   source llm_endpoint.env
#   python tools/llm_complete.py "Summarise this paper …"
# ============================================================

# --- Resource directives (edit for your allocation) ----------
# ============================================================
#
# GPU type is REQUIRED on many clusters: plain --gres=gpu:1 is rejected.
# Replace h100 below with one of the types your site lists in sbatch errors,
# e.g. h100, a100, t4, a5000, mi300a, or a full name like
# nvidia_h100_80gb_hbm3_1g.10gb — match your local documentation exactly.
#
#SBATCH --gres=gpu:h100:1

#SBATCH --job-name=dialectic-ollama
#SBATCH --output=logs/slurm/dialectic-ollama_%j.out
#SBATCH --error=logs/slurm/dialectic-ollama_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --account=def-mbabaei
#SBATCH --mail-type=FAIL,END

set -euo pipefail

# --- Load site modules -----------------------------------------------
module purge
module load apptainer
module load cuda/12.2 2>/dev/null || \
    module load cuda/12.0 2>/dev/null || \
    module load cuda/11.8 2>/dev/null || \
    module load cuda     2>/dev/null || \
    echo "[dialectic] Warning: no CUDA module loaded — GPU may be unavailable"

# --- Load .env from repo root if it exists -------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -n "${DIALECTIC_ENV_FILE:-}" && -f "$DIALECTIC_ENV_FILE" ]]; then
    set -a; source "$DIALECTIC_ENV_FILE"; set +a
    echo "[dialectic] Loaded env from DIALECTIC_ENV_FILE=$DIALECTIC_ENV_FILE"
elif [[ -f "$REPO_ROOT/.env" ]]; then
    set -a; source "$REPO_ROOT/.env"; set +a
    echo "[dialectic] Loaded env from $REPO_ROOT/.env"
fi

# --- Compute-node: Apptainer image + scratch model store ----
# Blobs stored in $SCRATCH persist across jobs without touching $HOME quota.
export OLLAMA_MODELS="${SCRATCH:-$HOME}/ollama_models"
export APPTAINER_CACHEDIR="${SCRATCH:-$HOME}/apptainer_cache"
mkdir -p "$OLLAMA_MODELS" "$APPTAINER_CACHEDIR"

_OLLAMA_IMAGE="docker://ollama/ollama:latest"
_OLLAMA_LOG="${SLURM_SUBMIT_DIR:-$REPO_ROOT}/logs/slurm/dialectic-ollama_${SLURM_JOB_ID:-local}.server.log"
mkdir -p "$(dirname "$_OLLAMA_LOG")"

# Build Apptainer base options: GPU pass-through + bind model store.
# Ollama does not understand MIG UUIDs — unset CUDA_VISIBLE_DEVICES if they appear.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && echo "$CUDA_VISIBLE_DEVICES" | grep -q "MIG-"; then
    echo "[dialectic] CUDA_VISIBLE_DEVICES contains MIG UUIDs — unsetting for Ollama compatibility."
    unset CUDA_VISIBLE_DEVICES
fi
_APT_OPTS="--nv --bind ${OLLAMA_MODELS}:/root/.ollama"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    _APT_OPTS="${_APT_OPTS} --env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
fi

# Stop the Ollama container process when the Slurm job exits.
OLLAMA_PID=""
_ollama_cleanup() {
    if [[ -n "${OLLAMA_PID:-}" ]] && kill -0 "$OLLAMA_PID" 2>/dev/null; then
        echo "[dialectic] Stopping Ollama container process (PID $OLLAMA_PID)..."
        kill "$OLLAMA_PID" 2>/dev/null || true
        wait "$OLLAMA_PID" 2>/dev/null || true
    fi
}
trap _ollama_cleanup EXIT

echo "[dialectic] GPU info:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null \
    || echo "[dialectic]   nvidia-smi unavailable on this node"
echo "[dialectic] OLLAMA_MODELS:   $OLLAMA_MODELS"
echo "[dialectic] Apptainer image: $_OLLAMA_IMAGE"
echo ""

# --- Configuration with defaults ----------------------------
# run_pipeline.sh sets DIALECTIC_SUBMIT_HOST_PULL=1 after a successful (or cached) submit-time pull so we
# do not re-pull on compute (registry 401 is common there). Applied after sourcing .env.
if [[ "${DIALECTIC_SUBMIT_HOST_PULL:-0}" == "1" ]]; then
    OLLAMA_SKIP_PULL=1
    echo "[dialectic] DIALECTIC_SUBMIT_HOST_PULL=1: OLLAMA_SKIP_PULL=1 on GPU (model from submit host)."
fi
OLLAMA_MODEL="${OLLAMA_MODEL:-${LLM_MODEL:-llama3.2}}"
OLLAMA_BIND_HOST="${OLLAMA_HOST:-0.0.0.0}"
OLLAMA_BIND_PORT="${OLLAMA_PORT:-11434}"
ENDPOINT_DIR="${DIALECTIC_ENDPOINT_DIR:-${SLURM_SUBMIT_DIR:-.}}"
ENDPOINT_FILE="${ENDPOINT_DIR}/llm_endpoint.env"

# Remove stale llm_endpoint.env from a previous job so clients wait for this run’s write.
rm -f "$ENDPOINT_FILE"

echo "[dialectic] OLLAMA_MODEL:    $OLLAMA_MODEL"
echo "[dialectic] Bind address:    ${OLLAMA_BIND_HOST}:${OLLAMA_BIND_PORT}"
echo "[dialectic] Endpoint file:   $ENDPOINT_FILE"

# --- Start Ollama server via Apptainer in background --------
export OLLAMA_HOST="${OLLAMA_BIND_HOST}:${OLLAMA_BIND_PORT}"
# shellcheck disable=SC2086
apptainer exec ${_APT_OPTS} \
    --env OLLAMA_HOST="${OLLAMA_HOST}" \
    --env OLLAMA_ORIGINS="*" \
    --env OLLAMA_FLASH_ATTENTION=1 \
    --env OLLAMA_NUM_GPU=99 \
    --env OLLAMA_KEEP_ALIVE="12h" \
    "${_OLLAMA_IMAGE}" ollama serve \
    > "$_OLLAMA_LOG" 2>&1 &
OLLAMA_PID=$!
echo "[dialectic] ollama serve PID=$OLLAMA_PID  log=$_OLLAMA_LOG"

# --- Wait until the API is accepting connections -------------
echo "[dialectic] Waiting for Ollama to become ready …"
READY=0
for i in $(seq 1 60); do
    # Primary health probe: native Ollama endpoint (available across versions)
    if curl -sf "http://127.0.0.1:${OLLAMA_BIND_PORT}/api/tags" >/dev/null 2>&1; then
        READY=1
        break
    fi
    # Fallback probe: OpenAI-compatible endpoint (newer Ollama builds)
    if curl -sf "http://127.0.0.1:${OLLAMA_BIND_PORT}/v1/models" >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 5
done

if [[ $READY -eq 0 ]]; then
    echo "[dialectic] ERROR: Ollama did not become ready within 5 minutes."
    echo "[dialectic] Last 30 lines of server log ($_OLLAMA_LOG):"
    tail -30 "$_OLLAMA_LOG" 2>/dev/null || true
    exit 1
fi
echo "[dialectic] Ollama is ready."

# --- Pull model (optional; compute nodes often cannot reach the public registry) ---
# Set OLLAMA_SKIP_PULL=1 in .env if the model is already under ~/.ollama or shared cache.
if [[ "${OLLAMA_SKIP_PULL:-0}" == "1" ]]; then
    echo "[dialectic] OLLAMA_SKIP_PULL=1: skipping ollama pull."
else
    echo "[dialectic] Pulling model: $OLLAMA_MODEL"
    set +e
    # Capture pull output (also echo it) so we can detect specific errors such as registry 401.
    # shellcheck disable=SC2086
    PULL_OUTPUT=$(apptainer exec ${_APT_OPTS} "${_OLLAMA_IMAGE}" ollama pull "$OLLAMA_MODEL" 2>&1)
    echo "$PULL_OUTPUT"
    PULL_RC=$?
    set -e
    if [[ $PULL_RC -ne 0 ]]; then
        echo "[dialectic] WARN: ollama pull failed (exit $PULL_RC). Checking for a local copy of the model…"
        found=0
        while read -r name _; do
            [[ -z "$name" ]] && continue
            if [[ "$name" == "$OLLAMA_MODEL" || "$name" == "${OLLAMA_MODEL}:"* ]]; then
                found=1
                break
            fi
        # shellcheck disable=SC2086
        done < <(apptainer exec ${_APT_OPTS} "${_OLLAMA_IMAGE}" ollama list 2>/dev/null | awk 'NR>1 {print $1}')
        if [[ $found -eq 1 ]]; then
            echo "[dialectic] Model is present locally; continuing."
        else
            echo "[dialectic] ERROR: Model not available after failed pull."
            if echo "${PULL_OUTPUT:-}" | grep -qiE '401|UNAUTHORIZED'; then
                echo "[dialectic] Registry returned HTTP 401 — this node cannot authenticate to registry.ollama.ai."
                echo "[dialectic] Action: stage model blobs from a machine with registry access, then set OLLAMA_SKIP_PULL=1."
                echo "[dialectic]   1) On a machine with internet: ollama pull $OLLAMA_MODEL"
                echo "[dialectic]   2) Sync blobs: rsync -a ~/.ollama \$USER@<login-node>:~/.ollama"
                echo "[dialectic]      (or set OLLAMA_MODELS to a shared model store your site provides)"
                echo "[dialectic]   3) Set OLLAMA_SKIP_PULL=1 in .env, then resubmit."
                echo "[dialectic]   run_pipeline.sh --full will also abort early (before wasting GPU time)"
                echo "[dialectic]   once OLLAMA_SKIP_PULL=1 is set and blobs are in place."
            else
                echo "[dialectic] Typical causes: registry 401 (no outbound auth), firewall, or offline nodes."
                echo "[dialectic] Fix: pre-pull on a login node with internet, sync ~/.ollama (or set OLLAMA_MODEL to an existing tag), or set OLLAMA_SKIP_PULL=1 when the model is already cached."
                echo "[dialectic] Slurm: full Ollama stderr is also in dialectic-ollama_<jobid>.err — check both .out and .err if unsure."
            fi
            kill "$OLLAMA_PID" 2>/dev/null || true
            exit 1
        fi
    else
        echo "[dialectic] Model ready."
    fi
fi

# --- Ensure a local model exists (required when OLLAMA_SKIP_PULL=1 with an empty store) ---
found=0
while read -r name _; do
    [[ -z "$name" ]] && continue
    if [[ "$name" == "$OLLAMA_MODEL" || "$name" == "${OLLAMA_MODEL}:"* ]]; then
        found=1
        break
    fi
# shellcheck disable=SC2086
done < <(apptainer exec ${_APT_OPTS} "${_OLLAMA_IMAGE}" ollama list 2>/dev/null | awk 'NR>1 {print $1}')
if [[ $found -eq 0 ]]; then
    echo "[dialectic] ERROR: No local Ollama model matches OLLAMA_MODEL=$OLLAMA_MODEL."
    echo "[dialectic] ollama list is empty or missing this tag (common if OLLAMA_SKIP_PULL=1 before any pull)."
    echo "[dialectic] Fix: set OLLAMA_SKIP_PULL=0 and resubmit so the compute node pulls into \$SCRATCH/ollama_models."
    # shellcheck disable=SC2086
    apptainer exec ${_APT_OPTS} "${_OLLAMA_IMAGE}" ollama list 2>/dev/null || true
    exit 1
fi
echo "[dialectic] Local model present for tag: $OLLAMA_MODEL"

# --- Smoke test (before publishing endpoint — avoids clients seeing a half-ready server) ---
# Use native /api/chat for compatibility with both old/new Ollama releases.
SMOKE=$(python3 - <<'PYEOF'
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(".")), ""))
# Use stdlib urllib to avoid needing httpx on the GPU node at this point
import urllib.request, urllib.error
url = f"http://127.0.0.1:{os.environ.get('OLLAMA_BIND_PORT','11434')}/api/chat"
payload = json.dumps({
    "model": os.environ["OLLAMA_MODEL"],
    "messages": [{"role": "user", "content": "Reply with OK only."}],
    "stream": False
}).encode()
req = urllib.request.Request(url, data=payload,
                              headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
        print(data["message"]["content"].strip())
except Exception as e:
    print(f"smoke-test-error: {e}", file=sys.stderr)
    if "404" in str(e):
        print("smoke-test-hint: model missing or wrong tag — run ollama pull on a login node first", file=sys.stderr)
    sys.exit(1)
PYEOF
)
echo "[dialectic] Smoke test response: $SMOKE"

# --- Write endpoint discovery file (only after smoke passes) --------------------------
GPU_HOST="$(hostname -f)"
mkdir -p "$ENDPOINT_DIR"
cat > "$ENDPOINT_FILE" <<EOF
# Generated by ollama-serve.slurm on $(date -u +"%Y-%m-%dT%H:%M:%SZ")
# Job: ${SLURM_JOB_NAME:-unknown} / ${SLURM_JOB_ID:-unknown}
# GPU node: ${GPU_HOST}
export LLM_BASE_URL="http://${GPU_HOST}:${OLLAMA_BIND_PORT}/v1"
export LLM_MODEL="${OLLAMA_MODEL}"
export LLM_INSECURE_NO_AUTH="1"
export LLM_FALLBACK_MODEL="${OLLAMA_MODEL}"
EOF
echo "[dialectic] Endpoint file written: $ENDPOINT_FILE"
echo "[dialectic] LLM_BASE_URL=http://${GPU_HOST}:${OLLAMA_BIND_PORT}/v1"

# --- Keep the job alive until wall-clock limit ---------------
echo "[dialectic] Server running. Waiting for job time limit …"
echo "[dialectic] Worker jobs can now source: $ENDPOINT_FILE"
wait "$OLLAMA_PID"
