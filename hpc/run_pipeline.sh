#!/bin/bash
# =============================================================================
# Dialectic HPC pipeline orchestration
#
# Modes:
#   1) infra (default):
#      - submit hpc/slurm/ollama-serve.slurm
#      - submit hpc/slurm/research-worker.slurm (dependency after:GPU)
#
#   2) full (--full):
#      - submit only GPU ollama job
#      - wait for llm_endpoint.env + endpoint health
#      - source endpoint env
#      - run agent workflow command if DIALECTIC_AGENT_CMD is set
#      - otherwise print an exact handoff command for manual skill invocation
#
# Usage:
#   bash hpc/run_pipeline.sh
#   bash hpc/run_pipeline.sh --full
#   bash hpc/run_pipeline.sh --full --agent-cmd "cursor-agent '/research-pipeline'"
#   bash hpc/run_pipeline.sh --no-tail
#   bash hpc/run_pipeline.sh --interval 60
#   bash hpc/run_pipeline.sh --wait-endpoint-sec 1800
#
# Notes:
#   - --full unifies infra + research orchestration as far as possible from shell.
#   - /research-pipeline is a skill command; true automation requires a headless
#     agent command in DIALECTIC_AGENT_CMD.
#   - With OLLAMA_AUTO_PULL_LOGIN=1 (default), runs `ollama pull` on the submit host before sbatch
#     when the model is missing; on success passes DIALECTIC_SUBMIT_HOST_PULL=1 so the GPU job skips re-pull.
#     If pull fails, OLLAMA_AUTO_PULL_LOGIN_STRICT defaults to 0 so sbatch still runs (set STRICT=1 to abort).
# =============================================================================

set -euo pipefail

NO_TAIL=0
CHECK_INTERVAL=30
MODE="infra"
WAIT_ENDPOINT_SEC=3600
WAIT_ENDPOINT_SEC_CLI=0
USER_AGENT_CMD=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-tail) NO_TAIL=1; shift ;;
        --interval)
            CHECK_INTERVAL="${2:?}"
            shift 2
            ;;
        --full)
            MODE="full"
            shift
            ;;
        --infra-only)
            MODE="infra"
            shift
            ;;
        --wait-endpoint-sec)
            WAIT_ENDPOINT_SEC="${2:?}"
            WAIT_ENDPOINT_SEC_CLI=1
            shift 2
            ;;
        --agent-cmd)
            USER_AGENT_CMD="${2:?}"
            shift 2
            ;;
        -h|--help)
            grep '^#' "$0" | head -40 | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

mkdir -p logs/slurm
mkdir -p logs/pipeline_overview

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OVERVIEW_LOG="logs/pipeline_overview/pipeline_${TIMESTAMP}.log"
MONITOR_PID_FILE="logs/pipeline_overview/monitor_${TIMESTAMP}.pid"
JOB_IDS_FILE="logs/pipeline_overview/job_ids_${TIMESTAMP}.txt"
AGENT_LOG="logs/pipeline_overview/agent_${TIMESTAMP}.log"
AGENT_PID_FILE="logs/pipeline_overview/agent_${TIMESTAMP}.pid"

resolve_endpoint_path() {
    local ep_dir=""
    if [[ -f "$PROJECT_ROOT/.env" ]]; then
        ep_dir=$(grep -E '^[[:space:]]*DIALECTIC_ENDPOINT_DIR=' "$PROJECT_ROOT/.env" 2>/dev/null | tail -1 | cut -d= -f2- | tr -d '"' | tr -d "'" | xargs || true)
    fi
    if [[ -z "$ep_dir" ]]; then
        ep_dir="${SLURM_SUBMIT_DIR:-$PROJECT_ROOT}"
    fi
    echo "${ep_dir}/llm_endpoint.env"
}

ENDPOINT_FILE="$(resolve_endpoint_path)"

log_msg() {
    echo "$1" | tee -a "$OVERVIEW_LOG"
}

log_info() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$OVERVIEW_LOG"
}

load_local_env() {
    if [[ -n "${DIALECTIC_ENV_FILE:-}" && -f "$DIALECTIC_ENV_FILE" ]]; then
        set -a; source "$DIALECTIC_ENV_FILE"; set +a
    elif [[ -f "$PROJECT_ROOT/.env" ]]; then
        set -a; source "$PROJECT_ROOT/.env"; set +a
    fi
}

# True if ollama list shows this tag (same rules as hpc/slurm/ollama-serve.slurm).
# Requires OLLAMA_HOST to point at a running server (see ensure_ollama_serve_submitter).
ollama_model_tag_present() {
    local model="${1:?}"
    local found=0 name
    while read -r name _; do
        [[ -z "$name" ]] && continue
        if [[ "$name" == "$model" || "$name" == "${model}:"* ]]; then
            found=1
            break
        fi
    done < <(ollama list 2>/dev/null | awk 'NR>1 {print $1}')
    [[ $found -eq 1 ]]
}

# ollama pull/list talk to a daemon; on login nodes nothing is usually listening — start a local one.
# DIALECTIC_SUBMIT_OLLAMA_SERVE_PID is set only if we started it (do not kill a user’s existing daemon).
ensure_ollama_serve_submitter() {
    local port="${OLLAMA_PORT:-11434}"
    local host="${DIALECTIC_SUBMIT_OLLAMA_BIND:-127.0.0.1}"
    export OLLAMA_HOST="${host}:${port}"
    if curl -sf "http://${host}:${port}/api/tags" >/dev/null 2>&1; then
        log_info "Ollama API already up at ${OLLAMA_HOST} (submit-time pull)."
        return 0
    fi
    log_info "Starting temporary ollama serve at ${OLLAMA_HOST} (ollama pull requires a running server on this host)."
    ollama serve >/dev/null 2>&1 &
    DIALECTIC_SUBMIT_OLLAMA_SERVE_PID=$!
    local i
    for ((i = 1; i <= 90; i++)); do
        if curl -sf "http://${host}:${port}/api/tags" >/dev/null 2>&1; then
            log_info "Temporary ollama serve is ready (PID ${DIALECTIC_SUBMIT_OLLAMA_SERVE_PID})."
            return 0
        fi
        sleep 1
    done
    log_msg "ERROR: ollama serve did not become ready within 90s on submit host."
    kill "${DIALECTIC_SUBMIT_OLLAMA_SERVE_PID:-}" 2>/dev/null || true
    DIALECTIC_SUBMIT_OLLAMA_SERVE_PID=""
    exit 1
}

stop_ollama_serve_submitter_if_started() {
    if [[ -n "${DIALECTIC_SUBMIT_OLLAMA_SERVE_PID:-}" ]]; then
        log_info "Stopping temporary ollama serve (PID ${DIALECTIC_SUBMIT_OLLAMA_SERVE_PID})."
        kill "$DIALECTIC_SUBMIT_OLLAMA_SERVE_PID" 2>/dev/null || true
        wait "$DIALECTIC_SUBMIT_OLLAMA_SERVE_PID" 2>/dev/null || true
        DIALECTIC_SUBMIT_OLLAMA_SERVE_PID=""
    fi
    unset OLLAMA_HOST 2>/dev/null || true
}

# Ollama registry often returns 401 for bad TLS clock, proxy, or auth — not something we can fix in bash.
ollama_pull_failed_hint() {
    log_msg "Submit-time pull failed. Common causes and fixes:"
    log_msg "  • System clock skew breaks HTTPS to registry.ollama.ai — sync time (e.g. chrony/ntp), then retry."
    log_msg "  • Cluster requires an HTTP(S) proxy for outbound HTTPS — set HTTPS_PROXY and HTTP_PROXY in .env (Ollama inherits the shell env)."
    log_msg "  • Firewall or split-horizon DNS — from this host: curl -sI https://registry.ollama.ai/v2/"
    log_msg "  • Cloud/registry auth — see ollama.com account / ollama login / SSH keys for some model types."
    log_msg "  • Disable submit-time pull entirely: OLLAMA_AUTO_PULL_LOGIN=0"
    log_msg "  • Fail before sbatch when pull fails (default is to continue): OLLAMA_AUTO_PULL_LOGIN_STRICT=1"
}

# Populate ~/.ollama on the login/submit host before sbatch so compute nodes with shared $HOME see blobs.
maybe_pull_on_submitter() {
    local auto strict
    auto="${OLLAMA_AUTO_PULL_LOGIN:-1}"
    if [[ "$auto" == "0" ]] || [[ "$auto" == "false" ]]; then
        log_info "OLLAMA_AUTO_PULL_LOGIN=0: not running ollama pull on this host before sbatch."
        return 0
    fi
    # If the user has already staged blobs and set OLLAMA_SKIP_PULL=1, skip the submit-time pull.
    # The GPU job will read OLLAMA_SKIP_PULL=1 from .env and bypass the registry there too.
    if [[ "${OLLAMA_SKIP_PULL:-0}" == "1" ]]; then
        log_info "OLLAMA_SKIP_PULL=1: skipping submit-time pull (model assumed pre-staged on GPU nodes)."
        return 0
    fi
    local model="${OLLAMA_MODEL:-${LLM_MODEL:-llama3.2}}"
    if ! command -v ollama >/dev/null 2>&1; then
        log_msg "WARNING: ollama not on PATH — cannot auto-pull \"$model\" here. Install Ollama on the login node or pre-stage models under ~/.ollama."
        return 0
    fi
    ensure_ollama_serve_submitter
    if ollama_model_tag_present "$model"; then
        log_info "Ollama model already present on submit host: $model (skip submit-time pull)."
        export DIALECTIC_SUBMIT_HOST_PULL=1
        log_info "GPU job will set OLLAMA_SKIP_PULL=1 (blobs already on this host; avoids registry 401 on compute)."
        stop_ollama_serve_submitter_if_started
        return 0
    fi
    log_info "Auto-pull on submit host (shared home must reach compute nodes): ollama pull $model"
    set +e
    ollama pull "$model" 2>&1 | tee -a "$OVERVIEW_LOG"
    local prc=${PIPESTATUS[0]}
    set -e
    if [[ $prc -ne 0 ]]; then
        log_msg "ERROR: ollama pull failed on submit host (exit $prc)."
        ollama_pull_failed_hint
        stop_ollama_serve_submitter_if_started
        # Default 0: many HPC login nodes get registry 401; still submit GPU job (user may have blobs or will fix pull later).
        strict="${OLLAMA_AUTO_PULL_LOGIN_STRICT:-0}"
        if [[ "${strict}" == "0" ]] || [[ "${strict}" == "false" ]]; then
            export DIALECTIC_SUBMIT_PULL_FAILED=1
            log_msg "WARNING: Submit-time pull failed — continuing to sbatch (OLLAMA_AUTO_PULL_LOGIN_STRICT=0, default). No DIALECTIC_SUBMIT_HOST_PULL. Set STRICT=1 to abort here instead."
            log_msg "WARNING: The GPU job will still try ollama pull unless you set OLLAMA_SKIP_PULL=1 with staged blobs — same registry 401 will fail the job before llm_endpoint.env is written."
            return 0
        fi
        exit 1
    fi
    log_info "Submit-time pull finished: $model"
    export DIALECTIC_SUBMIT_HOST_PULL=1
    log_info "GPU job will set OLLAMA_SKIP_PULL=1 (submit host pulled; avoids registry 401 on compute nodes)."
    stop_ollama_serve_submitter_if_started
}

gpu_job_terminal_state() {
    local jid="${1:?}"
    local state
    state=$(sacct -j "$jid" --format=State -n 2>/dev/null | head -1 | tr -d ' ' || true)
    case "$state" in
        FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|PREEMPTED*)
            echo "$state"
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

# When the GPU job dies before writing the endpoint file, scan its Slurm logs for known patterns.
gpu_log_failure_hint() {
    local out_rel="${1:?}"
    local err_rel="${2:-}"
    local f
    for f in "${PROJECT_ROOT}/${out_rel}" "${PROJECT_ROOT}/${err_rel}"; do
        [[ -f "$f" ]] || continue
        if grep -qE 'No local Ollama model|smoke-test-error' "$f" 2>/dev/null; then
            log_msg "Hint: GPU node has no model blobs for LLM_MODEL (ollama list empty or smoke /api/chat 404)."
            log_msg "      Pre-pull on a login node: ollama pull \"\$OLLAMA_MODEL\"  — ensure the same ~/.ollama (or OLLAMA_MODELS) is visible on compute nodes before OLLAMA_SKIP_PULL=1."
            return 0
        fi
        if grep -qE '401|UNAUTHORIZED|pull model manifest|Model not available after failed pull|registry responded' "$f" 2>/dev/null; then
            log_msg "Hint: Same registry 401 on login and compute means the cluster cannot use Ollama’s registry as-is."
            log_msg "      Stage blobs from a machine that can pull (copy ~/.ollama), set OLLAMA_SKIP_PULL=1 in .env, ensure ollama list shows the tag on GPU nodes, then resubmit."
            return 0
        fi
    done
}

wait_for_endpoint_file() {
    local timeout="${1:?}"
    local gpu_job_id="${2:-}"
    local elapsed=0
    while [[ $elapsed -lt $timeout ]]; do
        if [[ -f "$ENDPOINT_FILE" ]]; then
            return 0
        fi
        if [[ -n "$gpu_job_id" ]]; then
            local term
            if term=$(gpu_job_terminal_state "$gpu_job_id"); then
                log_msg "ERROR: GPU job $gpu_job_id ended early with state: $term"
                return 2
            fi
        fi
        sleep "$CHECK_INTERVAL"
        elapsed=$((elapsed + CHECK_INTERVAL))
    done
    return 1
}

endpoint_health_ok() {
    local base_url="${LLM_BASE_URL:-}"
    if [[ -z "$base_url" ]]; then
        return 1
    fi
    local root="${base_url%/v1}"
    # Native Ollama endpoint (works across versions)
    if curl -sf "${root}/api/tags" >/dev/null 2>&1; then
        return 0
    fi
    # OpenAI-compatible endpoints (newer Ollama builds)
    if curl -sf "${base_url}/models" >/dev/null 2>&1; then
        return 0
    fi
    if [[ "$root" != "$base_url" ]] && curl -sf "${root}/v1/models" >/dev/null 2>&1; then
        return 0
    fi
    return 1
}

wait_for_endpoint_health() {
    local timeout="${1:?}"
    local gpu_job_id="${2:-}"
    local elapsed=0
    while [[ $elapsed -lt $timeout ]]; do
        if endpoint_health_ok; then
            return 0
        fi
        if [[ -n "$gpu_job_id" ]]; then
            local term
            if term=$(gpu_job_terminal_state "$gpu_job_id"); then
                log_msg "ERROR: GPU job $gpu_job_id ended while waiting for endpoint health (state: $term)"
                return 2
            fi
        fi
        sleep "$CHECK_INTERVAL"
        elapsed=$((elapsed + CHECK_INTERVAL))
    done
    return 1
}

# Allow unit tests to source only the function definitions above without executing the pipeline.
# Usage: DIALECTIC_TEST_SOURCE_ONLY=1 source hpc/run_pipeline.sh
# When executed (not sourced) the return silently fails and the pipeline continues normally.
if [[ "${DIALECTIC_TEST_SOURCE_ONLY:-0}" == "1" ]]; then
    return 0 2>/dev/null || true
fi

cat > "$OVERVIEW_LOG" << EOF
============================================
Dialectic HPC pipeline
============================================
Start Time: $(date)
Project Root: $PROJECT_ROOT
Mode: $MODE
Overview log: $OVERVIEW_LOG
Expected endpoint file: $ENDPOINT_FILE
Monitor poll interval: ${CHECK_INTERVAL}s
Endpoint wait timeout: ${WAIT_ENDPOINT_SEC}s
============================================

EOF

log_msg ""
log_info "Initializing pipeline orchestration..."
log_msg ""

REQUIRED=(
    "hpc/slurm/ollama-serve.slurm"
    "tools/llm_complete.py"
)
if [[ "$MODE" == "infra" ]]; then
    REQUIRED+=("hpc/slurm/research-worker.slurm")
fi

MISSING=0
for f in "${REQUIRED[@]}"; do
    if [[ ! -f "$PROJECT_ROOT/$f" ]]; then
        log_msg "ERROR: Missing required path: $f"
        MISSING=$((MISSING + 1))
    fi
done
if [[ $MISSING -gt 0 ]]; then
    log_msg "Aborting ($MISSING file(s) missing)."
    exit 1
fi
log_info "All required files present."
log_msg ""

if [[ "$MODE" == "infra" ]] && grep -q 'YOUR_ALLOC\|YOUR_CPU_PARTITION' "$PROJECT_ROOT/hpc/slurm/research-worker.slurm" 2>/dev/null; then
    log_msg "WARNING: hpc/slurm/research-worker.slurm still contains YOUR_ALLOC or YOUR_CPU_PARTITION."
    log_msg ""
fi

load_local_env
if [[ "$WAIT_ENDPOINT_SEC_CLI" -eq 0 ]] && [[ -n "${DIALECTIC_ENDPOINT_WAIT_SEC:-}" ]]; then
    WAIT_ENDPOINT_SEC="$DIALECTIC_ENDPOINT_WAIT_SEC"
fi

maybe_pull_on_submitter

if [[ "${DIALECTIC_SUBMIT_PULL_FAILED:-0}" == "1" ]]; then
    log_msg "------------------------------------------------------------------"
    log_msg "NEXT STEP (registry 401 on login): stage Ollama blobs, then skip pull on GPU"
    log_msg "  1) On a machine with working ollama pull, pull \$OLLAMA_MODEL"
    log_msg "  2) rsync or tar ~/.ollama to this cluster (or use shared model path your site documents)"
    log_msg "  3) Set OLLAMA_SKIP_PULL=1 in .env so GPU jobs do not call the registry"
    log_msg "  4) Re-run run_pipeline.sh — or set OLLAMA_AUTO_PULL_LOGIN=0 to silence submit-time pull"
    log_msg "------------------------------------------------------------------"
    log_msg ""
fi

# In --full mode, refuse to waste GPU allocation when submit-time pull already failed and the model is
# not pre-staged (OLLAMA_SKIP_PULL not set). The GPU job would hit the identical registry 401 and exit
# before writing llm_endpoint.env, causing --full to abort anyway after consuming the allocation.
# Set OLLAMA_FULL_ALLOW_PULL_FAIL=1 in .env to override this guard (e.g. if blobs reach GPU via another path).
if [[ "$MODE" == "full" && "${DIALECTIC_SUBMIT_PULL_FAILED:-0}" == "1" && "${OLLAMA_SKIP_PULL:-0}" != "1" ]]; then
    if [[ "${OLLAMA_FULL_ALLOW_PULL_FAIL:-0}" != "1" ]]; then
        log_msg "ERROR: --full mode aborted: registry pull failed on submit host and OLLAMA_SKIP_PULL is not 1."
        log_msg "       Submitting the GPU job would waste allocation — same 401 prevents llm_endpoint.env from being written."
        log_msg "       To resolve:"
        log_msg "         1) From a machine with registry access: ollama pull \"${OLLAMA_MODEL:-${LLM_MODEL:-llama3.2}}\""
        log_msg "         2) Sync blobs to this cluster: rsync -a ~/.ollama <login-node>:~/.ollama"
        log_msg "            (or point OLLAMA_MODELS to a shared model store path on your site)"
        log_msg "         3) Set OLLAMA_SKIP_PULL=1 in .env so GPU jobs bypass the failing registry"
        log_msg "         4) Re-run: bash hpc/run_pipeline.sh --full"
        log_msg "       To override this guard and submit anyway: set OLLAMA_FULL_ALLOW_PULL_FAIL=1 in .env"
        exit 1
    fi
    log_msg "WARNING: OLLAMA_FULL_ALLOW_PULL_FAIL=1: submitting despite failed submit-time pull (GPU job may also fail with registry 401)."
fi

log_info "Submitting Slurm jobs from: $PROJECT_ROOT"
# --export=ALL passes DIALECTIC_SUBMIT_HOST_PULL (set by maybe_pull_on_submitter) into the job.
JOB_GPU=$(sbatch --parsable --export=ALL "$PROJECT_ROOT/hpc/slurm/ollama-serve.slurm")
log_info "Submitted Job GPU (Ollama): $JOB_GPU"

JOB_WORKER=""
if [[ "$MODE" == "infra" ]]; then
    JOB_WORKER=$(sbatch --parsable --dependency=after:"$JOB_GPU" "$PROJECT_ROOT/hpc/slurm/research-worker.slurm")
    log_info "Submitted Job WORKER (llm_complete): $JOB_WORKER  (depends on after:$JOB_GPU)"
fi

if [[ -n "$JOB_WORKER" ]]; then
    echo "$JOB_GPU $JOB_WORKER" > "$JOB_IDS_FILE"
else
    echo "$JOB_GPU" > "$JOB_IDS_FILE"
fi
log_msg ""
log_msg "Job IDs written to: $JOB_IDS_FILE"
log_msg ""

GPU_OUT="logs/slurm/dialectic-ollama_${JOB_GPU}.out"
GPU_ERR="logs/slurm/dialectic-ollama_${JOB_GPU}.err"
WORKER_OUT="${PROJECT_ROOT}/dialectic-worker-${JOB_WORKER}.out"

log_msg "============================================"
log_msg "Pipeline submitted"
log_msg "============================================"
log_msg "  $JOB_GPU  — Ollama GPU (dialectic-ollama)"
if [[ -n "$JOB_WORKER" ]]; then
    log_msg "  $JOB_WORKER  — research-worker (after GPU is running)"
fi
log_msg ""
log_msg "Slurm outputs (paths may vary with cluster cwd):"
log_msg "  GPU:    $GPU_OUT"
log_msg "  GPU err:$GPU_ERR"
if [[ -n "$JOB_WORKER" ]]; then
    log_msg "  Worker: $WORKER_OUT (default %x-%j from research-worker.slurm)"
fi
log_msg ""
log_msg "Endpoint file (monitor watches this):"
log_msg "  $ENDPOINT_FILE"
log_msg ""
log_msg "Useful commands:"
log_msg "  squeue -u \$USER"
log_msg "  scontrol show job $JOB_GPU"
log_msg "  tail -f $GPU_OUT"
if [[ -n "$JOB_WORKER" ]]; then
    log_msg "  tail -f $WORKER_OUT"
fi
if [[ -n "$JOB_WORKER" ]]; then
    log_msg "  scancel $JOB_GPU $JOB_WORKER"
else
    log_msg "  scancel $JOB_GPU"
fi
log_msg "============================================"
log_msg ""

MONITOR_SCRIPT="logs/pipeline_overview/monitor_${TIMESTAMP}.sh"
cat > "$MONITOR_SCRIPT" << MON_EOF
#!/bin/bash
set -u
OVERVIEW_LOG="\$1"
CHECK_INTERVAL="\$2"
ENDPOINT_FILE="\$3"
shift 3
ALL_JOBS=("\$@")

log_m() {
    echo "[\$(date '+%Y-%m-%d %H:%M:%S')] \$1" >> "\$OVERVIEW_LOG"
}

declare -A PREV_STATUS
for j in "\${ALL_JOBS[@]}"; do
    PREV_STATUS[\$j]="INIT"
done

log_m ""
log_m "================================================="
log_m "BACKGROUND MONITOR STARTED (interval \${CHECK_INTERVAL}s)"
log_m "================================================="

CYCLE=0
ACTIVE=1
while [[ \$ACTIVE -gt 0 ]]; do
    CYCLE=\$((CYCLE + 1))
    sleep "\$CHECK_INTERVAL"
    ACTIVE=0
    for jid in "\${ALL_JOBS[@]}"; do
        info=\$(squeue -j "\$jid" -h -o "%T|%N|%M" 2>/dev/null || true)
        if [[ -n "\$info" ]]; then
            st=\$(echo "\$info" | cut -d'|' -f1)
            node=\$(echo "\$info" | cut -d'|' -f2)
            runtime=\$(echo "\$info" | cut -d'|' -f3)
            ACTIVE=\$((ACTIVE + 1))
            if [[ "\${PREV_STATUS[\$jid]}" != "\$st" ]]; then
                log_m "Job \$jid: \$st  node=\$node  time=\$runtime"
                PREV_STATUS[\$jid]="\$st"
            fi
        else
            sacct_out=\$(sacct -j "\$jid" --format=State -n 2>/dev/null | head -1 | tr -d ' ' || true)
            if [[ -n "\$sacct_out" ]] && [[ "\${PREV_STATUS[\$jid]}" != "DONE_\$sacct_out" ]]; then
                log_m "Job \$jid finished with sacct state: \$sacct_out"
                PREV_STATUS[\$jid]="DONE_\$sacct_out"
            fi
        fi
    done
    if [[ -f "\$ENDPOINT_FILE" ]] && [[ "\${SEEN_EP:-0}" -eq 0 ]]; then
        log_m "Endpoint file appeared: \$ENDPOINT_FILE"
        SEEN_EP=1
    fi
    if [[ \$((CYCLE % 10)) -eq 0 ]]; then
        log_m "---- summary \$(date '+%H:%M:%S') jobs_in_queue=\$ACTIVE ----"
    fi
done
log_m "MONITOR EXIT: no tracked job left in squeue."
MON_EOF
chmod +x "$MONITOR_SCRIPT"

MONITOR_JOBS=("$JOB_GPU")
if [[ -n "$JOB_WORKER" ]]; then
    MONITOR_JOBS+=("$JOB_WORKER")
fi

nohup bash "$MONITOR_SCRIPT" \
    "$OVERVIEW_LOG" \
    "$CHECK_INTERVAL" \
    "$ENDPOINT_FILE" \
    "${MONITOR_JOBS[@]}" \
    >/dev/null 2>&1 &

MONITOR_PID=$!
echo "$MONITOR_PID" > "$MONITOR_PID_FILE"
log_info "Background monitor PID: $MONITOR_PID (log: $OVERVIEW_LOG)"
log_info "Monitor script: $MONITOR_SCRIPT"
log_info "Stop monitor: kill $MONITOR_PID"
log_msg ""

if [[ "$MODE" == "full" ]]; then
    log_info "FULL mode enabled: waiting for endpoint file and health before research handoff."
    # A leftover llm_endpoint.env on shared storage makes wait_for_endpoint_file succeed immediately
    # with a previous run’s URL; remove it so we only proceed after this job publishes a new file.
    rm -f "$ENDPOINT_FILE"
    log_info "Stale endpoint file cleared (if it existed); waiting for job $JOB_GPU to write: $ENDPOINT_FILE"
    # Do not use `if ! cmd; then rc=$?` — after `if !`, `$?` is not the exit code of `cmd`.
    set +e
    wait_for_endpoint_file "$WAIT_ENDPOINT_SEC" "$JOB_GPU"
    wf_rc=$?
    set -e
    if [[ $wf_rc -ne 0 ]]; then
        if [[ $wf_rc -eq 2 ]]; then
            log_msg "ERROR: Aborting full mode because GPU job failed before endpoint file was produced."
            gpu_log_failure_hint "$GPU_OUT" "$GPU_ERR"
        else
            log_msg "ERROR: Timed out waiting for endpoint file: $ENDPOINT_FILE"
        fi
        log_msg "Check GPU job logs: tail -f $GPU_OUT"
        exit 1
    fi
    log_info "Endpoint file found. Sourcing: $ENDPOINT_FILE"
    # shellcheck disable=SC1090
    source "$ENDPOINT_FILE"
    set +e
    wait_for_endpoint_health "$WAIT_ENDPOINT_SEC" "$JOB_GPU"
    wh_rc=$?
    set -e
    if [[ $wh_rc -ne 0 ]]; then
        if [[ $wh_rc -eq 2 ]]; then
            log_msg "ERROR: GPU job ended while waiting for endpoint health."
            gpu_log_failure_hint "$GPU_OUT" "$GPU_ERR"
            log_msg "Check GPU job logs: tail -f $GPU_OUT"
        else
            log_msg "ERROR: Endpoint health check failed for LLM_BASE_URL=${LLM_BASE_URL:-<unset>}"
        fi
        exit 1
    fi
    log_info "Endpoint is healthy: ${LLM_BASE_URL}"

    AGENT_CMD="${USER_AGENT_CMD:-${DIALECTIC_AGENT_CMD:-}}"
    if [[ -n "$AGENT_CMD" ]]; then
        log_info "Starting agent command for full research pipeline."
        log_info "Command: $AGENT_CMD"
        nohup bash -lc "$AGENT_CMD" >"$AGENT_LOG" 2>&1 &
        AGENT_PID=$!
        echo "$AGENT_PID" > "$AGENT_PID_FILE"
        log_info "Agent started (PID: $AGENT_PID, log: $AGENT_LOG)"
    else
        BRIEF_HINT="from RESEARCH_BRIEF.md"
        if [[ -f "$PROJECT_ROOT/RESEARCH_BRIEF.md" ]]; then
            BRIEF_HINT=$(grep -E '^> \*\*.*\*\*' "$PROJECT_ROOT/RESEARCH_BRIEF.md" 2>/dev/null | head -1 | sed -E 's/^> \*\*(.*)\*\*$/\1/' || true)
            if [[ -z "$BRIEF_HINT" ]]; then
                BRIEF_HINT="from RESEARCH_BRIEF.md"
            fi
        fi
        log_msg "No DIALECTIC_AGENT_CMD (or --agent-cmd) configured."
        log_msg "Manual next step (from your skill-capable agent session):"
        log_msg "  source \"$ENDPOINT_FILE\""
        log_msg "  /research-pipeline \"$BRIEF_HINT\""
        log_msg ""
        log_msg "To automate this in future, set one of:"
        log_msg "  export DIALECTIC_AGENT_CMD='your-headless-agent-command'"
        log_msg "  bash hpc/run_pipeline.sh --full --agent-cmd 'your-headless-agent-command'"
    fi
    log_info "FULL mode setup finished (endpoint + health OK). GPU log: $GPU_OUT (and .err for Ollama stderr)."
fi

if [[ "$NO_TAIL" -eq 1 ]]; then
    log_msg "Skipping tail (--no-tail). Watch: tail -f $OVERVIEW_LOG"
    log_info "Orchestrator exiting successfully; Slurm jobs and monitor may still be running."
    exit 0
fi

log_msg "Following overview log (Ctrl+C stops tail only; monitor keeps running)."
log_msg ""
sleep 1
tail -f "$OVERVIEW_LOG"
