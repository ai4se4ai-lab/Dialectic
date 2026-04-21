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

log_info "Submitting Slurm jobs from: $PROJECT_ROOT"
JOB_GPU=$(sbatch --parsable "$PROJECT_ROOT/hpc/slurm/ollama-serve.slurm")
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
    # Do not use `if ! cmd; then rc=$?` — after `if !`, `$?` is not the exit code of `cmd`.
    set +e
    wait_for_endpoint_file "$WAIT_ENDPOINT_SEC" "$JOB_GPU"
    wf_rc=$?
    set -e
    if [[ $wf_rc -ne 0 ]]; then
        if [[ $wf_rc -eq 2 ]]; then
            log_msg "ERROR: Aborting full mode because GPU job failed before endpoint file was produced."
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
