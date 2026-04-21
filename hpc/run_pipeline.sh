#!/bin/bash
# =============================================================================
# Dialectic HPC pipeline — submit Ollama GPU job + dependent research worker
#
# Submits:
#   1) hpc/slurm/ollama-serve.slurm   — GPU node runs Ollama, writes llm_endpoint.env
#   2) hpc/slurm/research-worker.slurm — starts after (1) is RUNNING (--dependency=after:)
#
# Usage (from anywhere):
#   bash hpc/run_pipeline.sh
#   bash hpc/run_pipeline.sh --no-tail     # do not follow the overview log
#   bash hpc/run_pipeline.sh --interval 60 # monitor poll interval (seconds)
#
# Prerequisites:
#   - Edit hpc/slurm/*.slurm for your account, partition, GPU type, etc.
#   - Copy .env.example to .env and set OLLAMA_MODEL, DIALECTIC_ENDPOINT_DIR, …
#
# =============================================================================

set -euo pipefail

NO_TAIL=0
CHECK_INTERVAL=30

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-tail) NO_TAIL=1; shift ;;
        --interval)
            CHECK_INTERVAL="${2:?}"
            shift 2
            ;;
        -h|--help)
            grep '^#' "$0" | head -25 | sed 's/^# \{0,1\}//'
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

# ---------------------------------------------------------------------------
# Resolve endpoint file path for monitoring (matches ollama-serve + worker logic)
# ---------------------------------------------------------------------------
resolve_endpoint_path() {
    local ep_dir=""
    if [[ -f "$PROJECT_ROOT/.env" ]]; then
        ep_dir=$(grep -E '^[[:space:]]*DIALECTIC_ENDPOINT_DIR=' "$PROJECT_ROOT/.env" 2>/dev/null | tail -1 | cut -d= -f2- | tr -d '"' | tr -d "'" | xargs || true)
    fi
    if [[ -z "$ep_dir" ]]; then
        ep_dir="$PROJECT_ROOT"
    fi
    echo "${ep_dir}/llm_endpoint.env"
}

ENDPOINT_FILE="$(resolve_endpoint_path)"

# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
log_msg() {
    echo "$1" | tee -a "$OVERVIEW_LOG"
}

log_info() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$OVERVIEW_LOG"
}

cat > "$OVERVIEW_LOG" << EOF
============================================
Dialectic HPC pipeline (Ollama + research worker)
============================================
Start Time: $(date)
Project Root: $PROJECT_ROOT
Overview log: $OVERVIEW_LOG
Expected endpoint file: $ENDPOINT_FILE
Monitor poll interval: ${CHECK_INTERVAL}s
============================================

EOF

log_msg ""
log_info "Initializing pipeline orchestration..."
log_msg ""

REQUIRED=(
    "hpc/slurm/ollama-serve.slurm"
    "hpc/slurm/research-worker.slurm"
    "tools/llm_complete.py"
)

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

# Warn if research-worker still has placeholders
if grep -q 'YOUR_ALLOC\|YOUR_CPU_PARTITION' "$PROJECT_ROOT/hpc/slurm/research-worker.slurm" 2>/dev/null; then
    log_msg "WARNING: hpc/slurm/research-worker.slurm still contains YOUR_ALLOC or YOUR_CPU_PARTITION — edit before the worker can run."
    log_msg ""
fi

# ---------------------------------------------------------------------------
# Submit jobs
# Worker uses --dependency=after:GPU so it starts when the GPU job enters RUNNING
# (not afterok — the GPU job stays up until wall time; afterok would block forever).
# ---------------------------------------------------------------------------
log_info "Submitting Slurm jobs from: $PROJECT_ROOT"

JOB_GPU=$(sbatch --parsable "$PROJECT_ROOT/hpc/slurm/ollama-serve.slurm")
log_info "Submitted Job GPU (Ollama): $JOB_GPU"

JOB_WORKER=$(sbatch --parsable --dependency=after:"$JOB_GPU" "$PROJECT_ROOT/hpc/slurm/research-worker.slurm")
log_info "Submitted Job WORKER (llm_complete): $JOB_WORKER  (depends on after:$JOB_GPU)"

echo "$JOB_GPU $JOB_WORKER" > "$JOB_IDS_FILE"
log_msg ""
log_msg "Job IDs written to: $JOB_IDS_FILE"
log_msg ""

GPU_OUT="logs/slurm/dialectic-ollama_${JOB_GPU}.out"
GPU_ERR="logs/slurm/dialectic-ollama_${JOB_GPU}.err"
WORKER_OUT="${PROJECT_ROOT}/dialectic-worker-${JOB_WORKER}.out"
WORKER_ERR="${PROJECT_ROOT}/dialectic-worker-${JOB_WORKER}.err"

log_msg "============================================"
log_msg "Pipeline submitted"
log_msg "============================================"
log_msg "  $JOB_GPU  — Ollama GPU (dialectic-ollama)"
log_msg "  $JOB_WORKER  — research-worker (after GPU is running)"
log_msg ""
log_msg "Slurm outputs (paths may vary with cluster cwd):"
log_msg "  GPU:    $GPU_OUT"
log_msg "  GPU err:$GPU_ERR"
log_msg "  Worker: $WORKER_OUT (default %x-%j from research-worker.slurm)"
log_msg ""
log_msg "Endpoint file (monitor watches this):"
log_msg "  $ENDPOINT_FILE"
log_msg ""
log_msg "Useful commands:"
log_msg "  squeue -u \$USER"
log_msg "  scontrol show job $JOB_GPU"
log_msg "  tail -f $GPU_OUT"
log_msg "  tail -f $WORKER_OUT"
log_msg "  scancel $JOB_GPU $JOB_WORKER"
log_msg "============================================"
log_msg ""

# =============================================================================
# Embedded background monitor
# =============================================================================
MONITOR_SCRIPT="logs/pipeline_overview/monitor_${TIMESTAMP}.sh"

cat > "$MONITOR_SCRIPT" << MON_EOF
#!/bin/bash
# Auto-generated monitor — do not edit by hand (regenerated each run)

set -u

OVERVIEW_LOG="\$1"
PROJECT_ROOT="\$2"
CHECK_INTERVAL="\$3"
ENDPOINT_FILE="\$4"
shift 4
ALL_JOBS=("\$@")

log_m() {
    echo "[\$(date '+%Y-%m-%d %H:%M:%S')] \$1" >> "\$OVERVIEW_LOG"
}

declare -A JOB_NAMES=(
    [0]="Ollama-GPU"
    [1]="Research-worker"
)

declare -A PREV_STATUS
for j in "\${ALL_JOBS[@]}"; do
    PREV_STATUS[\$j]="INIT"
done

log_m ""
log_m "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log_m "BACKGROUND MONITOR STARTED (interval \${CHECK_INTERVAL}s)"
log_m "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

CYCLE=0
# Exit when no tracked job remains in squeue (GPU may run many hours; worker may finish first)
ACTIVE=1

while [[ \$ACTIVE -gt 0 ]]; do
    CYCLE=\$((CYCLE + 1))
    sleep "\$CHECK_INTERVAL"
    ACTIVE=0

    for i in "\${!ALL_JOBS[@]}"; do
        jid="\${ALL_JOBS[\$i]}"
        name="\${JOB_NAMES[\$i]:-Job\$i}"

        info=\$(squeue -j "\$jid" -h -o "%T|%N|%M" 2>/dev/null || true)
        if [[ -n "\$info" ]]; then
            st=\$(echo "\$info" | cut -d'|' -f1)
            node=\$(echo "\$info" | cut -d'|' -f2)
            time=\$(echo "\$info" | cut -d'|' -f3)
            ACTIVE=\$((ACTIVE + 1))

            if [[ "\${PREV_STATUS[\$jid]}" != "\$st" ]]; then
                log_m "▶ \$name (\$jid): \$st  node=\$node  time=\$time"
                PREV_STATUS[\$jid]="\$st"
            fi
        else
            sacct_out=\$(sacct -j "\$jid" --format=State -n 2>/dev/null | head -1 | tr -d ' ' || echo "")
            if [[ -n "\$sacct_out" ]] && [[ "\${PREV_STATUS[\$jid]}" != "DONE_\$sacct_out" ]]; then
                log_m "■ \$name (\$jid): finished with sacct state: \$sacct_out"
                PREV_STATUS[\$jid]="DONE_\$sacct_out"
            fi
        fi
    done

    # Endpoint file appearance (GPU job wrote it)
    if [[ -f "\$ENDPOINT_FILE" ]] && [[ "\${SEEN_EP:-0}" -eq 0 ]]; then
        log_m "✓ Endpoint file appeared: \$ENDPOINT_FILE"
        SEEN_EP=1
    fi

    # Periodic summary every ~5 min (10 cycles at 30s default)
    if [[ \$CYCLE -gt 0 ]] && [[ \$((CYCLE % 10)) -eq 0 ]]; then
        log_m "━━━ summary [\$(date '+%H:%M:%S')] jobs_in_queue=\$ACTIVE ━━━"
        squeue -u "\$USER" 2>/dev/null | head -20 >> "\$OVERVIEW_LOG" || true
    fi
done

log_m ""
log_m "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log_m "MONITOR: no jobs left in squeue for tracked IDs (verify with sacct)"
log_m "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [[ -f "\$ENDPOINT_FILE" ]]; then
    log_m "Endpoint file: \$(wc -c < "\$ENDPOINT_FILE" 2>/dev/null || echo 0) bytes"
fi
log_m "Monitor loop exit at \$(date)"
MON_EOF

chmod +x "$MONITOR_SCRIPT"

nohup bash "$MONITOR_SCRIPT" \
    "$OVERVIEW_LOG" \
    "$PROJECT_ROOT" \
    "$CHECK_INTERVAL" \
    "$ENDPOINT_FILE" \
    "$JOB_GPU" "$JOB_WORKER" \
    >/dev/null 2>&1 &

MONITOR_PID=$!
echo "$MONITOR_PID" > "$MONITOR_PID_FILE"

log_info "Background monitor PID: $MONITOR_PID (log: $OVERVIEW_LOG)"
log_info "Monitor script: $MONITOR_SCRIPT"
log_info "Stop monitor: kill $MONITOR_PID"
log_msg ""

if [[ "$NO_TAIL" -eq 1 ]]; then
    log_msg "Skipping tail ( --no-tail ). Watch: tail -f $OVERVIEW_LOG"
    exit 0
fi

log_msg "Following overview log (Ctrl+C stops tail only; monitor keeps running)."
log_msg ""
sleep 1
tail -f "$OVERVIEW_LOG"
