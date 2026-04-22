#!/usr/bin/env bash
# tests/unit/hpc/test_pipeline_registry401.sh
#
# Unit tests for registry-401 / OLLAMA_SKIP_PULL handling in hpc/run_pipeline.sh.
#
# What is tested:
#   1. OLLAMA_SKIP_PULL=1 in .env bypasses submit-time `ollama pull` entirely.
#   2. --full mode aborts before sbatch when submit-time pull fails and OLLAMA_SKIP_PULL is not 1.
#   3. OLLAMA_FULL_ALLOW_PULL_FAIL=1 overrides the --full guard and allows sbatch to proceed.
#   4. gpu_log_failure_hint emits the registry-401 hint for 401/UNAUTHORIZED log patterns.
#   5. gpu_log_failure_hint emits the missing-blob hint for "No local Ollama model" log patterns.
#
# Run: bash tests/unit/hpc/test_pipeline_registry401.sh
# Requires: bash 4+, mktemp, grep, cp, chmod
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PIPELINE_SCRIPT="$REPO_ROOT/hpc/run_pipeline.sh"
OLLAMA_SLURM="$REPO_ROOT/hpc/slurm/ollama-serve.slurm"

PASS=0
FAIL=0
declare -a ERRORS=()

_pass() { echo "  PASS: $1"; PASS=$((PASS + 1)); }
_fail() { echo "  FAIL: $1 — $2"; FAIL=$((FAIL + 1)); ERRORS+=("$1: $2"); }

# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------

# Create a minimal fake project directory with the scripts copied in.
_setup_project() {
    local dir="$1"
    mkdir -p "$dir/hpc/slurm" "$dir/tools" "$dir/logs/slurm" "$dir/bin"
    cp "$PIPELINE_SCRIPT" "$dir/hpc/run_pipeline.sh"
    cp "$OLLAMA_SLURM"    "$dir/hpc/slurm/ollama-serve.slurm"
    touch "$dir/hpc/slurm/research-worker.slurm"
    touch "$dir/tools/llm_complete.py"
}

# Mock: curl always succeeds so ensure_ollama_serve_submitter sees the API as already up
# and skips the 90-second daemon-start loop.
_mock_curl_ok() {
    cat > "$1/bin/curl" << 'EOF'
#!/bin/bash
exit 0
EOF
    chmod +x "$1/bin/curl"
}

# Mock: ollama list shows no models; pull exits 1 with a registry-401 error message.
# Writing $dir/ollama_pull_was_called lets tests detect whether pull was attempted.
_mock_ollama_401() {
    local dir="$1"
    cat > "$dir/bin/ollama" << EOF
#!/bin/bash
case "\$1" in
    list)  echo "NAME    ID    SIZE    MODIFIED" ;;
    pull)
        touch "$dir/ollama_pull_was_called"
        echo "pulling manifest"
        echo "Error: pull model manifest: on pull registry responded with code 401: {\"errors\":[{\"code\":\"UNAUTHORIZED\",\"message\":\"unauthorized\"}]}"
        exit 1
        ;;
    serve) sleep 600 ;;
    *)     exit 0 ;;
esac
EOF
    chmod +x "$dir/bin/ollama"
}

# Mock: ollama that records pull calls but never actually pulls (for SKIP_PULL tests).
_mock_ollama_track() {
    local dir="$1"
    cat > "$dir/bin/ollama" << EOF
#!/bin/bash
case "\$1" in
    list)  echo "NAME    ID    SIZE    MODIFIED" ;;
    pull)
        touch "$dir/ollama_pull_was_called"
        echo "Error: pull model manifest: registry responded with code 401"
        exit 1
        ;;
    serve) sleep 600 ;;
    *)     exit 0 ;;
esac
EOF
    chmod +x "$dir/bin/ollama"
}

# Mock: sbatch echoes a fake job ID and records it was called.
_mock_sbatch() {
    local dir="$1"
    cat > "$dir/bin/sbatch" << EOF
#!/bin/bash
touch "$dir/sbatch_was_called"
echo "12345"
EOF
    chmod +x "$dir/bin/sbatch"
}

# Mock: sacct immediately returns FAILED so wait_for_endpoint_file exits in the first iteration
# without sleeping (the sleep is after the terminal-state check in the loop).
_mock_sacct_failed() {
    local dir="$1"
    cat > "$dir/bin/sacct" << 'EOF'
#!/bin/bash
echo "FAILED"
EOF
    chmod +x "$dir/bin/sacct"
    # squeue: empty output (job not in queue) so the monitor exits after one cycle.
    cat > "$dir/bin/squeue" << 'EOF'
#!/bin/bash
exit 0
EOF
    chmod +x "$dir/bin/squeue"
}

# ---------------------------------------------------------------------------
# Test 1 — --full mode guard triggers and aborts before sbatch on registry 401
# ---------------------------------------------------------------------------
test_full_mode_guard_triggers_on_registry_401() {
    local name="full-mode guard aborts before sbatch on registry 401"
    local tmpdir
    tmpdir=$(mktemp -d)

    _setup_project "$tmpdir"
    _mock_curl_ok   "$tmpdir"
    _mock_ollama_401 "$tmpdir"
    _mock_sbatch    "$tmpdir"

    cat > "$tmpdir/.env" << 'ENVEOF'
OLLAMA_MODEL=test-model:7b
OLLAMA_SKIP_PULL=0
OLLAMA_AUTO_PULL_LOGIN=1
OLLAMA_AUTO_PULL_LOGIN_STRICT=0
ENVEOF

    local output rc=0
    output=$(PATH="$tmpdir/bin:$PATH" \
        bash "$tmpdir/hpc/run_pipeline.sh" --full --no-tail 2>&1) || rc=$?

    local sbatch_called=0
    [[ -f "$tmpdir/sbatch_was_called" ]] && sbatch_called=1

    rm -rf "$tmpdir"

    if [[ $rc -ne 0 ]] \
        && echo "$output" | grep -q "full mode aborted" \
        && [[ $sbatch_called -eq 0 ]]; then
        _pass "$name"
    else
        _fail "$name" \
            "rc=$rc sbatch_called=$sbatch_called; expected rc!=0, guard message, no sbatch. Output tail: $(echo "$output" | tail -4)"
    fi
}

# ---------------------------------------------------------------------------
# Test 2 — OLLAMA_SKIP_PULL=1 bypasses submit-time pull and proceeds to sbatch
# ---------------------------------------------------------------------------
test_skip_pull_bypasses_submit_time_pull() {
    local name="OLLAMA_SKIP_PULL=1 skips submit-time pull and proceeds to sbatch"
    local tmpdir
    tmpdir=$(mktemp -d)

    _setup_project   "$tmpdir"
    _mock_curl_ok    "$tmpdir"
    _mock_ollama_track "$tmpdir"
    _mock_sbatch     "$tmpdir"
    _mock_sacct_failed "$tmpdir"

    cat > "$tmpdir/.env" << 'ENVEOF'
OLLAMA_MODEL=test-model:7b
OLLAMA_SKIP_PULL=1
OLLAMA_AUTO_PULL_LOGIN=1
ENVEOF

    local output rc=0
    output=$(PATH="$tmpdir/bin:$PATH" \
        bash "$tmpdir/hpc/run_pipeline.sh" --full --no-tail \
             --wait-endpoint-sec 3 --interval 1 2>&1) || rc=$?

    local pull_called=0
    [[ -f "$tmpdir/ollama_pull_was_called" ]] && pull_called=1
    local sbatch_called=0
    [[ -f "$tmpdir/sbatch_was_called" ]] && sbatch_called=1

    rm -rf "$tmpdir"

    if [[ $pull_called -eq 0 ]] && [[ $sbatch_called -eq 1 ]]; then
        _pass "$name"
    else
        _fail "$name" \
            "pull_called=$pull_called (want 0) sbatch_called=$sbatch_called (want 1)"
    fi
}

# ---------------------------------------------------------------------------
# Test 3 — OLLAMA_FULL_ALLOW_PULL_FAIL=1 overrides the --full guard
# ---------------------------------------------------------------------------
test_full_mode_guard_overridden_with_allow_flag() {
    local name="OLLAMA_FULL_ALLOW_PULL_FAIL=1 overrides guard and allows sbatch"
    local tmpdir
    tmpdir=$(mktemp -d)

    _setup_project   "$tmpdir"
    _mock_curl_ok    "$tmpdir"
    _mock_ollama_401 "$tmpdir"
    _mock_sbatch     "$tmpdir"
    _mock_sacct_failed "$tmpdir"

    cat > "$tmpdir/.env" << 'ENVEOF'
OLLAMA_MODEL=test-model:7b
OLLAMA_SKIP_PULL=0
OLLAMA_AUTO_PULL_LOGIN=1
OLLAMA_AUTO_PULL_LOGIN_STRICT=0
OLLAMA_FULL_ALLOW_PULL_FAIL=1
ENVEOF

    local output rc=0
    output=$(PATH="$tmpdir/bin:$PATH" \
        bash "$tmpdir/hpc/run_pipeline.sh" --full --no-tail \
             --wait-endpoint-sec 3 --interval 1 2>&1) || rc=$?

    local sbatch_called=0
    [[ -f "$tmpdir/sbatch_was_called" ]] && sbatch_called=1

    rm -rf "$tmpdir"

    if [[ $sbatch_called -eq 1 ]]; then
        _pass "$name"
    else
        _fail "$name" \
            "sbatch_called=$sbatch_called (want 1) rc=$rc. Output tail: $(echo "$output" | tail -4)"
    fi
}

# ---------------------------------------------------------------------------
# Test 4 — gpu_log_failure_hint: registry-401 pattern triggers staging hint
# ---------------------------------------------------------------------------
test_gpu_log_hint_detects_registry_401_pattern() {
    local name="gpu_log_failure_hint detects registry-401 log pattern"
    local tmpdir
    tmpdir=$(mktemp -d)

    _setup_project "$tmpdir"
    touch "$tmpdir/.env"

    # Fake GPU job .out that mirrors what ollama-serve.slurm writes on a 401 failure.
    mkdir -p "$tmpdir/logs/slurm"
    cat > "$tmpdir/logs/slurm/dialectic-ollama_99999.out" << 'LOGEOF'
[dialectic] Pulling model: test-model:7b
pulling manifest
Error: pull model manifest: on pull registry responded with code 401: {"errors":[{"code":"UNAUTHORIZED","message":"unauthorized"}]}
[dialectic] WARN: ollama pull failed (exit 1). Checking for a local copy of the model...
[dialectic] ERROR: Model not available after failed pull.
LOGEOF

    # Source only function definitions from the copied pipeline script, then call
    # gpu_log_failure_hint directly and capture its log_msg output.
    local hint_output
    hint_output=$(
        # Disable errexit inside the subshell so sourcing does not abort on minor issues.
        set +euo pipefail
        cd "$tmpdir"
        DIALECTIC_TEST_SOURCE_ONLY=1 \
            source "$tmpdir/hpc/run_pipeline.sh" 2>/dev/null || true
        # Override the log file that log_msg writes to.
        OVERVIEW_LOG="$tmpdir/hint_test.log"
        touch "$OVERVIEW_LOG"
        gpu_log_failure_hint "logs/slurm/dialectic-ollama_99999.out" ""
        cat "$OVERVIEW_LOG"
    ) 2>/dev/null || true

    rm -rf "$tmpdir"

    if echo "$hint_output" | grep -qiE '401|SKIP_PULL|stage|registry'; then
        _pass "$name"
    else
        _fail "$name" \
            "Expected hint about 401/SKIP_PULL/staging. Got: $(echo "$hint_output" | head -5)"
    fi
}

# ---------------------------------------------------------------------------
# Test 5 — gpu_log_failure_hint: missing-model pattern triggers blob-pull hint
# ---------------------------------------------------------------------------
test_gpu_log_hint_detects_missing_model_pattern() {
    local name="gpu_log_failure_hint detects missing-model log pattern"
    local tmpdir
    tmpdir=$(mktemp -d)

    _setup_project "$tmpdir"
    touch "$tmpdir/.env"

    mkdir -p "$tmpdir/logs/slurm"
    cat > "$tmpdir/logs/slurm/dialectic-ollama_99998.out" << 'LOGEOF'
[dialectic] OLLAMA_SKIP_PULL=1: skipping ollama pull.
[dialectic] ERROR: No local Ollama model matches OLLAMA_MODEL=test-model:7b.
[dialectic] ollama list is empty or missing this tag (common if OLLAMA_SKIP_PULL=1 before any pull).
LOGEOF

    local hint_output
    hint_output=$(
        set +euo pipefail
        cd "$tmpdir"
        DIALECTIC_TEST_SOURCE_ONLY=1 \
            source "$tmpdir/hpc/run_pipeline.sh" 2>/dev/null || true
        OVERVIEW_LOG="$tmpdir/hint_test.log"
        touch "$OVERVIEW_LOG"
        gpu_log_failure_hint "logs/slurm/dialectic-ollama_99998.out" ""
        cat "$OVERVIEW_LOG"
    ) 2>/dev/null || true

    rm -rf "$tmpdir"

    if echo "$hint_output" | grep -qiE 'pre-pull|ollama pull|blobs|login node|SKIP_PULL'; then
        _pass "$name"
    else
        _fail "$name" \
            "Expected hint about pre-pulling/blobs. Got: $(echo "$hint_output" | head -5)"
    fi
}

# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------
echo ""
echo "========================================================"
echo "  HPC Pipeline — registry-401 / OLLAMA_SKIP_PULL tests"
echo "========================================================"
echo ""

test_full_mode_guard_triggers_on_registry_401
test_skip_pull_bypasses_submit_time_pull
test_full_mode_guard_overridden_with_allow_flag
test_gpu_log_hint_detects_registry_401_pattern
test_gpu_log_hint_detects_missing_model_pattern

echo ""
echo "========================================================"
printf "  Results: %d passed, %d failed\n" "$PASS" "$FAIL"
echo "========================================================"

if [[ $FAIL -gt 0 ]]; then
    echo ""
    echo "  Failed:"
    for err in "${ERRORS[@]}"; do
        echo "    - $err"
    done
    echo ""
    exit 1
fi
echo ""
echo "  All tests passed."
echo ""
