#!/usr/bin/env bash
# The external deterministic suite against a running `infernix-serve`:
# lm-evaluation-harness's verifiable tasks (no LLM judge) with greedy decoding, and optionally the
# Berkeley Function Calling Leaderboard's AST-scored categories.
#
# The server must run with --reproducible --no-prefix-reuse: the reproducible route fixes the
# computation, and disabling the prefix cache keeps a second identical request on the same path
# (a cache hit reuses quantized K/V and shifts the bits near an argmax tie). The
# requests are greedy (--gen_kwargs temperature=0.0). The suite runs every task twice and compares
# the sampled responses byte-for-byte: a difference means the run was not deterministic (or the
# server was restarted between the runs).
#
# Usage:  ./bench/run_external_suite.sh [out-dir] [--tasks ifeval,gsm8k] [--limit N] [--full] [--with-bfcl]
# Env:    LM_EVAL              the lm_eval binary (default /tmp/lm-eval-venv/bin/lm_eval)
#         INFERNIX_SERVER_URL  the listening server (default http://127.0.0.1:8080)
#         INFERNIX_SERVER_MODEL the served model id (default Qwen4ExpForCausalLM)
#         BFCL_PROJECT_ROOT, LOCAL_SERVER_ENDPOINT, LOCAL_SERVER_PORT for the BFCL arm
#         INFERNIX_SERVER_RESTART_CMD  the shell command that restarts the server; the script runs
#                                      it between the two runs so both start from a cold prefix cache
#
# Installing the harness:  python3 -m venv /tmp/lm-eval-venv
#                          /tmp/lm-eval-venv/bin/pip install "lm_eval[api,ifeval]"
# The BFCL:                /tmp/lm-eval-venv/bin/pip install bfcl-eval
set -u
cd "$(dirname "$0")/.." || exit 1

OUT=${1:-/tmp/external_suite}
[ $# -gt 0 ] && shift
TASKS="ifeval,gsm8k"
LIMIT=""
FULL=0
WITH_BFCL=0
while [ $# -gt 0 ]; do
    case "$1" in
        --tasks) TASKS="$2"; shift 2 ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --full) FULL=1; LIMIT=""; shift ;;
        --with-bfcl) WITH_BFCL=1; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[ "$FULL" = 1 ] || { [ -n "$LIMIT" ] || LIMIT=10; }

LM_EVAL=${LM_EVAL:-/tmp/lm-eval-venv/bin/lm_eval}
URL=${INFERNIX_SERVER_URL:-http://127.0.0.1:8080}
MODEL=${INFERNIX_SERVER_MODEL:-Qwen4ExpForCausalLM}
URL=${URL%/}
mkdir -p "$OUT"
rm -rf "$OUT"/run1 "$OUT"/run2

if [ ! -x "$LM_EVAL" ]; then
    echo "lm_eval not found at $LM_EVAL (see this script's header for the install)" >&2
    exit 2
fi
if ! curl -sf "$URL/health" >/dev/null; then
    echo "no infernix-serve at $URL (start it with --reproducible --no-prefix-reuse)" >&2
    exit 2
fi

common=( --model local-chat-completions
         --model_args "model=$MODEL,base_url=$URL/v1/chat/completions,num_concurrent=1"
         --tasks "$TASKS" --apply_chat_template --seed 0
         --gen_kwargs "temperature=0.0" --log_samples )
[ -n "$LIMIT" ] && common+=( --limit "$LIMIT" )

echo "=== lm-evaluation-harness ($TASKS, greedy, --reproducible server) ==="
for run in 1 2; do
    if [ "$run" = 2 ] && [ -n "${INFERNIX_SERVER_RESTART_CMD:-}" ]; then
        echo "restarting the server for the second run"
        eval "$INFERNIX_SERVER_RESTART_CMD"
        for _ in $(seq 1 180); do curl -sf "$URL/health" >/dev/null && break; sleep 1; done
    fi
    "$LM_EVAL" "${common[@]}" --output_path "$OUT/run$run" 2>&1 | tail -12
done
# The sampled responses must be byte-identical between the two runs; the filename carries the
# timestamp, so compare the payload, not the name.
python3 - "$OUT" <<'PY'
import glob, json, sys
out = sys.argv[1]
def resps(run):
    rows = []
    for path in sorted(glob.glob(f"{out}/run{run}/**/*.jsonl", recursive=True)):
        with open(path) as handle:
            for line in handle:
                sample = json.loads(line)
                rows.append(sample.get("resps"))
    return rows
a, b = resps(1), resps(2)
if a and a == b:
    print(f"determinism: OK ({len(a)} sampled prompts identical across the two runs)")
    sys.exit(0)
print(f"determinism: DIFF (run1 {len(a)} prompts, run2 {len(b)})", file=sys.stderr)
sys.exit(1)
PY
STATUS=$?

if [ "$WITH_BFCL" = 1 ]; then
    echo "=== Berkeley Function Calling Leaderboard (AST-scored) ==="
    BFCL=${BFCL:-/tmp/lm-eval-venv/bin/bfcl}
    if [ ! -x "$BFCL" ]; then
        echo "bfcl not found at $BFCL; install it with: ${LM_EVAL%/lm_eval}/pip install bfcl-eval" >&2
        STATUS=1
    else
        export BFCL_PROJECT_ROOT="$OUT/bfcl"
        export LOCAL_SERVER_ENDPOINT=${LOCAL_SERVER_ENDPOINT:-127.0.0.1}
        export LOCAL_SERVER_PORT=${LOCAL_SERVER_PORT:-8080}
        mkdir -p "$BFCL_PROJECT_ROOT"
        "$BFCL" generate --model "$MODEL" --test-category simple_python --skip-server-setup
        "$BFCL" evaluate --model "$MODEL" --test-category simple_python
    fi
fi

echo "reports: $OUT/run1/index.html and $OUT/run1/results_*.json"
exit "$STATUS"
