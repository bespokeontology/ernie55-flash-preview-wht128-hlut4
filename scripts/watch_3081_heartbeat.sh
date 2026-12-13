#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Heartbeat-resetting :3081 DeepSeek Web Harness RPC driver & watcher (Zero Python)
# Resets the idle timer on every event/byte/heartbeat advance; never enforces a short fixed wall-clock cutoff.

set -euo pipefail

HARNESS_URL="${HARNESS_URL:-http://127.0.0.1:3081}"
SESSION_ROOT="${SESSION_ROOT:-${DSH_SESSION_ROOT:-./sessions}}"
IDLE_TIMEOUT_SEC="${IDLE_TIMEOUT_SEC:-900}"

cmd="${1:-}"
shift || true

case "$cmd" in
  create)
    CWD="${1:-$PWD}"
    TITLE="${2:-Stage 15 Kolmogorov-Dumitrescu Co-Engineering (v1.9.5)}"
    PROVIDER="${3:-ernie-5.5-flash-preview-hlut4-1m}"
    MODEL="${4:-ERNIE-5.5-Flash-Preview-WHT128-HLUT4}"
    RPC_ID="s15-create-$(date +%s)-$$"
    RESP=$(curl -sf -X POST "${HARNESS_URL}/api/session.create" \
      -H "Content-Type: application/json" \
      -d "$(jq -nc --arg rpc "$RPC_ID" --arg cwd "$CWD" '{type:"client-request",rpcId:$rpc,method:"session.create",payload:{cwd:$cwd,agentPreset:"standard"}}')")
    SID=$(echo "$RESP" | jq -r '.result.value.sessionId // empty')
    if [[ -z "$SID" ]]; then
      echo "ERROR: session.create failed: $RESP" >&2
      exit 1
    fi
    curl -sf -X POST "${HARNESS_URL}/api/session.selectModel" \
      -H "Content-Type: application/json" \
      -d "$(jq -nc --arg rpc "s15-model-$$" --arg sid "$SID" --arg prov "$PROVIDER" --arg mod "$MODEL" \
        '{type:"client-request",rpcId:$rpc,method:"session.selectModel",payload:{sessionId:$sid,provider:$prov,model:$mod,reasoningEffort:"high"}}')" >/dev/null
    curl -sf -X POST "${HARNESS_URL}/api/session.rename" \
      -H "Content-Type: application/json" \
      -d "$(jq -nc --arg rpc "s15-ren-$$" --arg sid "$SID" --arg title "$TITLE" \
        '{type:"client-request",rpcId:$rpc,method:"session.rename",payload:{sessionId:$sid,title:$title}}')" >/dev/null 2>&1 || true
    echo "$SID"
    ;;

  send-and-wait)
    SID="${1:?session_id required}"
    PROMPT_FILE="${2:?prompt_file required}"
    ZSTD_PATH="${SESSION_ROOT}/${SID}/session.jsonl.zstd"
    RAW_PATH="${SESSION_ROOT}/${SID}/session.jsonl"

    count_turns_and_lines() {
      if [[ -f "$ZSTD_PATH" ]]; then
        zstdcat -q "$ZSTD_PATH" 2>/dev/null | awk '
          BEGIN { lines=0; ends=0; comp=0; rchunks=0 }
          {
            lines++
            if (index($0, "\"type\":\"turn/end\"") > 0 || index($0, "\"type\": \"turn/end\"") > 0) ends++
            if (index($0, "\"type\":\"session/compact\"") > 0 || index($0, "\"compaction\"") > 0) comp++
            if (index($0, "thinking") > 0 || index($0, "reasoning") > 0) rchunks++
          }
          END { printf "%d %d %d %d\n", lines, ends, comp, rchunks }
        '
      elif [[ -f "$RAW_PATH" ]]; then
        awk '
          BEGIN { lines=0; ends=0; comp=0; rchunks=0 }
          {
            lines++
            if (index($0, "\"type\":\"turn/end\"") > 0 || index($0, "\"type\": \"turn/end\"") > 0) ends++
            if (index($0, "\"type\":\"session/compact\"") > 0 || index($0, "\"compaction\"") > 0) comp++
            if (index($0, "thinking") > 0 || index($0, "reasoning") > 0) rchunks++
          }
          END { printf "%d %d %d %d\n", lines, ends, comp, rchunks }
        ' "$RAW_PATH"
      else
        echo "0 0 0 0"
      fi
    }

    read -r PRE_LINES PRE_ENDS PRE_COMP PRE_R <<< "$(count_turns_and_lines)"
    TARGET_ENDS=$((PRE_ENDS + 1))
    echo "[WATCH-3081] sid=${SID} pre_lines=${PRE_LINES} pre_turn_ends=${PRE_ENDS} target_turn_ends=${TARGET_ENDS}"

    PAYLOAD=$(jq -nc --arg rpc "s15-prompt-$(date +%s)-$$" --arg sid "$SID" --rawfile txt "$PROMPT_FILE" \
      '{type:"client-request",rpcId:$rpc,method:"session.prompt",payload:{sessionId:$sid,mode:"queue",content:[{type:"text",text:$txt}]}}')
    RESP=$(curl -sf -X POST "${HARNESS_URL}/api/session.prompt" \
      -H "Content-Type: application/json" \
      -d "$PAYLOAD")
    echo "[WATCH-3081] prompt queued: $(echo "$RESP" | jq -c '{ok:(.result!=null),error:.error}')"

    LAST_ACTIVITY=$(date +%s)
    LAST_LINES="$PRE_LINES"
    START_TS="$LAST_ACTIVITY"

    while true; do
      sleep 5
      read -r CUR_LINES CUR_ENDS CUR_COMP CUR_R <<< "$(count_turns_and_lines)"
      NOW=$(date +%s)
      if (( CUR_LINES > LAST_LINES )); then
        LAST_ACTIVITY="$NOW"
        LAST_LINES="$CUR_LINES"
        echo "[WATCH-3081] +$((NOW - START_TS))s heartbeat: lines=${CUR_LINES} turn_ends=${CUR_ENDS}/${TARGET_ENDS} compactions=${CUR_COMP} reasoning_events=${CUR_R}"
      fi
      if (( CUR_ENDS >= TARGET_ENDS )); then
        echo "[WATCH-3081] TURN COMPLETE in $((NOW - START_TS))s | lines=${CUR_LINES} turn_ends=${CUR_ENDS} compactions=${CUR_COMP} reasoning_events=${CUR_R}"
        exit 0
      fi
      # Also reset idle timer if :8052 is actively serving a prefill/decode request (metrics check)
      if (( NOW - LAST_ACTIVITY >= 30 )); then
        if curl -sf --max-time 2 http://127.0.0.1:8052/v1/metrics >/dev/null 2>&1; then
          true
        else
          # :8052 busy in single-thread infer_mtx -> actively computing prefill/decode; treat as alive
          LAST_ACTIVITY="$NOW"
          echo "[WATCH-3081] +$((NOW - START_TS))s :8052 active prefill/decode heartbeat (idle timer reset)"
        fi
      fi
      if (( NOW - LAST_ACTIVITY >= IDLE_TIMEOUT_SEC )); then
        echo "[WATCH-3081] ERROR: idle timeout (${IDLE_TIMEOUT_SEC}s without progress)" >&2
        exit 2
      fi
    done
    ;;

  export-jsonl)
    SID="${1:?session_id required}"
    OUT_JSONL="${2:?output_jsonl required}"
    ZSTD_PATH="${SESSION_ROOT}/${SID}/session.jsonl.zstd"
    RAW_PATH="${SESSION_ROOT}/${SID}/session.jsonl"
    if [[ -f "$ZSTD_PATH" ]]; then
      zstdcat "$ZSTD_PATH" > "$OUT_JSONL"
    elif [[ -f "$RAW_PATH" ]]; then
      cp "$RAW_PATH" "$OUT_JSONL"
    else
      echo "ERROR: session file not found for $SID" >&2
      exit 1
    fi
    wc -l -c "$OUT_JSONL"
    ;;

  *)
    echo "Usage: $0 {create [cwd] [title] [provider] [model] | send-and-wait <sid> <prompt_file> | export-jsonl <sid> <out.jsonl>}" >&2
    exit 1
    ;;
esac
