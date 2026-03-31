#!/usr/bin/env bash
# start_vllm.sh
# ──────────────────────────────────────────────────────────────────────────────
# Start the Qwen2-VL-2B-Instruct vLLM server on JupyterHub.
# Run this in a terminal tab BEFORE launching pipeline.py or demo.ipynb.
#
# Usage:
#   bash start_vllm.sh
#   bash start_vllm.sh --port 8001 --gpu-memory-utilization 0.5
# ──────────────────────────────────────────────────────────────────────────────

# ── Defaults (override via env vars or CLI args below) ──────────────────── #
MODEL="${VLLM_MODEL_NAME:-Qwen/Qwen2-VL-2B-Instruct}"
PORT="${VLLM_PORT:-8000}"
GPU_MEM="${VLLM_GPU_MEM:-0.6}"
MAX_LEN="${VLLM_MAX_LEN:-4096}"

# ── Parse optional CLI overrides ────────────────────────────────────────── #
while [[ $# -gt 0 ]]; do
    case $1 in
        --port)                PORT="$2";    shift 2 ;;
        --gpu-memory-utilization) GPU_MEM="$2"; shift 2 ;;
        --max-model-len)       MAX_LEN="$2"; shift 2 ;;
        --model)               MODEL="$2";   shift 2 ;;
        *) echo "Unknown arg: $1"; shift ;;
    esac
done

echo "============================================================"
echo "  Starting vLLM server"
echo "  Model   : $MODEL"
echo "  Port    : $PORT"
echo "  GPU mem : $GPU_MEM"
echo "  Max len : $MAX_LEN"
echo "============================================================"

python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port "$PORT" \
    --gpu-memory-utilization "$GPU_MEM" \
    --max-model-len "$MAX_LEN" \
    --trust-remote-code
