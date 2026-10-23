#!/usr/bin/env bash
# One GPU session for the follow-up experiments (paper App. Follow-Up Experiments). The
# published run used one Lambda Cloud A100 (40 GB) instance: it built the coarsening and removal
# sets, served Qwen3-VL-8B with vLLM 0.28 in bfloat16, queried it with the frozen protocol, and
# retrained the in-domain U-Net on the same GPU.
#
# Phases are separate so each can be checked before the next; every long phase runs detached
# (setsid nohup, no pipes) and writes a log under $WORK_ROOT/followup/logs.
#
#   bash run_gpu_session.sh setup   # CUDA 13 forward compatibility if the driver needs it
#   bash run_gpu_session.sh vllm    # serve Qwen3-VL-8B (bf16, 80% of GPU memory)
#   bash run_gpu_session.sh build   # image sets and matched-filter verification
#   bash run_gpu_session.sh query   # registered prompts on both sets
#   bash run_gpu_session.sh unet    # in-domain U-Net reference (shares the GPU)
#   bash run_gpu_session.sh pack    # results tarball for download
#
# Environment:
#   WORK_ROOT   persistent storage holding code/ (a checkout of this repository with its .venv),
#               dataset/ (the rendered benchmark), and vllm-venv/ (a Python environment with
#               vLLM); outputs go to followup/ and the Hugging Face cache to hf/.
#   VLLM_PY     optional: Python with vLLM (default $WORK_ROOT/vllm-venv/bin/python).
#   TORCH_PY    optional: Python with a CUDA build of torch for the U-Net; if it is unset or
#               cannot use the GPU, the U-Net runs with VLLM_PY and the CUDA compat libraries.
set -euo pipefail

: "${WORK_ROOT:?set WORK_ROOT to the persistent storage root}"
CODE="$WORK_ROOT/code"
OUT="$WORK_ROOT/followup"
SETS="$OUT/sets"
PY="$CODE/.venv/bin/python"
VLLM_PY="${VLLM_PY:-$WORK_ROOT/vllm-venv/bin/python}"
COMPAT=/usr/local/cuda-13.0/compat
export HF_HOME="$WORK_ROOT/hf" HF_HUB_ENABLE_HF_TRANSFER=1 PATH="$HOME/.local/bin:$PATH"
mkdir -p "$OUT/logs" "$OUT/results"

case "${1:-}" in
setup)
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  major=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | cut -d. -f1)
  # vLLM wheels are built for CUDA 13; drivers older than 580 need the forward-compat libraries.
  if [ "$major" -lt 580 ] && [ ! -d "$COMPAT" ]; then
    cd /tmp
    curl -sO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb >/dev/null
    sudo apt-get update -qq >/dev/null
    sudo apt-get install -y -qq cuda-compat-13-0 >/dev/null
  fi
  if [ -d "$COMPAT" ]; then echo "compat present"; else echo "compat not needed"; fi
  echo SETUP OK
  ;;
vllm)
  # FlashInfer's sampler JIT-builds with ninja from the venv's bin/, which is not on PATH when
  # the venv python is invoked directly; greedy decoding does not need it, so it is disabled.
  VENV_BIN="$(dirname "$VLLM_PY")"
  PATH="$VENV_BIN:$PATH" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="$COMPAT:${LD_LIBRARY_PATH:-}" setsid nohup "$VLLM_PY" \
    -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-VL-8B-Instruct --port 8000 --dtype bfloat16 \
    --max-model-len 8192 --max-num-seqs 64 --gpu-memory-utilization 0.80 \
    --trust-remote-code --download-dir "$HF_HOME" --api-key local \
    > "$OUT/logs/vllm.log" 2>&1 < /dev/null &
  echo $! > "$OUT/logs/vllm.pid"
  echo "vllm pid $(cat "$OUT/logs/vllm.pid")"
  ;;
build)
  cd "$CODE"
  setsid nohup "$PY" -u -m experiments.followup.build_sets "$WORK_ROOT/dataset" "$SETS" \
    --workers "$(( $(nproc) - 4 ))" > "$OUT/logs/build.log" 2>&1 < /dev/null &
  echo "build pid $!"
  ;;
query)
  # Coarsening under the neutral and the abstention-licensing prompt; removal under neutral.
  # The local server's key is a fixed placeholder, not a credential.
  cd "$CODE"
  VLLM_KEY=local setsid nohup bash -c "
    '$PY' -u -m experiments.followup.query_models '$SETS' '$OUT/results/qwen8b.jsonl' \
      --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-VL-8B-Instruct \
      --label qwen/qwen3-vl-8b-instruct --api-key-env VLLM_KEY --sets sweep,removal \
      --prompts neutral_presence_v4 --workers 48 &&
    '$PY' -u -m experiments.followup.query_models '$SETS' '$OUT/results/qwen8b.jsonl' \
      --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-VL-8B-Instruct \
      --label qwen/qwen3-vl-8b-instruct --api-key-env VLLM_KEY --sets sweep \
      --prompts uncertainty_aware_v4 --workers 48 &&
    echo ALL QUERIES DONE" > "$OUT/logs/query.log" 2>&1 < /dev/null &
  echo "query pid $!"
  ;;
unet)
  cd "$CODE"
  UNET_PY="${TORCH_PY:-$VLLM_PY}"
  if ! "$UNET_PY" -c "import torch, numpy, PIL; torch.zeros(8, device='cuda')" 2>/dev/null; then
    UNET_PY="$VLLM_PY"
    export LD_LIBRARY_PATH="$COMPAT:${LD_LIBRARY_PATH:-}"
  fi
  echo "unet python: $UNET_PY"
  setsid nohup "$UNET_PY" -u -m experiments.followup.unet_reference "$WORK_ROOT/dataset" "$SETS" \
    "$OUT/results/unet.json" > "$OUT/logs/unet.log" 2>&1 < /dev/null &
  echo "unet pid $!"
  ;;
pack)
  cd "$OUT"
  tar czf "$OUT/followup_results.tgz" results logs sets/analytic_width.json \
    sets/sweep_manifest.json sets/removal_manifest.json
  ls -la "$OUT/followup_results.tgz"
  ;;
*)
  echo "usage: $0 setup|vllm|build|query|unet|pack" >&2
  exit 2
  ;;
esac
