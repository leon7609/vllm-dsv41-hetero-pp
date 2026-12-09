#!/usr/bin/env bash
set -euo pipefail

# Generic launcher for the v2r6f heterogeneous pipeline-parallel runtime.
# Override any variable below via the environment before invoking this script.
IMAGE="${IMAGE:-vllm-dsv41-hetero-pp:v2r6f}"
CONTAINER_NAME="${CONTAINER_NAME:-vllm-dsv41}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR to your local DeepSeek-V4.1-Flash checkpoint directory}"
CACHE_DIR="${CACHE_DIR:-$PWD/cache}"
PORT="${PORT:-8000}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v4.1-flash}"
NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-0,1,2,3,4}"
PP_SIZE="${PP_SIZE:-5}"
PP_PARTITION="${PP_PARTITION:-12,8,7,7,6}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
NUM_CPU_BLOCKS="${NUM_CPU_BLOCKS:-104000}"
ENGRAM_DISK_THREADS="${ENGRAM_DISK_THREADS:-32}"
SHM_SIZE="${SHM_SIZE:-16g}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
VLLM_API_KEY="${VLLM_API_KEY:-}"

if [ -z "${VLLM_API_KEY}" ] && [ "${BIND_HOST}" != "127.0.0.1" ]; then
  echo "WARNING: BIND_HOST=${BIND_HOST} with empty VLLM_API_KEY exposes an unauthenticated endpoint." >&2
fi

mkdir -p "${CACHE_DIR}/triton" "${CACHE_DIR}/flashinfer" "${CACHE_DIR}/tilelang"

exec docker run \
  --detach \
  --name "${CONTAINER_NAME}" \
  --restart=no \
  --runtime nvidia \
  --shm-size "${SHM_SIZE}" \
  --network bridge \
  --ipc private \
  --log-driver json-file \
  --log-opt max-file=1 \
  --log-opt max-size=50m \
  --publish "${BIND_HOST}:${PORT}:8000" \
  --entrypoint vllm \
  --env CUDA_DEVICE_MAX_CONNECTIONS=32 \
  --env "HF_HUB_OFFLINE=${HF_HUB_OFFLINE}" \
  --env HUMMING_CACHE_DIR=/root/.triton/humming \
  --env NCCL_CUMEM_HOST_ENABLE=0 \
  --env NCCL_DEBUG=WARN \
  --env NCCL_P2P_DISABLE=1 \
  --env "NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES}" \
  --env PYTHONUNBUFFERED=1 \
  --env RAYON_NUM_THREADS=4 \
  --env "VLLM_API_KEY=${VLLM_API_KEY}" \
  --env VLLM_DISABLED_KERNELS=FlashInferCutlassMxfp8LinearKernel \
  --env "VLLM_PP_LAYER_PARTITION=${PP_PARTITION}" \
  --env VLLM_SKIP_P2P_CHECK=0 \
  --env VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  --env VLLM_WORKER_MULTIPROC_METHOD=spawn \
  --mount "type=bind,src=${MODEL_DIR},dst=/model,readonly" \
  --mount "type=bind,src=${CACHE_DIR}/triton,dst=/root/.triton" \
  --mount "type=bind,src=${CACHE_DIR}/flashinfer,dst=/root/.cache/flashinfer" \
  --mount "type=bind,src=${CACHE_DIR}/tilelang,dst=/root/.tilelang" \
  "${IMAGE}" \
  serve /model \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --pipeline-parallel-size "${PP_SIZE}" \
  --kv-cache-dtype fp8 \
  --block-size 128 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-batched-tokens 2048 \
  --trust-remote-code \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --engram-config "{\"storage\":\"disk\",\"disk_threads\":${ENGRAM_DISK_THREADS}}" \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --enable-prompt-tokens-details \
  --limit-mm-per-prompt '{"image":100}' \
  --no-enable-flashinfer-autotune \
  --disable-custom-all-reduce \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","use_local_argmax_reduction":false,"enable_adaptive_verification":false}' \
  --moe-backend marlin \
  --prefix-cache-retention-interval 8192 \
  --kv-transfer-config "{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_connector_module_path\":\"vllm.dsv41.kv.connector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"num_cpu_blocks\":${NUM_CPU_BLOCKS}}}" \
  --no-enable-extensible-kv-cache \
  --kernel-config '{"enable_jit_warmup":false}'
