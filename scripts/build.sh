#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-vllm-dsv41-hetero-pp:v2r6f}"

echo "==> Verifying humming_overlay MANIFEST checksums"
(
  cd "${ROOT_DIR}/humming_overlay"
  while read -r rel md5 _mt; do
    case "${rel:-}" in ""|"#"*) continue ;; esac
    got="$(python3 -c 'import hashlib, sys; print(hashlib.md5(open(sys.argv[1], "rb").read()).hexdigest())' "${rel}")"
    if [ "${got}" != "${md5}" ]; then
      echo "ERROR: ${rel} md5 mismatch (got ${got}, expected ${md5})" >&2
      exit 1
    fi
  done < MANIFEST
)

echo "==> Building ${IMAGE}"
docker build -t "${IMAGE}" "${ROOT_DIR}"

echo "==> Running CPU-only image sanity checks"
docker run --rm --network none \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
  --entrypoint python3 "${IMAGE}" -c '
import importlib
import humming.transform as t
import vllm.dsv41.config as c
mark = getattr(t, "DSV41_OVERLAY", None)
assert mark == "v2", f"bad overlay: {mark!r}"
c.boot_check()
for mod in (
    "vllm.dsv41.kv.tier",
    "vllm.dsv41.kv.connector",
    "vllm.dsv41.sched.channels",
    "vllm.v1.core.sched.scheduler",
    "vllm.renderers.dsv41_token_cache",
):
    importlib.import_module(mod)
print("OK:", c.describe())
'
