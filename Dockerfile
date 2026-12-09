# DeepSeek-V4.1-Flash Heterogeneous Pipeline-Parallel Runtime (v2r6f)
# Built on top of the official upstream vLLM nightly base image (v0.34 branch point, humming-kernels 0.1.19).
FROM vllm/vllm-openai:nightly-cf5cea2da37d3dfed27d2e0aa3041c3e553c2d57

ARG SITE=/usr/local/lib/python3.12/dist-packages

# Overlay modified and added vLLM modules
COPY vllm_overlay/ ${SITE}/vllm/

# Overlay SM80/SM120 kernels on top of humming-kernels 0.1.19 (preserving header mtimes for JIT cache keys)
COPY humming_overlay/ /tmp/humming_overlay/
RUN set -eu; \
    H="${SITE}/humming"; \
    S="/tmp/humming_overlay"; \
    python3 -c 'import importlib.metadata as m; v = m.version("humming-kernels"); assert v == "0.1.19", f"expected humming-kernels 0.1.19, got {v}"'; \
    while read -r rel md5 mt; do \
        case "${rel:-}" in ""|"#"*) continue ;; esac; \
        test -f "${H}/${rel}"; \
        cp "${S}/${rel}" "${H}/${rel}"; \
        if [ "${mt}" != "-" ]; then \
            touch -d "@${mt}" "${H}/${rel}"; \
        fi; \
        case "${rel}" in \
            */*.py) rm -f "${H}/$(dirname "${rel}")/__pycache__/$(basename "${rel}" .py)."*.pyc ;; \
            *.py)   rm -f "${H}/__pycache__/$(basename "${rel}" .py)."*.pyc ;; \
        esac; \
    done < "${S}/MANIFEST"; \
    rm -rf "${S}"; \
    python3 -c 'import humming.transform as t, vllm.dsv41.config as c; mark = getattr(t, "DSV41_OVERLAY", None); assert mark == "v2", f"bad overlay: {mark!r}"; print(c.describe())'

LABEL org.opencontainers.image.title="vllm-dsv41-hetero-pp" \
      org.opencontainers.image.description="Heterogeneous SM120+SM80 pipeline-parallel vLLM overlay for DeepSeek-V4.1-Flash" \
      org.opencontainers.image.licenses="Apache-2.0"
