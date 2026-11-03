# For hosts that run Docker. vast.ai does not need this: its instance *is* the pinned
# vllm/vllm-openai image and gpu/setup.sh installs kaavali into it (see gpu/README.md).
# vLLM's OpenAI server image plus kaavali (in its own venv, so vLLM's packages stay as
# shipped). Build from the repo root:
#   docker build -f gpu/Dockerfile -t kaavali-guards .
# Serve both guards (mount your Hugging Face cache; you log in on the host, not in here):
#   docker run --gpus all -p 8101:8101 -p 8102:8102 \
#     -v ~/.cache/huggingface:/root/.cache/huggingface kaavali-guards
# Run the evals in the same container:
#   docker exec -e KAAVALI_HARD_LIMIT=<agreed> <container> gpu/run_evals.sh
ARG VLLM_IMAGE=vllm/vllm-openai:v0.32.0
FROM ${VLLM_IMAGE}

WORKDIR /opt/kaavali
COPY pyproject.toml README.md ./
COPY src ./src
COPY gpu ./gpu
RUN python3 -m venv /opt/kaavali-venv \
    && /opt/kaavali-venv/bin/pip install --no-cache-dir /opt/kaavali

ENV PATH="${PATH}:/opt/kaavali-venv/bin" \
    KAAVALI=kaavali \
    NEMO_GUARDRAILS_NO_USAGE_STATS=1

ENTRYPOINT []
CMD ["bash", "gpu/serve_guards.sh"]
