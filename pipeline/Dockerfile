FROM python:3.11-slim AS runtime

ARG TORCH_VERSION=2.14.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update \
    && apt-get install --no-install-recommends -y git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/vulnscan
COPY pipeline/pyproject.toml ./
COPY pipeline/vulnscan ./vulnscan
COPY clusterOperations/dual_head_training/dual_head_common.py ./vulnscan/_training_models.py

# Install PyTorch from its CPU-only wheel index first. The subsequent project
# installation sees this requirement as already satisfied and therefore does
# not pull CUDA runtime libraries from the default package index.
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==${TORCH_VERSION}" \
    && pip install --no-cache-dir .

RUN useradd --create-home --uid 10001 scanner

# Selected thesis checkpoints. Other downloaded variants remain outside this
# image so the Java runtime stays reproducible without growing to all 3.8 GB.
COPY --chown=scanner:scanner clusterOperations/bestModels/codebert_java_vul_all/best_model /models/java/codebert_binary/best_model
COPY --chown=scanner:scanner clusterOperations/bestModels/codebert_java_severity_vulnerable/best_model /models/java/codebert_severity/best_model

USER scanner
ENTRYPOINT ["vulnscan"]
