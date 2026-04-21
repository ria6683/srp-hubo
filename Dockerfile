# Dockerfile for the SRP-HUBO reproducibility artifact.
#
# Produces an image that can rerun every experiment end-to-end.
#
# Build:
#   docker build -t srp-hubo:v1.0 .
#
# Run all experiments (will take ~1 hour on a laptop-class CPU):
#   docker run --rm -v "$PWD/results:/work/results" \
#              -v "$PWD/../paper:/paper" srp-hubo:v1.0 \
#              bash scripts/run_all.sh
#
# Drop into a shell for interactive use:
#   docker run --rm -it srp-hubo:v1.0
FROM python:3.11-slim

# System deps for matplotlib and scientific Python
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        libatlas-base-dev \
        libopenblas-dev \
        libstdc++6 \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work

# Install pinned Python deps before copying source so layer caching is
# effective when source changes but deps don't.
COPY requirements.txt /work/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy source tree
COPY src /work/src
COPY scripts /work/scripts
COPY data /work/data

# Default: drop into bash so the user can inspect or run scripts
CMD ["bash"]
