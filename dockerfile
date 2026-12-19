FROM python:3.14-slim

# Create a non-root user for security (optional but recommended)
RUN useradd -m -s /bin/bash appuser

WORKDIR /opt

# Install updates and security patches
RUN apt-get update && apt-get upgrade -y --no-install-recommends \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install --no-cache-dir uv

ENV UV_PROJECT_ENVIRONMENT=/opt/.venv
ENV PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"

# Enable venv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --python /usr/local/bin/python3.14 \
    && chown -R appuser:appuser /opt

RUN chown -R appuser:appuser /opt
USER appuser