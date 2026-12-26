# =============================================================================
# 1. The base image: a small Debian Linux with Python 3.12 already installed.
#    3.12 matches .python-version, so the container uses the same Python as your laptop.
# =============================================================================
FROM python:3.12-slim

# =============================================================================
# 2. Install uv by copying its program files from uv's official image.
#    (Using the same version as on your laptop keeps behaviour identical.)
# =============================================================================
COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /uvx /bin/

# =============================================================================
# 3. All following commands run inside /app (created automatically).
# =============================================================================
WORKDIR /app

# Pre-compile Python files at install time, so the API starts faster;
# and copy packages instead of linking them (more reliable inside images).
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# =============================================================================
# 4. Install the PACKAGES first, using only the dependency files.
#    These files change rarely, so Docker can reuse this slow layer
#    on most rebuilds, even after you edit your code.
# =============================================================================
COPY pyproject.toml uv.lock .python-version ./
#   --locked              : use EXACTLY uv.lock; fail if it's out of date
#   --no-dev              : skip pytest and ruff; production doesn't need them
#   --no-install-project  : install the packages only, not our own code (not copied yet)
RUN uv sync --locked --no-dev --no-install-project

# =============================================================================
# 5. Copy what the API needs to run: code, config, and the exported champion model.
# =============================================================================
COPY src ./src
COPY configs ./configs
COPY models/champion ./models/champion

# Now install our own project (mlops_housing) into the environment
RUN uv sync --locked --no-dev

# =============================================================================
# 6. Runtime settings
# =============================================================================
#   PATH       : use the environment's programs (uvicorn, python) without "uv run"
#   MODEL_URI  : load the model from the exported folder, not the MLflow registry
ENV PATH="/app/.venv/bin:$PATH" \
    MODEL_URI=models/champion

# Document that the API listens on port 8000 inside the container
EXPOSE 8000

# =============================================================================
# Health check: every 30 s, Docker calls /health from inside the container.
#   --start-period=60s : give the model time to load before checks count
#   --retries=3        : 3 failures in a row → the container is marked "unhealthy"
# (The slim image has no curl, so we use Python's built-in urllib for the request.)
# =============================================================================
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1
# =============================================================================
# 7. The command that runs when a container starts.
#    --host 0.0.0.0 : accept connections from OUTSIDE the container (127.0.0.1 would not)
# =============================================================================
CMD ["uvicorn", "mlops_housing.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]