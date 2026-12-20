# Runs the mock tax agent, the evals and the unit tests in one image.
#
#   docker build -t tax-agent-eval .
#   docker run --rm tax-agent-eval pytest -q                         # no key needed
#   docker run --rm tax-agent-eval fault-eval                        # no model call, cost 0
#   docker run --rm -v "$PWD/.env:/app/.env:ro" tax-agent-eval tax-agent "올해 카드 소득공제 얼마나 받을 수 있어?" --user user_a
#   docker run --rm -v "$PWD/.env:/app/.env:ro" -v "$PWD/evals/results:/app/evals/results" tax-agent-eval eval --only card-01
#
# Secrets are never baked in: .dockerignore keeps .env out of the build context and .env is mounted read-only at
# run time. Mount it instead of using --env-file: Docker's --env-file keeps the quotes of KEY="value" lines, while
# python-dotenv (which the code uses) strips them, so a quoted LANGFUSE_BASE_URL breaks tracing under --env-file.
# The dependency versions come from uv.lock (uv sync --frozen), the same as CI.
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTEST_ADDOPTS="-p no:cacheprovider" \
    PATH="/app/.venv/bin:$PATH"

# Same uv version as the one that wrote uv.lock.
RUN pip install --no-cache-dir uv==0.7.13

WORKDIR /app

# Dependencies first, so a code change does not reinstall them.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project

# Then the project itself (hatchling reads README.md for the package metadata).
COPY README.md ./
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
COPY evals/dataset.jsonl evals/run_eval.py ./evals/
RUN uv sync --frozen

# Run as a normal user; the only place it writes is the eval results folder (mount a volume there to keep them).
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/evals/results \
    && chown app:app /app/evals/results
USER app

CMD ["tax-agent", "--help"]
