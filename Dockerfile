# One image for both services (API and UI); compose picks the command.
FROM python:3.12-slim

# git: repositories are fetched with a shallow clone
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1
# dependencies first, so code edits do not reinstall them
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra ui --no-install-project
COPY src ./src
COPY configs ./configs
COPY ui ./ui
RUN uv sync --frozen --no-dev --extra ui

EXPOSE 8000 8501
CMD ["uvicorn", "codeqa.api:app", "--host", "0.0.0.0", "--port", "8000"]
