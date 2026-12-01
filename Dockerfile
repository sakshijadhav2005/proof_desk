FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY backend/app backend/app
COPY evals evals
COPY data data
RUN uv sync --locked --no-dev --no-cache
COPY --from=web /web/dist web/dist
RUN useradd --system app && mkdir -p evals/reports && chown -R app evals/reports
USER app
EXPOSE 8000
CMD ["python", "-m", "app.start"]
