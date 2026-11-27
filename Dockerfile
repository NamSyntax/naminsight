FROM ghcr.io/astral-sh/uv@sha256:5e83ebcb04b0fe28e3107164df56ad3aac19530f4bc9cb95a60ab5ccf82a929e AS uv
FROM docker.io/library/python@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7 AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src/naminsight/ src/naminsight/
COPY catalog/ catalog/
RUN uv sync --frozen --no-dev --no-editable

FROM docker.io/library/python@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    NAMINSIGHT_STATE=/data/runs.sqlite CHAINLIT_NO_TELEMETRY=true
COPY --from=build /app/.venv /app/.venv
RUN useradd -u 10001 -m insight && install -d -m 700 -o insight /data /app/.files /app/.chainlit
COPY app.py chainlit.md ./
COPY --chown=10001:10001 .chainlit/config.toml .chainlit/
COPY public/ public/
USER 10001
EXPOSE 8000
CMD ["chainlit", "run", "app.py", "-h", "--host", "0.0.0.0", "--port", "8000"]
