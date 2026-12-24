# The same Python version as in training, because model.bin is a pickle
FROM python:3.12-slim-bookworm

# uv installs exactly the versions from uv.lock
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first: this slow layer is rebuilt only when they change
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-cache

COPY predict.py wine_text.py model.bin ./

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 9696

# Shell form, so that ${PORT} works: cloud platforms choose the port themselves.
# exec lets the server receive the stop signal and shut down cleanly.
CMD exec uvicorn predict:app --host 0.0.0.0 --port ${PORT:-9696}
