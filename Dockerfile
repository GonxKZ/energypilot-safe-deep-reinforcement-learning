FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.15-slim-trixie@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# The dependencies go first, because they change less than the code.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project
COPY README.md LICENSE ./
COPY src src
RUN uv sync --locked --no-editable

FROM python:3.15-slim-trixie@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a
# Nothing is installed from here on, and the pip of the base image has known faults.
RUN pip uninstall --yes --root-user-action ignore pip && useradd --uid 10001 --create-home energypilot
COPY --from=build /app/.venv /app/.venv
USER 10001:10001
WORKDIR /home/energypilot
# The physics is compiled here, for any processor of this family. Without it, every container would do it again.
ENV PATH=/app/.venv/bin:$PATH NUMBA_CACHE_DIR=/home/energypilot/.cache/numba NUMBA_CPU_NAME=generic
RUN energypilot demo
HEALTHCHECK NONE
ENTRYPOINT ["energypilot"]
CMD ["demo"]
