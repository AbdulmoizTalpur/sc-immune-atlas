# sc-immune-atlas — full tier 1 + tier 2 stack (Linux container)
FROM python:3.12-slim

WORKDIR /app

# Copy project (pyproject first for layer caching)
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY data ./data
COPY tests ./tests

RUN pip install --no-cache-dir -e ".[integration]"

ENTRYPOINT ["sc-atlas"]
CMD ["run", "--config", "configs/pipeline_config.yaml"]
