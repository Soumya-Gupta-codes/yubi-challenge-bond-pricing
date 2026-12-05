FROM python:3.11.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
COPY data/ ./data/

RUN pip install --no-cache-dir --no-deps --no-build-isolation -e .

EXPOSE 8000

CMD ["python", "-m", "bondengine", "demo"]
