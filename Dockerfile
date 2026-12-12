FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY config ./config
COPY docs ./docs
COPY src ./src

COPY tests ./tests
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["python3", "-m", "harp_gutstring_match", "serve", "--host", "0.0.0.0", "--port", "8000"]
