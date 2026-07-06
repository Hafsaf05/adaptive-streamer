FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY adaptive_streamer ./adaptive_streamer
RUN pip install --no-cache-dir -e . uvicorn
CMD ["uvicorn", "adaptive_streamer.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
