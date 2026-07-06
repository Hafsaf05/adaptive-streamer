# Adaptive Streamer

A production-grade streaming anomaly detection platform that combines deep learning, drift detection, and reinforcement learning to identify and respond to anomalies in real-time data streams.

## Overview

Adaptive Streamer processes continuous streams of sensor data through a hybrid deep-learning ensemble, detects distribution shifts using drift detection algorithms, and employs reinforcement learning to optimize adaptive control decisions. The system provides live API endpoints and an interactive dashboard for real-time monitoring and analysis.

## Key Features

- **Hybrid Model Ensemble**: CNN, LSTM, and TCN architectures working in concert for robust anomaly scoring
- **Drift Detection**: ADWIN and Page-Hinkley algorithms to identify concept drift and distribution changes
- **Reinforcement Learning**: DQN-based controller that adapts to detected drift states
- **Real-Time API**: FastAPI endpoints for inference, drift detection, and state queries
- **Live Dashboard**: Streamlit interface for visualizing pipeline outputs and metrics
- **Production-Ready**: Containerized deployment with Docker Compose, comprehensive testing, and observability

## System Architecture

### Core Pipeline

```
Input Stream
    ↓
Ingestion Layer (Kafka-compatible)
    ↓
Feature Pipeline (Windowing + Normalization)
    ↓
Model Inference (CNN → LSTM → TCN)
    ↓
Ensemble Aggregation (Weighted Voting)
    ↓
Drift Detection (ADWIN + Page-Hinkley)
    ↓
RL Controller (DQN Agent)
    ↓
State Exposure (API)
    ↓
Live Dashboard
```

## Installation

### Requirements

- Python 3.11+
- PyTorch
- FastAPI
- Streamlit
- Kafka (optional; in-process streaming available for local development)

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd adaptive-streamer

# Install dependencies
pip install -e .

# Run tests
pytest adaptive_streamer/tests -v
```

## Usage

### Start the API Server

```bash
uvicorn adaptive_streamer.api.main:app --host 127.0.0.1 --port 8000
```

The API will be available at `http://127.0.0.1:8000`.

### Launch the Dashboard

```bash
streamlit run adaptive_streamer/dashboard/app.py --server.port 8501
```

The dashboard will be available at `http://127.0.0.1:8501`.

### API Endpoints

- **`GET /health`**: Health check
- **`POST /predict`**: Inference on a single value
- **`POST /detect_drift`**: Drift detection check
- **`POST /rl/action`**: RL controller action selection
- **`GET /state`**: Current runtime state snapshot
- **`GET /metrics`**: Aggregated metrics

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"value": 1.5, "source": "sensor"}'
```

### Response

```json
{
  "payload": {
    "topic": "sensor_stream",
    "source": "sensor",
    "value": 1.5
  },
  "ensemble_probability": 0.529,
  "confidence": 0.058,
  "drift_detected": false,
  "drift_magnitude": 0.888,
  "rl_action": 1,
  "probabilities": {
    "cnn": 0.512,
    "lstm": 0.531,
    "tcn": 0.544
  },
  "metrics": {
    "anomaly_count": 0,
    "f1_score": 0.629,
    "detection_delay": 0.0,
    "replay_buffer_size": 2,
    "drift_magnitude": 0.888
  }
}
```

## Project Structure

```
adaptive_streamer/
├── api/                         # FastAPI application
├── dashboard/                   # Streamlit UI
├── runtime/                     # Core orchestration engine
├── ingestion/                   # Message streaming and preparation
├── preprocessing/               # Feature extraction and windowing
├── models/
│   ├── cnn/                     # CNN anomaly model
│   ├── lstm/                    # LSTM anomaly model
│   ├── tcn/                     # Temporal Convolutional Network
│   └── ensemble/                # Weighted ensemble aggregation
├── drift/                       # Drift detection (ADWIN, Page-Hinkley)
├── rl/
│   ├── agent/                   # DQN controller
│   ├── environment/             # RL environment
│   ├── replay_buffer/           # Experience replay
│   └── trainer/                 # RL training loop
├── training/                    # Model training pipeline
├── evaluation/                  # Metrics and baseline comparisons
├── observability/               # Logging and tracing
├── experiments/                 # MLflow integration
├── docker/                      # Containerization
├── tests/                       # Integration and unit tests
└── scripts/                     # Utility scripts
```

## Components

### Models

- **CNN**: Convolutional layers with batch normalization for spatial feature extraction
- **LSTM**: Bidirectional LSTM with attention mechanism for temporal sequence modeling
- **TCN**: Temporal convolutions with residual connections for long-range dependencies

### Drift Detection

- **ADWIN**: Adaptive Windowing for detecting significant statistical changes
- **Page-Hinkley**: Sequential change detection based on cumulative differences

### Reinforcement Learning

- **DQN Agent**: Deep Q-Network for learning adaptive control policies
- **Replay Buffer**: Experience storage and sampling for training stability
- **Environment**: Observation and action space definition

## Docker Deployment

Build and run the full stack with Docker Compose:

```bash
cd adaptive_streamer/docker
docker-compose up --build
```

This starts:
- Kafka broker (with Zookeeper)
- FastAPI service (port 8000)
- Streamlit dashboard (port 8501)
- PostgreSQL (port 5432)
- Redis (port 6379)
- MLflow tracking server (port 5000)

## Configuration

### Environment Variables

- `API_BASE_URL`: API endpoint for the dashboard (default: `http://127.0.0.1:8000`)
- `KAFKA_BOOTSTRAP_SERVERS`: Kafka connection string (default: `localhost:9092`)

### Model Parameters

Adjust model configurations in the respective model files:
- Window size in [adaptive_streamer/preprocessing/feature_pipeline.py](adaptive_streamer/preprocessing/feature_pipeline.py)
- Ensemble weights in [adaptive_streamer/models/ensemble/ensemble.py](adaptive_streamer/models/ensemble/ensemble.py)
- Drift thresholds in [adaptive_streamer/drift/detectors.py](adaptive_streamer/drift/detectors.py)

## Testing

Run the complete test suite:

```bash
pytest adaptive_streamer/tests -v
```

Run specific test modules:

```bash
pytest adaptive_streamer/tests/test_runtime_integration.py -v
```

## Performance

The system is designed for:
- **Throughput**: Processes 100+ messages per second locally
- **Latency**: Sub-100ms inference per value
- **Scalability**: Horizontally scalable with Kafka and load balancing

## Monitoring and Observability

- **Logging**: Structured JSON logging in [adaptive_streamer/observability/logging.py](adaptive_streamer/observability/logging.py)
- **Tracing**: Distributed tracing support in [adaptive_streamer/observability/tracing.py](adaptive_streamer/observability/tracing.py)
- **Metrics**: Evaluation metrics and baselines in [adaptive_streamer/evaluation/](adaptive_streamer/evaluation/)
- **Experiment Tracking**: MLflow integration in [adaptive_streamer/experiments/](adaptive_streamer/experiments/)

## Contributing

When contributing to this project:
1. Write tests for new functionality
2. Ensure all tests pass: `pytest adaptive_streamer/tests -v`
3. Follow the existing code structure and naming conventions
4. Document public APIs and configuration options

## License

This project is provided as-is for research and production use.

## Acknowledgments

This project integrates state-of-the-art techniques in streaming machine learning, drift detection, and reinforcement learning to provide a robust platform for adaptive anomaly detection in continuous data streams.
