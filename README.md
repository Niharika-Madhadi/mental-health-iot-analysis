
# Mental Health Insights Serverless App

This project is a serverless app built with AWS SAM and Python, designed to compute, store, and serve mental health insights collected from IoT data. Insights are stored in SQLite for local testing and served via Lambda endpoints.

## Features

- Compute daily mental health insights from IoT datasets.
- Store daily insights in a local SQLite database.
- Expose two AWS Lambda endpoints:
    - /mental-insights → Latest insights (JSON)
    - /mental-insights/history → Historical insights (latest record from SQLite database) or we can query and get required results from this endpoint.
- Visualizations for exploratory analysis and feature distributions.

## Prerequisites

- Docker (for local Lambda testing)
- AWS CLI
- AWS SAM CLI
- virtualenv
- Python 3.12

## Setup Instructions

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

# Upgrade pip
python.exe -m pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt

# Prepare and run utility scripts
cd utils
pip install nbconvert
jupyter nbconvert --to script compute_insights.ipynb
python compute_insights.py
python store_insights.py
cd ..

# Run Python Lambda apps
cd py-lambda
python app.py
python app_history.py
cd ..

# Build the SAM app
sam build

# Start local API
sam local start-api
```
# Test endpoints
In another terminal, use curl to test:
```bash
curl http://127.0.0.1:3000/mental-insights
curl http://127.0.0.1:3000/mental-insights/history
```

### payload example

```json
{
  "top_stress_features": [
    "air_quality_index",
    "sleep_hours",
    "environmental_discomfort_score"
  ],
  "correlations": {
    "air_quality_index": 0.5616,
    "sleep_hours": -0.4442,
    "environmental_discomfort_score": 0.4236
  }
}
```

#### endpoints

- GET /mental-insights
- GET /mental-insights/history
