<div align="center">

# Content Recommender System

**An end-to-end movie recommendation system — from raw data to a live REST API.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.138-009688?style=flat&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=flat&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?style=flat&logo=pytest&logoColor=white)

</div>

---

## Overview

This project implements three recommendation models on the [MovieLens](https://grouplens.org/datasets/movielens/) dataset (~100k ratings, 610 users, 9.7k movies), evaluates them with proper offline metrics, and serves the best one through a production-ready REST API.

Most recommendation demos stop at a Jupyter notebook. This one goes the full distance:

- **Honest evaluation** — time-based train/test split to prevent data leakage
- **Three models** — from a simple baseline to collaborative filtering via SVD
- **Offline metrics** — Recall@K and NDCG@K, not just accuracy
- **Deployed service** — FastAPI + Uvicorn, containerized with Docker

---

## Table of Contents

- [Architecture](#architecture)
- [Results](#results)
- [How it works](#how-it-works)
- [API reference](#api-reference)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Run with Docker](#run-with-docker)
- [Tech stack](#tech-stack)
- [Roadmap](#roadmap)

---

## Architecture

![Architecture](docs/content_recommender_architecture.png)

**Pipeline:** MovieLens data → time-based split → train three models → compare offline metrics → save best model as artifact → FastAPI loads artifact → serve live recommendations.

---

## Results

| Model | Approach | Recall@10 | NDCG@10 |
|---|---|---|---|
| Popularity | Most-rated items (baseline) | 0.0163 | 0.0331 |
| Content-based | TF-IDF on genres + cosine similarity | 0.0047 | 0.0113 |
| **Collaborative Filtering** | **SVD on the user–item matrix** | **0.0693** | **0.1216** |

> **Key insight:** the content-based model *underperformed* the popularity baseline — genres alone are too coarse a signal (thousands of movies share the same genre, and quality is ignored entirely). Collaborative filtering, which learns directly from user behavior, beat the baseline by **4×**. A more complex model is not automatically better; it has to capture the right signal.

---

## How it works

### 1. Data split — time-based, not random
Each user's ratings are sorted chronologically. The earliest 80% goes to training, the latest 20% to testing. This mirrors real-world conditions and avoids leaking future data into the model.

### 2. Models

| Model | How |
|---|---|
| **Popularity** | Ranks items by number of ratings (with a minimum threshold for reliability). The baseline everything else must beat. |
| **Content-based** | Encodes movie genres with TF-IDF, then scores unseen items by cosine similarity to a user's watch history. |
| **Collaborative filtering** | Builds a sparse user–item rating matrix, factorizes it with Truncated SVD to learn latent taste vectors, then predicts ratings for unseen items. |

### 3. Evaluation metrics

| Metric | What it measures |
|---|---|
| **Recall@K** | Of everything the user actually watched, what fraction appeared in the top-K recommendations? |
| **NDCG@K** | Same as Recall, but penalizes correct items that appear lower in the list — order matters. |

### 4. Serving
The trained model is serialized to `cf_model.pkl` and loaded once at API startup. Training and serving are fully decoupled — train offline, serve fast.

---

## API reference

**Base URL:** `http://127.0.0.1:8000`  
**Interactive docs:** `http://127.0.0.1:8000/docs`

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service info |
| `GET` | `/health` | Health check |
| `GET` | `/recommend/{user_id}?k=10` | Top-k recommendations for a user |

**Example request:**
```bash
curl http://127.0.0.1:8000/recommend/5?k=2
```

**Example response:**
```json
{
  "user_id": 5,
  "recommendations": [
    {"movie_id": 356, "title": "Forrest Gump (1994)"},
    {"movie_id": 480, "title": "Jurassic Park (1993)"}
  ]
}
```

---

## Project structure

```
content-recommender/
├── data/
│   ├── ratings.csv            # MovieLens ratings
│   ├── movies.csv             # Movie metadata
│   └── cf_model.pkl           # Saved model artifact
├── src/
│   ├── popularity_model.py    # Baseline model
│   ├── content_based.py       # TF-IDF + cosine similarity
│   ├── collaborative.py       # SVD collaborative filtering
│   ├── evaluation.py          # Time-based train/test split
│   ├── metrics.py             # Recall@K, NDCG@K
│   ├── train_and_save.py      # Trains all models, saves the best
│   ├── explore.py             # Data exploration utilities
│   └── api.py                 # FastAPI serving layer
├── tests/
│   └── test_metrics.py        # Unit tests for evaluation metrics
├── docs/
│   └── content_recommender_architecture.png
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Getting started

### Prerequisites
- Python 3.11+
- [Conda](https://docs.conda.io/) (recommended) or any virtual environment tool
- Docker (optional, for containerized deployment)

### 1. Set up the environment
```bash
conda create --name recsys python=3.11 -y
conda activate recsys
pip install -r requirements.txt
```

### 2. Download the dataset
Download [MovieLens ml-latest-small](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) directly, extract the archive, and place `ratings.csv` and `movies.csv` inside the `data/` folder.

### 3. Train the model
```bash
python src/train_and_save.py
```
This evaluates all three models and saves the best one to `data/cf_model.pkl`.

### 4. Start the API
```bash
python -m uvicorn src.api:app --reload
```
Open `http://127.0.0.1:8000/docs` for the interactive Swagger UI.

### 5. Run the tests
```bash
python -m pytest tests/ -v
```

---

## Run with Docker

```bash
docker build -t content-recommender .
docker run -p 8000:8000 content-recommender
```

The API will be available at `http://127.0.0.1:8000`.

---

## Tech stack

| Tool | Role |
|---|---|
| Python 3.11 | Core language |
| pandas · NumPy · SciPy | Data processing and linear algebra |
| scikit-learn | TF-IDF vectorizer, Truncated SVD, cosine similarity |
| FastAPI · Uvicorn | Async REST API and ASGI server |
| Docker | Containerization and portable deployment |
| pytest | Unit testing |

---

## Roadmap

- [ ] Hybrid model combining collaborative and content signals
- [ ] Richer item embeddings using sentence-transformers instead of genre TF-IDF
- [ ] Online learning — update recommendations as new interactions arrive
- [ ] Model monitoring: latency tracking, data drift detection, recommendation explainability
- [ ] Cloud deployment on AWS SageMaker or a similar managed endpoint
