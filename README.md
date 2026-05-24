# Two-Stage Recommender System

[![CI](https://github.com/tanaysd/mmoe-recsys/actions/workflows/ci.yml/badge.svg)](https://github.com/tanaysd/mmoe-recsys/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.17%2B-005CED.svg)](https://onnxruntime.ai/)

A production-shaped two-stage recommendation system with retrieval and ranking, built as a Python monorepo with uv workspaces.

> **Reference implementation, not a deployable service.** The defaults
> here favor "runs end-to-end on your laptop" over "ready for the public
> internet" — see [Production readiness](#production-readiness) before
> deploying any of it.

## How to Use This Repo

This repo is a **fully runnable reference implementation** of a modern industrial recommendation system. Everything works end-to-end out of the box — synthetic data generation, model training, index building, and gRPC serving.

**Learn from it.** The codebase demonstrates key patterns used in production recommender systems at companies like Pinterest, including:
- Two-stage retrieval→ranking architecture with separate model optimization
- Zero online/offline skew via a shared `FeatureProcessor` for training and serving
- Multi-task learning (CTR + CVR) with gradient masking and MMoE gating
- DCN cross-layers for explicit feature interaction modeling
- ONNX export for framework-free inference

**Run it.** Clone, install with `uv sync`, and execute the 6-step pipeline in [Quick Start](#quick-start) to generate data, train both models, build a vector index, populate the feature store, and serve recommendations over gRPC — all locally, no external services required.

**Adapt it.** The system is designed for easy extension:
- **Swap infrastructure** — `FeatureStore` and `VectorIndex` are Python Protocols. Replace SQLite with Redis or Faiss with Milvus by implementing the interface.
- **Add features** — add a field to the Pydantic schema, a transform in `FeatureProcessor`, and the pipeline handles the rest with no skew risk.
- **Change models** — retrieval and ranking are independent packages. Swap the Two-Tower for a different retrieval model, or replace MMoE-DeepFM with your own ranker.
- **Bring your own data** — replace `recsys-data` synthetic generation with your dataset. The compilation step produces the same frozen artifacts (vocab, stats, popularity) regardless of data source.

## Architecture

### System Overview

```mermaid
flowchart LR
    subgraph Offline
        A[Raw Data] --> B[Compile]
        B --> C[Frozen Artifacts<br/>vocab · stats · popularity]
        C --> D[Train Retrieval<br/>Two-Tower]
        C --> E[Train Ranking<br/>MMoE-DeepFM]
        D --> F[ONNX Models]
        E --> F
        F --> G[Build Faiss Index]
    end

    subgraph Online
        H[gRPC Request] --> I[Feature Hydration<br/>Feature Store]
        I --> J[Retrieval<br/>Faiss MIPS]
        J --> K[Ranking<br/>MMoE-DeepFM]
        K --> L[Post-processing]
        L --> M[gRPC Response]
    end

    C -.->|FeatureProcessor<br/>zero skew| I
    F -.-> J
    F -.-> K
    G -.-> J
```

### Serving Pipeline

```mermaid
flowchart TB
    req[gRPC Request<br/>user_id · device_type · hour_of_day · top_n]

    subgraph retrieve [Stage 1: Retrieval]
        hydrate[Hydrate user features<br/>from Feature Store]
        proc_user[FeatureProcessor<br/>encode user + context]
        user_tower[User Tower ONNX<br/>→ 64D vector]
        faiss[Faiss MIPS<br/>top-K candidates]
    end

    subgraph rank [Stage 2: Ranking]
        proc_items[FeatureProcessor<br/>encode candidate items]
        mmoe[MMoE-DeepFM ONNX<br/>CTR + CVR heads]
        score[Expected Value<br/>CTR × CVR × price]
    end

    subgraph post [Post-processing]
        dedup[Dedup + diversity cap]
        biz[Business multipliers]
        topn[Top-N selection]
    end

    req --> hydrate --> proc_user --> user_tower --> faiss
    faiss --> proc_items --> mmoe --> score
    score --> dedup --> biz --> topn --> resp[gRPC Response<br/>item_id · score · rank · ctr · cvr]
```

## Packages

| Package | Purpose | Key Modules |
|---------|---------|-------------|
| `recsys-common` | Shared schemas, transforms, vocab management | `processor.py` · `schemas.py` · `transforms.py` · `vocab.py` |
| `recsys-data` | Synthetic data generation, dataset compilation | `synthetic.py` · `compile.py` |
| `recsys-retrieval` | Two-Tower model, InfoNCE loss, Faiss index | `model.py` · `loss.py` · `dataset.py` · `train.py` · `index.py` |
| `recsys-ranking` | MMoE-DeepFM multi-task model (CTR + CVR) | `model.py` · `dataset.py` · `train.py` · `metrics.py` |
| `recsys-serving` | gRPC service, ONNX inference, feature store | `service.py` · `pipeline.py` · `feature_store.py` · `postprocess.py` |

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager

### Install

```bash
uv sync
pre-commit install  # optional: enable pre-commit hooks
```

### Run the Full Pipeline

```bash
# 1. Generate synthetic data and compile features
uv run python scripts/generate_data.py

# 2. Train the retrieval model (Two-Tower)
uv run python scripts/train_retrieval.py

# 3. Train the ranking model (MMoE-DeepFM)
uv run python scripts/train_ranking.py

# 4. Build the Faiss vector index
uv run python scripts/build_index.py

# 5. Populate the feature store with user/item data
uv run python scripts/populate_feature_store.py

# 6. Start the gRPC server
uv run python scripts/serve.py
```

### Test a Request

```bash
uv run python scripts/example_client.py --user-id user_42
```

Or from Python directly:

```python
import grpc
from recsys_serving import recsys_pb2, recsys_pb2_grpc

channel = grpc.insecure_channel("localhost:50051")
stub = recsys_pb2_grpc.RecommendationServiceStub(channel)
response = stub.Recommend(recsys_pb2.RecommendRequest(
    user_id="user_42",
    device_type="mobile",
    hour_of_day=14,
    top_n=10,
    retrieval_k=100,
))
for item in response.items:
    print(f"{item.rank}. {item.item_id}  score={item.score:.4f}  ctr={item.ctr_score:.4f}  cvr={item.cvr_score:.4f}")
```

## Pipeline Walkthrough

### 1. Generate & Compile (`scripts/generate_data.py`)

Generates synthetic users, items, and interactions, then compiles frozen artifacts:
- **vocab.json** — token-to-index mappings with `[UNK]` at index 0
- **stats.json** — per-feature mean/std for z-score normalization
- **popularity.json** — item frequency counts for LogQ correction
- **Parquet files** — train/val/test splits with pre-computed features

### 2. Train Retrieval (`scripts/train_retrieval.py`)

Trains a Two-Tower model (UserTower + ItemTower) with:
- **InfoNCE loss** with in-batch negatives
- **LogQ popularity correction** to avoid over-representing popular items
- Cosine warmup + decay learning rate schedule
- Evaluation: Recall@K, NDCG@K, MRR@K
- **MLflow tracking**: params, per-epoch metrics, ONNX artifacts
- **Checkpoint/resume**: saves full training state, resume via `--resume-from`
- Exports both towers as separate ONNX models

```bash
uv run python scripts/train_retrieval.py --config configs/retrieval.yaml
# Resume from a previous run:
uv run python scripts/train_retrieval.py \
    --config configs/retrieval.yaml \
    --resume-from artifacts/models/retrieval/checkpoint.pt
```

### 3. Train Ranking (`scripts/train_ranking.py`)

Trains a Multi-Task MMoE-DeepFM with:
- **3 Expert MLPs** with ELU activation, shared across tasks
- **Per-task softmax gates** routing expert outputs
- **Parallel FM component** (1st-order linear + 2nd-order factorization)
- **Dual heads**: CTR (click-through rate) + CVR (conversion rate)
- **Optional DCN cross-layers** in experts for explicit feature interaction modeling (set `use_dcn: true` in config)
- **Gradient masking**: CVR loss computed only on clicked samples
- Evaluation: val_loss, CTR AUC, CVR AUC, CTR log-loss, CVR log-loss
- **MLflow tracking**: params, per-epoch metrics, ONNX artifact
- **Checkpoint/resume**: saves full training state, resume via `--resume-from`
- Early stopping on validation loss with patience=5
- Exports as single ONNX model

```bash
uv run python scripts/train_ranking.py --config configs/ranking.yaml
# Resume from a previous run:
uv run python scripts/train_ranking.py \
    --config configs/ranking.yaml \
    --resume-from artifacts/models/ranking/checkpoint.pt
```

### 4. Build Index (`scripts/build_index.py`)

Runs all items through the Item Tower ONNX model to get 64D embeddings, then builds a Faiss flat index for Maximum Inner Product Search (MIPS).

### 5. Serve (`scripts/serve.py`)

Starts a gRPC server that runs the full recommendation pipeline:
1. Hydrates user features from the feature store
2. Encodes user features → retrieves top-K via Faiss
3. Encodes candidate items → scores with MMoE-DeepFM
4. Applies Expected Value scoring: `CTR_prob × CVR_prob × item_price`
5. Post-processes (dedup, diversity, business rules) → returns top-N

## Testing

```bash
# Run the full test suite
uv run pytest

# Run a specific package's tests
uv run pytest tests/common/
uv run pytest tests/retrieval/
uv run pytest tests/ranking/
uv run pytest tests/serving/

# Run integration tests (end-to-end pipeline + skew detection)
uv run pytest tests/integration/

# Lint and type check
uv run ruff check .
uv run mypy packages/
```

## Project Structure

```
.
├── pyproject.toml                    # Workspace root: uv, pytest, ruff, mypy config
├── conftest.py                       # PyTorch/OMP initialization
├── configs/                          # YAML config files for training
│   ├── retrieval.yaml
│   └── ranking.yaml
├── proto/
│   └── recsys.proto                  # gRPC service definition
├── packages/
│   ├── recsys-common/                # Shared: schemas, transforms, vocab, processor
│   ├── recsys-data/                  # Synthetic data generation, dataset compilation
│   ├── recsys-retrieval/             # Two-Tower model, loss, dataset, training, index
│   ├── recsys-ranking/               # MMoE-DeepFM model, dataset, training, metrics
│   └── recsys-serving/               # gRPC service, pipeline, feature store, post-processing
├── scripts/                          # CLI entry points
│   ├── generate_data.py
│   ├── train_retrieval.py
│   ├── train_ranking.py
│   ├── build_index.py
│   ├── populate_feature_store.py
│   ├── example_client.py
│   └── serve.py
└── tests/
    ├── common/                       # Unit tests: transforms, vocab, schemas, processor
    ├── data/                         # Unit tests: synthetic generation, compilation
    ├── retrieval/                    # Unit tests: model, loss, index
    ├── ranking/                      # Unit tests: model, metrics
    ├── serving/                      # Unit tests: feature store, post-processing
    └── integration/                  # End-to-end pipeline, online/offline skew detection
```

## Design Decisions

**Zero online/offline skew**: A single `FeatureProcessor` class applies identical transforms during offline compilation and online serving. Frozen artifacts (vocab, stats) ensure consistency.

**InfoNCE + LogQ correction**: In-batch negatives with popularity-corrected sampling avoids over-representing popular items in retrieval training.

**MMoE-DeepFM multi-task**: Shared experts with per-task gating learns correlated CTR and CVR signals efficiently. Gradient masking on CVR prevents sample selection bias (CVR loss only computed on clicked rows).

**Expected Value scoring**: Final ranking uses `CTR_prob × CVR_prob × item_price` to optimize for expected revenue, not just click probability.

**DCN cross-layers (optional)**: Inspired by [Pinterest's MMOE-DCN](https://medium.com/pinterest-engineering/gpu-serving-two-tower-models-for-lightweight-ads-engagement-prediction-5a0ffb442f3b), each expert can optionally include cross-layers before the deep MLP. Cross-layers model explicit feature interactions (`x_{l+1} = x_0 * (W * x_l + b) + x_l`) that complement the FM's 2nd-order interactions and the deep network's implicit interactions. Supports full-rank and low-rank variants.

**ONNX serving**: PyTorch models export to ONNX for inference via ONNX Runtime, removing the PyTorch dependency from the serving path.

**Protocol-based abstractions**: `VectorIndex` and `FeatureStore` are Python Protocol classes, allowing Faiss→Milvus and SQLite→Redis swaps without changing the pipeline.

**Reproducibility**: Both training scripts call `recsys_common.seed.set_seed(cfg.seed)` (default `42`) before constructing the model, so two runs against the same artifacts produce identical metrics and ONNX exports. Override via `--seed N` on the CLI or `seed: N` in YAML.

## Production readiness

The gRPC server, feature store, and pipeline are intentionally lightweight so you can read the whole stack in an afternoon. Before exposing any of this beyond `localhost`, you should add:

| Gap                          | Where to plug it in                                                                  |
|------------------------------|--------------------------------------------------------------------------------------|
| TLS                          | `recsys_serving.service.serve` — replace `add_insecure_port` with `add_secure_port`. |
| Authentication               | Add a `grpc.ServerInterceptor` (bearer token / mTLS) when constructing the server.   |
| Per-user authorization       | Validate the caller is permitted to ask for the requested `user_id`.                 |
| Rate limiting                | Same interceptor hook, or front the service with a reverse proxy.                    |
| Unknown-user handling        | `RecommendationPipeline.recommend` silently fabricates a default user — switch to `NOT_FOUND`. |
| Multi-writer feature store   | Swap `SqliteFeatureStore` for `RedisFeatureStore` / similar via the `FeatureStore` Protocol. |
| Observability                | Add OpenTelemetry / Prometheus interceptors at the gRPC layer.                       |

See [`SECURITY.md`](SECURITY.md) and [`SECURITY_REVIEW.md`](SECURITY_REVIEW.md) for the full posture and per-finding context.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for dev setup, required checks, and conventions. PRs are welcome — bug fixes, ML correctness improvements, new metrics, and additional `VectorIndex` / `FeatureStore` implementations are the easiest path in.

### Regenerating gRPC stubs

After editing `proto/recsys.proto`, regenerate the Python stubs in place:

```bash
uv run python -m grpc_tools.protoc \
    -I proto \
    --python_out=packages/recsys-serving/src/recsys_serving \
    --pyi_out=packages/recsys-serving/src/recsys_serving \
    --grpc_python_out=packages/recsys-serving/src/recsys_serving \
    proto/recsys.proto
```

The generated `recsys_pb2.py`, `recsys_pb2.pyi`, and `recsys_pb2_grpc.py` files are checked in and excluded from ruff via `extend-exclude` in `pyproject.toml`.
