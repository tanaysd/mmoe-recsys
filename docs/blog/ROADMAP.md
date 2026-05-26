# RecSys Experimentation Harness — Vision & Roadmap

## Goal

Use the evolution traced in the MLWhiz RecSys series (from collaborative filtering to HSTU) to build robust tooling that accelerates **experimentation, evaluation, development, and deployment** of recommendation systems.

## Current State

The repo implements a solid two-stage pipeline: Two-Tower retrieval → MMoE-DeepFM ranking, served via gRPC with ONNX Runtime. Synthetic data generation, training, ONNX export, and serving are all wired up.

## What the Blog Series Teaches Us

The 10 posts trace a clear arc:

1. **Fundamentals** — CF, content-based, hybrid approaches
2. **The 3-stage funnel** — retrieval → ranking → reranking as a system design pattern
3. **Two-Tower retrieval** — YouTube-scale retrieval with in-batch negatives
4. **Ranking engineering** — going from 1,000 candidates to the item you tap
5. **Cold start** — contextual bandits, meta-learning, LLM-based approaches
6. **Reranking** — diversity, freshness, and business constraints
7. **Sequential models** — GRU4Rec, SASRec for session-aware recommendations
8. **Generative RecSys** — Semantic IDs via RQ-VAE, TIGER architecture
9. **HSTU** — Meta's trillion-parameter transformer-based recommender

## Proposed Additions (Priority Order)

### P0 — Evaluation Harness

The posts consistently highlight that offline accuracy metrics lie. Before building more models, build the eval layer:

- Beyond-accuracy metrics: diversity, coverage, novelty, serendipity
- Business-constraint-aware evaluation (e.g., freshness requirements, inventory balance)
- A/B test simulation framework for offline policy evaluation
- Standardized eval configs so every architecture is compared apples-to-apples

### P1 — Reranking Layer

Currently missing from the pipeline entirely. The posts make a compelling case that this is where "ranked list" becomes "product-ready feed":

- MMR (Maximal Marginal Relevance) for diversity
- Freshness boosting / time-decay
- Business rule injection (promotions, inventory, compliance)
- Pluggable post-processing interface in `recsys-serving`

### P2 — Sequential User Modeling

Replace static user embeddings with sequence-aware representations:

- GRU4Rec as a drop-in replacement for the user tower
- SASRec (self-attention) as the transformer-based alternative
- Session-aware vs. long-term history modeling
- Integration with the existing FeatureProcessor pipeline

### P3 — Cold Start Strategies

First-class support for new users and new items:

- Contextual bandits (epsilon-greedy, Thompson sampling) for exploration
- Content-based fallback using item metadata embeddings
- Popularity-based fallback with explore/exploit balance
- Meta-learning approaches (MAML-style few-shot adaptation)

### North Star — Generative RecSys (TIGER / RQ-VAE / HSTU)

Architecturally different from the two-stage funnel. Don't build it now, but make the harness modular enough to support it later:

- Semantic ID generation via RQ-VAE (replacing random item IDs with learned hierarchical codes)
- Autoregressive recommendation (predict next semantic ID, not score candidates)
- HSTU-style unified retrieval+ranking in a single transformer pass

## Design Principles

1. **Opinionated, not generic** — stay centered on the two-stage-plus-reranking pattern. Opinionated tools ship; flexible frameworks stall.
2. **Swap architectures via config** — retrieval model, ranking model, reranker should all be swappable without touching pipeline code.
3. **Zero train-serve skew** — the existing FeatureProcessor pattern is the right one. Extend it, don't replace it.
4. **Evaluation first** — every new model addition must come with eval metrics. No model lands without measurable improvement.
5. **ONNX as the serving boundary** — keep PyTorch for training, ONNX Runtime for serving. This is working well.

## What's Explicitly Out of Scope

- General-purpose RecSys framework for arbitrary teams
- Real-time feature stores (Redis/DynamoDB) — keep SQLite for now, protocol interface allows swapping later
- Distributed training — single-machine first, scale when needed
- Production MLOps (Kubeflow, Airflow, etc.) — focus on the ML, not the infra
