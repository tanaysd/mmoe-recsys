# Quick Start Follow-up — Blockers Found by End-to-End Verification

**Scope:** Follow-up to PR #13 (`fix: broken Quick Start pipeline and repo rename to mmoe-recsys`) and PR #11 (`fix: address security review findings from PR #9`). Lists three new HIGH-priority blockers found by actually running the published Quick Start, plus the items from the previous assessment that PR #13 did not address.

**Reviewed by:** Cursor Agent
**Date:** 2026-05-24
**Repo state reviewed:** `main` at `8a2bde8` (PR #13 merged)
**Verification method:** Ran the README's 7-step Quick Start end-to-end against a small synthetic config (200 users / 500 items / 3k interactions / 1 epoch). Each blocker was bypassed with a temporary local patch (then reverted) to confirm the rest of the pipeline works.

---

## 0. Status of previous recommendations

| From `docs/REPO_ASSESSMENT.md` | Status after PR #13 |
|---|---|
| 1.1 `scripts/populate_feature_store.py` | ✅ Done — works as designed |
| 1.2 README step added | ✅ Done (+ added a `cp` workaround for ranking ONNX — see Blocker 2 below) |
| 1.3 `scripts/example_client.py` | ✅ Done — works |
| 1.4 Serving integration test | ❌ Not added — root cause of all three new blockers below |
| 2.1 SQLite per-thread connection / lock | ❌ Still `check_same_thread=False` on a shared connection |
| 2.2 `MAX_RETRIEVAL_K` → 900 | ✅ Done |
| 2.3 Warn on `top_n` / `retrieval_k` clamping | ❌ Still silent |
| 2.4 `SECURITY_REVIEW.md` Status column | ❌ Still reads as an open advisory |

---

## 1. New Quick Start blockers (HIGH — must fix before public)

The published 7-step Quick Start fails on a clean clone at steps 2, 5, and 7. Each blocker is a one- to few-line fix.

### Blocker 1 — `train_retrieval.py` crashes on MLflow metric-name validation (Step 2)

**Symptom:**

```
mlflow.exceptions.MlflowException: Invalid value "recall@100" for parameter
'metrics[0].name' supplied: Names may only contain alphanumerics, underscores (_),
dashes (-), periods (.), spaces ( ), colon(:) and slashes (/).
```

**Root cause:** `packages/recsys-retrieval/src/recsys_retrieval/train.py` lines 204–206 use `@` in metric keys passed to `mlflow.log_metrics(...)`. MLflow's metric-name validator rejects `@`.

**Latent since:** PR #5 — never run end-to-end in CI because no integration test exercises `train_retrieval(...)`.

**Fix:** rename the three keys and the one reader site.

```python
# packages/recsys-retrieval/src/recsys_retrieval/train.py

# Around line 140
recall = metrics[f"recall_at_{cfg.eval_top_k}"]

# Around lines 204-206
return {
    "val_loss": total_loss / max(count, 1),
    f"recall_at_{top_k}": total_recall / denom,
    f"ndcg_at_{top_k}": total_ndcg / denom,
    f"mrr_at_{top_k}": total_mrr / denom,
}
```

Also update the `logger.info` f-string on line 141 if it references the key (it currently references `cfg.eval_top_k` directly, so no change needed there).

### Blocker 2 — README `cp` workaround is incomplete (Step 5)

**Symptom (manifests at Step 7 when starting `serve.py`):**

```
onnxruntime.capi.onnxruntime_pybind11_state.Fail: [ONNXRuntimeError] : 1 : FAIL :
External data path validation failed for initializer: mmoe.fm_first_order_weights.
Error: ... External data path does not exist:
".../artifacts/models/retrieval/mmoe_deepfm.onnx.data"
```

**Root cause:** the ranking ONNX export produces a `mmoe_deepfm.onnx.data` sidecar (external-data weights). The README's Step 5

```bash
cp artifacts/models/ranking/mmoe_deepfm.onnx artifacts/models/retrieval/
```

copies the `.onnx` file but leaves the `.data` sidecar behind, leaving dangling external-data references.

**Quick fix (one character in README):**

```bash
cp artifacts/models/ranking/mmoe_deepfm.onnx* artifacts/models/retrieval/
```

**Proper fix (recommended — kills the `cp` step entirely):** give `RecommendationPipeline` separate constructor args and plumb both through `serve.py`.

```python
# packages/recsys-serving/src/recsys_serving/pipeline.py
class RecommendationPipeline:
    def __init__(
        self,
        artifacts_dir: Path,
        retrieval_model_dir: Path,
        ranking_model_dir: Path,
        feature_store: FeatureStore,
        postprocess_config: PostprocessConfig | None = None,
    ) -> None:
        ...
        self._user_tower = ort.InferenceSession(str(retrieval_model_dir / "user_tower.onnx"))
        self._ranking_model = ort.InferenceSession(str(ranking_model_dir / "mmoe_deepfm.onnx"))
        self._index = FaissIndex.load(retrieval_model_dir / "faiss_index")
```

```python
# packages/recsys-serving/src/recsys_serving/service.py
def serve(
    artifacts_dir: Path,
    retrieval_model_dir: Path,
    ranking_model_dir: Path,
    db_path: Path,
    port: int = 50051,
) -> None:
    ...
```

```python
# scripts/serve.py
parser.add_argument("--retrieval-model-dir", type=Path, default=Path("artifacts/models/retrieval"))
parser.add_argument("--ranking-model-dir", type=Path, default=Path("artifacts/models/ranking"))
```

Then drop Step 5 (the `cp` step) from the README entirely.

### Blocker 3 — `serve.py` fails on import (Step 7; latent since PR #1)

**Symptom:**

```
File ".../recsys_pb2_grpc.py", line 5, in <module>
    import recsys_pb2 as recsys__pb2
ModuleNotFoundError: No module named 'recsys_pb2'
```

**Root cause:** `packages/recsys-serving/src/recsys_serving/recsys_pb2_grpc.py` line 5 uses an absolute flat import. The module is shipped at `recsys_serving.recsys_pb2`, so Python can't resolve the bare `recsys_pb2` from any normal caller. **Never caught because no test imports `recsys_pb2_grpc`** — `scripts/serve.py` has never been runnable from a fresh checkout since PR #1.

**Quick fix (one line):**

```python
# packages/recsys-serving/src/recsys_serving/recsys_pb2_grpc.py:5
from . import recsys_pb2 as recsys__pb2
```

**Proper fix (recommended — also documents regen):** regenerate with proper paths and add a `docs/regenerate_proto.md` so future edits don't reintroduce the bug.

```bash
# Add to proto/recsys.proto at the top:
package recsys_serving;

# Then regenerate from repo root:
uv run python -m grpc_tools.protoc \
  --proto_path=proto \
  --python_out=packages/recsys-serving/src \
  --grpc_python_out=packages/recsys-serving/src \
  --pyi_out=packages/recsys-serving/src \
  proto/recsys.proto
```

Note: with the `package recsys_serving` directive added, the import paths in the generated files will reference `recsys_serving.recsys_pb2` (relative-style), which is what we want.

---

## 2. Smoke-test verification (post-fix, performed locally)

With all three blockers patched locally, the full Quick Start ran cleanly:

```
Recommendations for user_42:
  1. item_300  score=126.4596  ctr=0.3153  cvr=1.0000
  2. item_338  score=41.6586   ctr=0.6581  cvr=1.0000
  3. item_66   score=31.6499   ctr=1.0000  cvr=1.0000
  ...
 10. item_278  score=0.0015    ctr=0.0001  cvr=0.9870
```

(CVR probs pinned at ~1.0 are a separate consequence of the 1-epoch / 3k-interaction smoke config being underdetermined for CVR — not a bug in the Quick Start path.)

All three temporary patches have been reverted; `main` is unchanged.

---

## 3. The one test that would have caught all three blockers

Add `tests/integration/test_serving_pipeline.py`. This is the single highest-leverage edit in the entire repo right now — it would have caught Blocker 1 (train_retrieval crash), Blocker 2 (ONNX external-data sidecar), and Blocker 3 (pb2_grpc import) in a single CI run.

**Concrete sketch:**

```python
# tests/integration/test_serving_pipeline.py
from pathlib import Path

import pytest

from recsys_data.compile import compile_dataset
from recsys_data.synthetic import SyntheticConfig, generate_synthetic_data
from recsys_retrieval.train import TrainConfig as RetrievalCfg, train_retrieval
from recsys_ranking.train import TrainConfig as RankingCfg, train_ranking
from recsys_common.processor import FeatureProcessor
from recsys_common.schemas import RawItemFeatures, RawUserFeatures
from recsys_retrieval.index import FaissIndex
from recsys_serving.feature_store import SqliteFeatureStore
from recsys_serving.pipeline import RecommendationPipeline

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq


@pytest.fixture(scope="module")
def served_pipeline(tmp_path_factory):
    base = tmp_path_factory.mktemp("serving_e2e")
    raw_dir = base / "raw"
    compiled_dir = base / "compiled"
    retrieval_dir = base / "models" / "retrieval"
    ranking_dir = base / "models" / "ranking"

    # 1. Generate + compile small synthetic dataset
    generate_synthetic_data(
        SyntheticConfig(num_users=80, num_items=200, num_interactions=2000,
                        num_categories=5, seed=42),
        raw_dir,
    )
    compile_dataset(raw_dir, compiled_dir)

    # 2. Train both models for 1 epoch each (exercises MLflow logging path → catches Blocker 1)
    train_retrieval(compiled_dir, retrieval_dir, RetrievalCfg(epochs=1, batch_size=32))
    train_ranking(compiled_dir, ranking_dir, RankingCfg(epochs=1, batch_size=32))

    # 3. Build index (write to retrieval_dir)
    processor = FeatureProcessor(compiled_dir)
    item_tower = ort.InferenceSession(str(retrieval_dir / "item_tower.onnx"))
    items = pq.read_table(raw_dir / "items.parquet")
    # ... (build vectors batch, similar to scripts/build_index.py) ...
    # index.save(retrieval_dir / "faiss_index")

    # 4. Populate feature store
    db_path = base / "features.db"
    store = SqliteFeatureStore(db_path)
    for i in range(len(items)):
        store.put_item_features(
            items.column("item_id")[i].as_py(),
            RawItemFeatures(
                item_id=items.column("item_id")[i].as_py(),
                item_category=items.column("item_category")[i].as_py(),
                item_historical_ctr=items.column("item_historical_ctr")[i].as_py(),
                item_price=items.column("item_price")[i].as_py(),
            ),
        )
    users = pq.read_table(raw_dir / "users.parquet")
    for i in range(len(users)):
        u = RawUserFeatures(
            user_id=users.column("user_id")[i].as_py(),
            user_age=users.column("user_age")[i].as_py(),
            user_historic_categories=users.column("user_historic_categories")[i].as_py(),
            session_last_3_clicks=users.column("session_last_3_clicks")[i].as_py(),
        )
        store.put_user_features(u.user_id, u)
        store.put_user_session(u.user_id, u.session_last_3_clicks)

    # 5. Construct pipeline with split retrieval/ranking dirs
    #    (post-Blocker-2 fix: RecommendationPipeline takes both dirs)
    pipeline = RecommendationPipeline(
        artifacts_dir=compiled_dir,
        retrieval_model_dir=retrieval_dir,
        ranking_model_dir=ranking_dir,
        feature_store=store,
    )
    return pipeline, users


def test_pipeline_returns_nonempty_recommendations(served_pipeline):
    pipeline, users = served_pipeline
    user_id = users.column("user_id")[0].as_py()

    results = pipeline.recommend(
        user_id=user_id,
        device_type="mobile",
        hour_of_day=14,
        top_n=10,
        retrieval_k=50,
    )

    assert len(results) > 0, "Pipeline returned empty results — feature store unpopulated or model paths wrong"
    assert len(results) <= 10
    for r in results:
        assert "item_id" in r and "score" in r and "ctr_score" in r and "cvr_score" in r
        assert 0.0 <= r["ctr_score"] <= 1.0
        assert 0.0 <= r["cvr_score"] <= 1.0


def test_pipeline_imports_grpc_module():
    """Catches Blocker 3 — pb2_grpc has an unresolvable absolute import."""
    from recsys_serving import recsys_pb2_grpc  # noqa: F401
```

This test is intentionally heavyweight (it runs both training loops). CI tolerates it because the synthetic config is tiny — should finish in under a minute. If preferred, split into a fast import-only test (catches Blocker 3 + Blocker 1's MLflow path via dry-run) and a `@pytest.mark.slow` end-to-end test (catches Blocker 2).

---

## 4. Leftover items from `docs/REPO_ASSESSMENT.md` (Tier 2 + 3)

Carried forward unchanged from the previous round:

### Tier 2 — finish PR #11

| # | Edit | Files | Approx LOC |
|---|---|---|---|
| 2.1 | Per-thread SQLite connection via `threading.local()` (or wrap the connection in a `threading.Lock`). | `packages/recsys-serving/src/recsys_serving/feature_store.py` | ~15 |
| 2.3 | `logger.warning(...)` when clamping `top_n` / `retrieval_k`, so noisy clients are visible. | `packages/recsys-serving/src/recsys_serving/service.py` | ~5 |
| 2.4 | Update `SECURITY_REVIEW.md` with a "Status" column — `Fixed` / `Deferred (deployment)` for each row, with PR refs (PR #11, PR #13). | `SECURITY_REVIEW.md` | ~20 |

### Tier 3 — pedagogy (carried forward)

| # | Edit | Files | Approx LOC |
|---|---|---|---|
| 3.1 | Docstrings + paper citations on `MMoEDeepFM`, `TwoTowerModel`, `DCNExpert`, `info_nce_loss_with_logq`, `compute_auc`. | model & loss files | ~50 |
| 3.2 | "Baselines on default synthetic config" table in README — `Recall@100 ≈ X`, `CTR AUC ≈ Y`, `CVR AUC ≈ Z`. | `README.md` | ~10 |
| 3.3 | Rename `CLAUDE.md` → `ARCHITECTURE.md`; extract dev-process content to `CONTRIBUTING.md`. | rename + split | — |
| 3.4 | Add `docs/regenerate_proto.md` with the `python -m grpc_tools.protoc ...` one-liner (folds in with Blocker 3's proper fix). | new doc | ~15 |

---

## 5. Recommended sequencing

The smallest diff that gets the repo from "Quick Start fails on a fresh clone" to "everything in the README actually works":

- **PR A — Blockers + integration test (highest priority):**
  - Blocker 1 fix (4 line changes in `train.py`).
  - Blocker 2 fix using the **proper** approach: split `retrieval_model_dir` / `ranking_model_dir` in `RecommendationPipeline`, `serve()`, and `scripts/serve.py`. Drop the `cp` step from README.
  - Blocker 3 fix: regenerate proto with `package recsys_serving;` directive added, and add `docs/regenerate_proto.md`.
  - `tests/integration/test_serving_pipeline.py` — the test that would have caught all three.
  - Total: ~150 LOC across ~6 files. One reviewable unit because the test exercises all three fixes.

- **PR B — Finish Tier 2:** SQLite per-thread connection + clamping warning + `SECURITY_REVIEW.md` Status column. ~40 LOC.

- **PR C — Tier 3 pedagogy:** docstrings + baselines + CLAUDE.md rename. Pure docs / non-functional. Easy to review.

PR A is non-negotiable before going public — the README Quick Start currently does not work on a fresh clone.
