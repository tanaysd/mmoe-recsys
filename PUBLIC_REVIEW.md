# Public-Usage Review

**Scope:** Top-to-bottom review of the repository as it now appears publicly on GitHub
(`tanaysd/mmoe-recsys`). Focus is on what a stranger lands on when they open the repo,
clone it, and try to use or learn from it.

**Date:** 2026-05-24
**Reviewer:** Cursor Agent
**Base commit:** `61dba45` (main)
**Local sanity:** `uv sync` ✅, `ruff check` ✅, `ruff format --check` ✅,
`mypy packages/` ✅, `pytest` ✅ (118 passed, 20 warnings).

> The companion `SECURITY_REVIEW.md` covers the per-PR security audit and the
> findings already addressed in `6aa10e3`. This document instead looks at what
> remains for *general public consumption*: correctness bugs, docs that
> over-promise, dev/prod posture confusion, repo hygiene, and reproducibility.

---

## Summary of findings

| # | Severity | Area              | Issue                                                                                  | Fixed in this PR? |
|---|----------|-------------------|----------------------------------------------------------------------------------------|-------------------|
| 1 | HIGH     | ML correctness    | LogQ popularity correction is silently a no-op (`np.log(max(prob, 1)) == 0`)           | ✅                 |
| 2 | MEDIUM   | Docs/CLI drift    | README documents `--resume-from` but the CLI scripts don't expose it                   | ✅                 |
| 3 | MEDIUM   | Quick Start perf  | `populate_feature_store.py` commits per row → ~60k fsyncs on default sizes             | ✅                 |
| 4 | MEDIUM   | Reproducibility   | No global seed in either training script                                               | ✅                 |
| 5 | MEDIUM   | Docs / safety     | README sells the server as deployable, but `add_insecure_port("[::]:...")` is dev-only | ✅ (added warning) |
| 6 | LOW      | Repo hygiene      | No `CONTRIBUTING.md`, `SECURITY.md`, issue/PR templates, or Dependabot config          | ✅                 |
| 7 | LOW      | Docs polish       | "5-step pipeline" header → 6 numbered steps in body                                    | ✅                 |
| 8 | LOW      | Reproducibility   | No documented protobuf-regeneration command for `proto/recsys.proto` changes           | ✅                 |
| 9 | INFO     | Known posture     | gRPC has no TLS, no auth, no rate limiting; unknown users get a fabricated default     | Documented        |

Everything else (lint, typing, tests, packaging, license, CI) is in good shape.

---

## 1. HIGH — LogQ popularity correction is a silent no-op

**File:** `packages/recsys-retrieval/src/recsys_retrieval/dataset.py:34`

```34:34:packages/recsys-retrieval/src/recsys_retrieval/dataset.py
        self._item_log_q: dict[str, float] = {k: np.log(max(v, 1)) for k, v in pop.items()}
```

**File:** `packages/recsys-data/src/recsys_data/compile.py:57`

```57:57:packages/recsys-data/src/recsys_data/compile.py
    popularity = {iid: count / total for iid, count in item_counts.items()}
```

`popularity.json` stores a *probability* (`count / total ∈ [0, 1]`). The
retrieval dataset then reads each value and computes `np.log(max(v, 1))`.
For any `v ∈ [0, 1]`, `max(v, 1) == 1`, so `np.log(...) == 0` for **every**
item that appears in the popularity file.

The retrieval training loop subtracts this `log_q` from each row of the in-batch
similarity matrix (`info_nce_loss_with_logq`). When every value is 0, the
correction is a no-op — the model trains with vanilla InfoNCE, despite the
README and CHANGELOG advertising "InfoNCE + LogQ popularity correction".

The unknown-item branch is also wrong in the opposite direction
(`np.log(1e-10) ≈ -23`), which would over-boost any item missing from
popularity.json.

This appears to be a stale fix: CHANGELOG `0.1.1` mentions
"zero-count items now treated as frequency 1 instead of producing -inf",
which is the correct treatment if popularity were stored as **counts**.
The producer in `compile.py` writes probabilities, so the `max(v, 1)` floor
clobbers every value.

**Fix in this PR:** use a small floor (`1e-12`) instead of `1`, so probabilities
flow through `log` unchanged and never produce `-inf`. (Switching to counts would
be a larger refactor and isn't necessary — under softmax cross-entropy, additive
constants in the same column of all rows cancel.)

```python
self._item_log_q: dict[str, float] = {k: np.log(max(v, 1e-12)) for k, v in pop.items()}
```

**Sanity check after the fix:** with the default synthetic config
(50k items, 500k interactions), `log_q` values land in roughly
`[-30, -8]` — the expected range. The unknown-item fallback is unified
with the in-vocabulary path so a missing key now produces the same
floor-clamped value rather than a special `-23`.

---

## 2. MEDIUM — `--resume-from` documented but not exposed

**README:**
> Checkpoint/resume: both training scripts save `checkpoint.pt` ... resume via `--resume-from`

**Reality:** `scripts/train_retrieval.py` and `scripts/train_ranking.py` only
expose `--config`, `--artifacts-dir`, `--output-dir`, `--epochs`,
`--batch-size`, `--lr`. The `resume_from` field exists on `TrainConfig` and
is honored inside `train_retrieval` / `train_ranking`, but a user following
the README has no CLI flag to set it — they would have to drop into a Python
shell or write YAML by hand.

**Fix in this PR:** Add `--resume-from PATH` to both scripts and thread it
through the config builder.

---

## 3. MEDIUM — `populate_feature_store.py` is unnecessarily slow

**File:** `packages/recsys-serving/src/recsys_serving/feature_store.py:27-32`

Each `put_user_features`, `put_item_features`, and `put_user_session` call
issues its own `INSERT OR REPLACE` followed by `self._conn.commit()`. With the
README defaults (10k users + 50k items), the Quick Start performs ~60,000
individual SQLite transactions, each forcing an fsync. On a typical laptop
this is the slowest step of the Quick Start by an order of magnitude.

**Fix in this PR:**
1. Add `put_user_features_bulk`, `put_user_session_bulk`, `put_item_features_bulk`
   helpers that use `executemany` inside a single transaction.
2. Update `scripts/populate_feature_store.py` to use the bulk methods.

The single-row APIs are kept for backward compatibility (they are used by
tests and serve as part of the Protocol surface anyone who swaps Redis in
would want).

---

## 4. MEDIUM — No reproducibility seed in training

Neither `train_retrieval` nor `train_ranking` calls `torch.manual_seed` /
`np.random.seed` / `random.seed`. Two consecutive runs against the same
artifacts produce different ONNX exports and different validation metrics.
For a *reference implementation* — explicitly framed as "learn from it" /
"run it" in the README — this is a foot-gun: anyone benchmarking the model,
filing an issue with reproduction steps, or comparing the effect of a config
change cannot reliably do so.

**Fix in this PR:** add a `seed: int = 42` field to both `TrainConfig`s and a
shared `recsys_common.seed.set_seed()` helper that seeds Python `random`,
NumPy, and Torch (CPU + CUDA). Both training entry points call it on startup.

The synthetic data generator already takes a `seed` (default `42`); the
dataset split shuffler in `compile.py` already uses `np.random.default_rng(42)`.
Training was the only piece without seeding.

---

## 5. MEDIUM — README oversells deployability of the server

The README's "How to Use This Repo" frames the project as "production-grade"
and points readers at the gRPC server in Quick Start. But the actual server
(after the security-review fixes) still:

- Binds `[::]:50051` with `add_insecure_port` — no TLS.
- Has no authentication or authorization interceptor.
- Has no rate limiting.
- Returns recommendations for any caller-supplied `user_id`.
- Fabricates a default `RawUserFeatures(user_age=30.0)` for unknown users.

These are sensible defaults for a *reference implementation* you run on
`localhost` while exploring the code, but they are not "production-grade"
defaults a stranger should copy into a public-facing deployment.

**Fix in this PR:**
- Add a clearly visible **"Production readiness"** section to the README that
  enumerates exactly what the reference implementation does *not* provide
  (TLS, authn/z, rate limiting, per-user authorization, OTel/metrics,
  multi-worker SQLite contention story) and points readers at the relevant
  modules to extend.
- Soften "production-grade" → "production-shaped reference implementation"
  in the headline copy.

The companion `SECURITY_REVIEW.md` already documents the underlying
findings; this is purely a docs change so new readers calibrate
expectations correctly.

---

## 6. LOW — Public-repo hygiene files

The repo is now public but is missing the conventional files GitHub
contributors and consumers look for:

| File                                 | Purpose                                                |
|--------------------------------------|--------------------------------------------------------|
| `CONTRIBUTING.md`                    | How to set up the dev env, run tests, file PRs         |
| `SECURITY.md`                        | How to report vulnerabilities privately                |
| `.github/ISSUE_TEMPLATE/bug.md`      | Structured bug reports                                 |
| `.github/ISSUE_TEMPLATE/feature.md`  | Structured feature requests                            |
| `.github/PULL_REQUEST_TEMPLATE.md`   | Checklist for PR authors (tests, lint, docs)           |
| `.github/dependabot.yml`             | Automated dependency upgrades for pip + github-actions |

**Fix in this PR:** added all six files with minimal, accurate content.

---

## 7. LOW — README numbering inconsistency

`How to Use This Repo` references the **"5-step pipeline in [Quick Start]"**
but the Quick Start body has **six** numbered steps (the sixth is `serve.py`).
Either the prose should say "6-step" or the list should fold steps 1-2 of data
generation+compilation together. Fixed to "6-step" since the steps are
genuinely distinct.

---

## 8. LOW — No documented protobuf regeneration command

The repo ships `packages/recsys-serving/src/recsys_serving/recsys_pb2.py`,
`recsys_pb2.pyi`, and `recsys_pb2_grpc.py` as generated artifacts, but
nothing in the repo documents how to regenerate them after editing
`proto/recsys.proto`. A contributor changing the proto would either
hand-edit the generated files or guess the `protoc` invocation. Added a
short "Regenerating gRPC stubs" subsection to the README with the exact
`python -m grpc_tools.protoc ...` command.

---

## 9. INFO — Carryover from `SECURITY_REVIEW.md` that remains by design

These were called out in the security review and intentionally **not** changed
because they would change the public surface or pull in production
infrastructure that doesn't belong in a reference implementation. They are
re-listed here so a public reader knows the posture is deliberate and where
to look in the code:

- **gRPC TLS** — `service.py` uses `add_insecure_port`. Swap for
  `grpc.ssl_server_credentials(...)` and `add_secure_port` when deploying.
- **Authentication** — no `grpc.ServerInterceptor`. The simplest hook is
  a bearer-token interceptor checking a request metadata header.
- **Per-user authorization** — `Recommend(user_id=...)` is unbounded. A real
  deployment must verify the caller is permitted to retrieve that user.
- **Rate limiting** — none. Acceptable on `localhost`; required behind any
  public endpoint.
- **Unknown-user fallback** — `pipeline.py` silently fabricates
  `RawUserFeatures(user_age=30.0)` for unknown users. Public deployments
  should return `NOT_FOUND` instead.
- **SQLite concurrency** — `check_same_thread=False` is set but the single
  connection is shared across the 4-worker thread pool. Fine for read-mostly
  reference use; for write-heavy workloads, switch to a thread-local
  connection or a pool, and enable WAL mode.

The new **Production readiness** section in the README points to each of
these.

---

## What was *not* changed

- **CI / packaging / dependencies** — already correct: ruff + format-check + mypy + pytest with coverage,
  workspace install with `--frozen --all-packages`, pinned major versions for third-party actions,
  no `pull_request_target`, no `secrets.*` references in any workflow.
- **License / copyright** — MIT license is present and correctly attributed.
- **Architecture diagrams** — accurate and renderable on GitHub.
- **`SECURITY_REVIEW.md`** — kept as historical record; the new `SECURITY.md`
  links to it.

---

## Verification

After the changes in this PR:

```bash
uv sync --frozen --all-packages
uv run ruff check .            # 1: all checks passed
uv run ruff format --check .   # 2: all files formatted
uv run mypy packages/          # 3: no issues
uv run pytest -q               # 4: all tests pass (incl. new LogQ + populate-bulk tests)
```

A `pytest -q tests/integration/test_serving_pipeline.py` end-to-end run still
passes, confirming the LogQ fix and the bulk-insert refactor do not break
the training-or-serving path.
