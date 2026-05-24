## Cursor Cloud specific instructions

Standard commands for lint, test, and type-check are documented in `CLAUDE.md` and `README.md`.

### Known compatibility issues

- **MLflow 3.x metric name validation**: The installed `mlflow>=2.12` resolves to 3.x, which rejects `@` in metric names (e.g. `recall@100`). Training scripts fail at `mlflow.log_metrics()` during evaluation. Workaround: patch the validation before running training scripts:
  ```python
  import re, mlflow.utils.validation as v
  v.validate_param_and_metric_name = lambda name: re.match(r'^[/\w.\- :@]+$', name)
  ```
- **`onnxscript` not in lockfile**: PyTorch 2.12 requires `onnxscript` for ONNX export, but it's not declared in any `pyproject.toml`. The update script installs it via `uv pip install onnxscript`.

### Running the gRPC server

- The generated protobuf file `recsys_pb2_grpc.py` uses a bare `import recsys_pb2` (top-level). When running `scripts/serve.py`, set `PYTHONPATH` to include the package directory:
  ```bash
  PYTHONPATH="packages/recsys-serving/src/recsys_serving:$PYTHONPATH" uv run python scripts/serve.py
  ```
- The `SqliteFeatureStore` creates connections in the main thread, but gRPC handlers run in a thread pool. To avoid SQLite thread-safety errors, monkey-patch `sqlite3.connect` with `check_same_thread=False` before importing the serve module, or run the pipeline directly (single-threaded) for testing.
- The serve script's `--model-dir` defaults to `artifacts/models/retrieval`. The ranking ONNX model (`mmoe_deepfm.onnx`) must also be present in that directory. After training, copy it:
  ```bash
  cp artifacts/models/ranking/mmoe_deepfm.onnx* artifacts/models/retrieval/
  ```
- Before serving, populate `artifacts/features.db` with user/item data from the raw Parquet files.

### Running the full pipeline (quick demo)

Use smaller parameters for fast iteration:
```bash
uv run python scripts/generate_data.py --num-users 100 --num-items 500 --num-interactions 2000 --num-categories 5
```
Default parameters (10K users, 50K items, 500K interactions) take significantly longer.

### Dependencies

`uv sync --all-packages` is required (not just `uv sync`) to install all workspace member dependencies (torch, faiss-cpu, grpcio, onnxruntime, etc.).
