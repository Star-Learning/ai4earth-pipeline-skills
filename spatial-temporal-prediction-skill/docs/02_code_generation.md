# Stage 2: Codebase Generation

## Goal

Generate the complete project codebase for graph-oriented spatiotemporal forecasting.

This stage runs after Stage 1 (Data Discovery), so the schema and split policy are already known. The generated code and configs must reflect the confirmed schema. The agent must not reprofile or re-ask schema questions.

---

## Preliminary Note: Schema Is Already Known

By this stage, the user has already:
- confirmed the data type (`schema.data_type`: `"graph"` or `"grid"`);
- confirmed the data schema (time_col, node_col, feature_cols, target_cols, lat_col, lon_col);
- confirmed the prediction target;
- confirmed the split policy;
- saved `schema.json` and `split_plan.json` to `data/data_tar/`.

The agent must read these files and generate `configs/data.yaml` with the confirmed values already filled in. Do not ask the user to re-confirm.

**The `data_type` field determines what code to generate:**
- `data_type: "graph"` — generate graph models (`transformer.py`, `convlstm.py`), graph data modules (`adj`, `edge_index`, `node_meta`), and coordinate-aware visualization (`node_map.py`).
- `data_type: "grid"` — generate grid models (`convlstm2d.py`, `cnn_lstm.py`), grid data modules (no graph artifacts), and grid visualization (`grid_frame.py`).
- For both: shared modules (engine, utils, runners) are the same.

## Project Output Location

The generated codebase must be placed inside the `codes/` directory, which is at the same level as the `skill/` directory.

```text
<spatial-temporal-prediction>/
├── skill/           # this skill definition
└── codes/           # <-- generated codebase goes here
    └── spatiotemporal_forecasting/
        ├── ...
```

If `codes/spatiotemporal_forecasting/` already exists, the agent should ask the user whether to overwrite or merge.

---

## Required Project Structure

Generate under `codes/spatiotemporal_forecasting/`:

```text
codes/spatiotemporal_forecasting/
├── README.md
├── requirements.txt
├── pyproject.toml
├── configs/
│   ├── data.yaml
│   └── train.yaml
├── data/
│   ├── data_raw/
│   ├── data_tar/
│   └── data_splits/
├── reports/              # quality reports, separate from processed data
│   └── data_quality/
├── runner/
├── scripts/
├── src/
│   ├── data/
│   │   ├── adapters/     # file-format adapters with registry
│   │   └── transforms/   # composable preprocessing transforms
│   ├── models/
│   ├── layers/
│   ├── engine/
│   ├── utils/
│   └── visualization/
├── tests/
└── outputs/
```

---

## Source Code Modules

### Data Modules

Create:

```text
src/data/
├── __init__.py
├── discovery.py
├── profiler.py
├── schema.py
├── schema_prompt.py
├── validator.py
├── canonicalize.py
├── split.py
├── window.py
├── split_writer.py
├── split_reader.py
├── dataset.py
├── scaler.py
├── quality.py
├── review_gate.py
├── cache.py                    # content-addressable processing cache
├── adapters/
│   ├── __init__.py              # register_adapter / get_adapter registry
│   ├── base.py
│   ├── numpy_adapter.py
│   ├── csv_adapter.py
│   ├── parquet_adapter.py
│   ├── hdf_adapter.py
│   └── netcdf_adapter.py
└── transforms/
    ├── __init__.py              # Transform base class + compose
    ├── outlier.py
    ├── interpolate.py
    └── normalize.py
```

Responsibilities:

| File | Responsibility |
|---|---|
| `discovery.py` | scan the user-provided raw data directory (from `paths.raw_dir` in config), use adapter registry to match file extensions |
| `profiler.py` | inspect file type, shape, columns, frequency, node count, detect lat/lon columns |
| `schema.py` | infer candidate schema including time_col, node_col, feature_cols, target_cols, lat_col, lon_col |
| `schema_prompt.py` | interactively confirm schema and split |
| `validator.py` | validate schema, shape, timestamps, node consistency |
| `canonicalize.py` | convert raw data to `[T, N, C]`, extract node coordinates to `node_meta.npy` if available |
| `split.py` | apply user-confirmed split policy |
| `window.py` | streaming sliding-window generation: read canonical data in overlapping time chunks, yield windowed samples, never load full `[T,N,C]` into memory |
| `split_writer.py` | write splits to selected backend; default is sharded_npz (batches of windows → shard_XXXXX.npz), also supports lazy_index and legacy single_npy |
| `split_reader.py` | load splits according to `manifest.json` (supports sharded_npz, lazy_index, and legacy formats) |
| `dataset.py` | PyTorch Dataset; default loads from sharded_npz (one shard at a time, cached with LRU), also supports lazy loading from data_tar via indices |
| `scaler.py` | normalization and inverse normalization |
| `quality.py` | compute processed-data checks, split summaries, mean/std tables |
| `review_gate.py` | block training until the user confirms processed-data quality |
| `cache.py` | content-addressable cache: hash (raw_dir, schema, split, window config), skip reprocess if unchanged |
| `adapters/__init__.py` | `register_adapter(ext, cls)` / `get_adapter(ext)` registry pattern |
| `transforms/__init__.py` | `Transform` abstract base + `compose(*transforms)` pipeline builder |

---

## Models

Create:

```text
src/models/
├── __init__.py
├── registry.py
├── transformer.py           # graph: TransformerForecaster
├── convlstm.py              # graph: GraphConvLSTMForecaster
├── convlstm2d.py            # grid: spatiotemporal ConvLSTM with 2D convolutions
└── cnn_lstm.py              # grid: CNN encoder + LSTM forecaster
```

Rules:

- One file is one model.
- Do not put multiple unrelated models in one file.
- `transformer.py` implements `TransformerForecaster` for graph data `[B, L_in, N, C_x]`.
- `convlstm.py` implements `GraphConvLSTMForecaster` (graph/node-oriented, not raster ConvLSTM).
- `convlstm2d.py` implements `ConvLSTM2DForecaster` for grid data `[B, L_in, C_x, H, W]`.
- `cnn_lstm.py` implements `CNNLSTMForecaster` for grid data `[B, L_in, C_x, H, W]`.
- Model selection is handled by `registry.py`. The registry must:
  - Accept a `data_type` parameter.
  - Return only graph models for `data_type="graph"` and grid models for `data_type="grid"`.
  - Reject mismatched model/data_type combinations with a clear error.

### Graph Model Forward Interface

```python
def forward(self, x, adj=None, edge_index=None, node_features=None, time_features=None):
    """
    x: [B, L_in, N, C_x]
    return:
        y_hat: [B, L_out, N, C_y]
    """
```

### Grid Model Forward Interface

```python
def forward(self, x):
    """
    x: [B, L_in, C_x, H, W]
    return:
        y_hat: [B, L_out, C_y, H, W]
    """
```

---

## Engine Modules

Create:

```text
src/engine/
├── trainer.py
├── evaluator.py
├── losses.py
├── metrics.py
├── checkpoint.py
└── logger.py
```

Requirements:

- `trainer.py` must include `train_one_epoch` and `validate_one_epoch`.
- `evaluator.py` must evaluate validation and test sets.
- `losses.py` must support MAE, MSE, and Huber.
- `metrics.py` must support MAE, MSE, RMSE, and MAPE.
- `checkpoint.py` must save `{model_name}_best.pt` and `{model_name}_last.pt`.
- `logger.py` must write both:
  - `logs/train.log`
  - `logs/metrics.csv`
- `logger.py` must append one row per epoch with `train_loss`, `val_loss`, and all configured train/validation metrics using `train_{metric}` and `val_{metric}` column names.
- `logger.py` must flush logs after every epoch so running jobs can be monitored in real time.

---

## Visualization Modules

Create:

```text
src/visualization/
├── curves.py
├── prediction_plot.py
├── gif.py
├── input_target_gif.py
├── node_map.py               # graph mode: coordinate-aware node maps
└── grid_frame.py             # grid mode: image frame snapshots
```

Requirements:

- `curves.py`: loss and metric curves.
- `prediction_plot.py`: static comparison plot (input | ground truth | prediction).
- `gif.py`: three-panel comparison GIF (input | ground truth | prediction) after model inference.
- `input_target_gif.py`: side-by-side comparison GIF (input frames vs target frames) for processed-data review before training.
- `node_map.py`: node-level result visualization (graph mode only).

- `grid_frame.py`: frame-level visualization (grid mode only): render channel snapshots as image panels using matplotlib imshow.

Crucially, `node_map.py` is used only in **graph mode**. It must detect whether node coordinates are available:

1. **With coordinates** (`node_meta.npy` has lat/lon or x/y): render spatial node maps using matplotlib scatter or Cartopy if installed. If Cartopy is not installed, fall back to scatter-plot with equal aspect ratio.
2. **Without coordinates**: fall back to node-index heatmaps, line plots of selected top-error nodes, or graph-layout-based positioning (e.g., spring layout on adjacency/edge_index).

Do not invent coordinates. If coordinates are absent, always fall back to the no-coordinate mode.

In **grid mode**, `grid_frame.py` renders predictions as image frames: each channel is displayed as a matplotlib imshow panel with colorbar, and multiple timesteps are arranged in a grid layout.

Comparison GIF input:

```text
# Post-training comparison (three-panel: input | ground truth | prediction)
x_input: [B, L_in,  N, C_x]
y_true:  [B, L_out, N, C_y]
y_pred:  [B, L_out, N, C_y]

# Data review comparison (two-panel: input vs target)
x_input: [B, L_in,  N, C_x]
y_true:  [B, L_out, N, C_y]
```

If `gif_num_timestamps` is not configured, the pipeline must ask the user.

---

## Runner Scripts

Create:

```text
runner/
├── run_profile.sh
├── run_preprocess.sh
├── run_data_review.sh
├── run_train.sh
├── run_val.sh
├── run_test.sh
├── run_predict.sh
├── run_visualize.sh
├── run_validate_config.sh    # cross-check data.yaml + train.yaml
└── run_tests.sh
```

The scripts should call Python entrypoints under `scripts/`.

---

## Script Entrypoints

Create:

```text
scripts/
├── profile_data.py
├── preprocess.py
├── review_data.py
├── train.py
├── validate.py
├── test.py
├── predict.py
└── visualize.py
```

### `preprocess.py` — Data Processing Orchestrator

This is the central orchestrator for Stage 3 (Data Processing). It must execute the following steps in order:

1. **Load configs** from `configs/data.yaml`.
2. **Cache check**: compute hash of (raw_dir, schema, split_policy, window, stride, storage_backend, shard_size, transforms), skip if already processed.
3. **Canonicalize**: read raw data from `paths.raw_dir` in chunks, write `data/data_tar/data.zarr` (chunked along time axis). Extract `node_meta.npy` if coordinates are available.
4. **Transforms** (if enabled): apply outlier clipping, interpolation, etc.
5. **Fit scaler** on training portion (chunked/incremental), then transform all data chunk by chunk. Save `data/data_tar/scaler.npz`.
6. **Streaming window**: for each split (train/val/test), read canonical data in overlapping chunks along the time range, generate windowed samples, write shards to `data_splits/{split}/shard_*.npz`.
7. **Write manifest.json** for each split with num_shards, shard_size, shapes.
8. **Update cache** with new hash.

Each step must handle partial failure gracefully (e.g., if canonicalize succeeds but window fails, re-run only from step 6).

---

## Unit Tests

Create:

```text
tests/
├── __init__.py
├── test_discovery.py
├── test_schema_inference.py
├── test_split_policy.py
├── test_split_writer_reader.py
├── test_preprocess.py
├── test_data_quality_review.py
├── test_training_requires_data_review.py
├── test_window.py
├── test_dataset.py
├── test_transformer.py
├── test_convlstm.py                 # graph model
├── test_convlstm2d.py               # grid model
├── test_cnn_lstm.py                 # grid model
├── test_train_step.py
├── test_metrics.py
├── test_cache.py
├── test_config_validator.py
└── test_visualization_gif.py
```

`test_split_policy.py` must verify that preprocessing fails if no confirmed split policy exists.

`test_training_requires_data_review.py` must verify that training fails if the processed-data review has not been confirmed by the user.

---

## Stage Completion Criteria

Stage 2 is complete only when:

1. the full project structure exists;
2. `configs/data.yaml` is generated with the confirmed schema and split policy from Stage 1;
3. `configs/train.yaml` is generated with default training parameters;
4. two models per data_type are implemented (transformer + convlstm for graph; convlstm2d + cnn_lstm for grid);
5. all runner scripts exist, including `run_validate_config.sh`;
6. `scripts/preprocess.py` implements the full data processing orchestration (canonicalize → preprocess → scale → window → shard);
7. all `src/` modules are implemented with clear shape contracts;
8. all tests exist, including `test_preprocess.py`, `test_cache.py`, `test_config_validator.py`;
9. the data review gate exists and can block training until user confirmation.
