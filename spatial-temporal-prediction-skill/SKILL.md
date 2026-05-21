# Spatiotemporal Forecasting Skill

## 1. First Interaction

This is the entry point of the skill. The agent must follow the steps below in order.

### 1.1 Explain the Task to the User

Start by explaining what this skill does and the workflow ahead. Say something like:

```text
I'll help you build a complete spatiotemporal forecasting project. The workflow has 6 stages:

1. Data Discovery — I'll scan your raw data, detect whether it's graph-structured (nodes) or grid-structured (raster), infer the schema, and confirm the prediction target and split policy with you.
2. Code Generation — I'll generate a complete Python project codebase with models, data pipeline, and visualization, all pre-configured for your data schema.
3. Data Processing — I'll canonicalize the raw data, apply scaling, generate sliding windows in streaming mode (no memory explosion), and show you a data quality review before training.
4. Model Training — You configure training parameters (model, epochs, learning rate), then launch training.
5. Training Monitoring — I'll monitor training logs, check loss curves, and diagnose issues.
6. Evaluation & Visualization — I'll run predictions, compute metrics, and generate comparison figures and GIFs.

First, I need your raw data to get started.
```

### 1.2 Ask for the Data Path

Then ask:

```text
Please provide the path to your raw data directory.
The data should contain spatiotemporal records with a time dimension and spatial dimensions (nodes or grid).
```

Once the user provides the path, proceed to Stage 1 (Data Discovery).

---

## 2. Skill Reference

The following sections provide technical context for the agent throughout all stages.

### 2.1 Task Definition

The skill supports two data types: **graph** (node-based) and **grid** (raster-based).

```text
historical spatiotemporal series  ->  future spatiotemporal series
```

#### Graph Mode [T, N, C]

```text
X:      [T, N, C]
x:      [B, L_in,  N, C_x]
y:      [B, L_out, N, C_y]
y_hat:  [B, L_out, N, C_y]
```

Where:

| Symbol | Meaning |
|---|---|
| `T` | total number of timestamps |
| `N` | number of nodes / spatial units |
| `C` | number of raw variables |
| `C_x` | number of input variables |
| `C_y` | number of target variables |
| `L_in` | historical input length |
| `L_out` | forecasting horizon |
| `B` | batch size |

#### Grid Mode [T, C, H, W]

```text
X:      [T, C, H, W]
x:      [B, L_in,  C_x, H, W]
y:      [B, L_out, C_y, H, W]
y_hat:  [B, L_out, C_y, H, W]
```

Additional symbols:

| Symbol | Meaning |
|---|---|
| `H` | grid height (rows) |
| `W` | grid width (columns) |
| `C_x` | number of input channels |
| `C_y` | number of target channels |

#### Graph-Specific Information (graph mode only)

```text
adj:        [N, N]
edge_index: [2, E]
edge_attr:  [E, C_e] optional
node_meta:  [N, C_s] optional
```

If node coordinates (latitude/longitude or x/y) are available, they must be stored in `node_meta.npy` as `[N, 2]`. The profiler must detect lat/lon columns in raw data and extract them during canonicalization. If coordinates are unavailable, the visualization falls back to node-index heatmaps or selected-node line plots. Grid data has no graph structure — these files are not generated.

Do not introduce mask logic unless the user explicitly asks for missing-data-aware training or masked metrics.

The skill detects the data type automatically during profiling. For graph mode, nodes may be any spatial unit (sensor, region, road segment, grid cell treated as a node, etc.). Do not assume nodes are physical stations.

A mandatory **data quality review gate** must be inserted between Stage 3 and Stage 4. After data has been processed into train / validation / test splits, the agent must show the user basic data checks, feature mean and standard deviation, and input-target GIF visualizations. Training must not start until the user confirms that the processed data looks correct.

---

## 3. Required Workflow

The agent must follow six stages in order.

### Stage 1: Data Discovery and Schema Confirmation

Use `docs/01_data_flow.md` — Steps 1–2.

The raw data path was already provided in the First Interaction step above. Now scan the directory, profile the files, and interact with the user to confirm the schema and split policy.

Goals:

- Scan the directory and discover data files.
- Profile the dataset: file types, shapes, columns, time range, node count, graph info, coordinate columns.
- Infer candidate schema (time column, node column, feature columns, target columns, lat/lon columns).
- Ask the user to confirm the schema if uncertain.
- Always ask the user how to split train / validation / test.
- Save confirmed `schema.json` and `split_plan.json` to `data/data_tar/`.

This stage does not perform any data transformation. It only gathers information from the raw data and records the user's decisions.

### Stage 2: Codebase Generation

Use `docs/02_code_generation.md`.

Goals:

- Create a complete Python project inside the `codes/` directory, at the same level as the `skill/` directory.
- Build the directory structure under `codes/spatiotemporal_forecasting/`.
- Generate `configs/data.yaml` with the confirmed schema and split policy from Stage 1.
- Implement two default models:
  - `models/transformer.py`
  - `models/convlstm.py`
- Implement all data modules, engine, visualization, runners, and scripts.
- Add test files for data loading, preprocessing, windowing, models, training step, metrics, and visualization.

Because the schema is already known (from Stage 1), the generated code can bake in the correct shapes, column names, and split configuration.

### Stage 3: Data Processing and Quality Review

Use `docs/01_data_flow.md` — Steps 3–6.

Goals:

- Read raw data from the user-provided path.
- Canonicalize raw data into `[T, N, C]` and save to `data/data_tar/` (zarr chunked for large data).
- Optionally apply transform pipeline (outlier clipping, interpolation).
- Fit scaler on the training portion and transform all data.
- Run streaming sliding-window generation → `sharded_npz` in `data_splits/`.
- Write `manifest.json` for each split.
- **Run processed-data quality checks** (shape, NaN/Inf, mean/std, input-target GIFs).
- **Mandatory data quality review gate**: present statistics and GIFs to the user.
- Do not proceed to training until the user confirms.

### Stage 4: Model Training

Use `docs/03_training.md`.

Goals:

- Tell the user where to set training parameters.
- Explain `configs/data.yaml` and `configs/train.yaml`.
- Run config validation before training.
- Explain how to run tests, training, validation, and testing.
- Create a new experiment directory under `outputs/`.
- During training, record `train_loss`, `val_loss`, and all configured train/validation metrics at every epoch.

### Stage 5: Training Monitoring

Use `docs/03_training.md` — section "Training Monitoring (After Launch)".

Goals:

- Monitor `logs/train.log`.
- Monitor `logs/metrics.csv`.
- Check whether `train_loss`, `val_loss`, and all configured metrics are recorded every epoch.
- Check whether loss is finite.
- Check whether training starts normally.
- Check whether loss decreases reasonably.
- Check whether checkpoint files are saved.
- Diagnose common failure cases.

### Stage 6: Evaluation and Visualization

Use `docs/04_evaluation_visualization.md`.

Goals:

- Inspect the latest `outputs/{dataset}_{model}_{date}/` directory.
- Check checkpoints, logs, metrics, predictions, and visualizations.
- Run prediction and testing.
- Save `preds/*.npy`.
- Generate static figures.
- Generate prediction comparison GIFs (coordinate-aware: input | ground truth | prediction).
- If `gif_num_timestamps` is missing, ask the user how many timestamps should form one GIF.

### Data Quality Review Gate

This gate belongs after Stage 3 and before Stage 4.

The agent must run the data review step after preprocessing and before training. The review must include:

- shape checks for `x` and `y` in train / validation / test;
- split range checks to confirm train / validation / test time spans;
- no empty split;
- no future leakage according to the confirmed split policy;
- NaN / Inf checks;
- feature-level mean and standard deviation;
- target-level mean and standard deviation;
- optional min / max / missing-rate summaries;
- input-target GIFs showing historical input and future target sequences.

The generated project must save these artifacts under:

```text
reports/data_quality/
  data_quality_report.json
  split_summary.csv
  feature_stats.csv
  input_target_review.gif
  train_input_target_review.gif
  val_input_target_review.gif
  test_input_target_review.gif
```

The agent must show the statistics and GIF paths to the user and ask:

```text
I have finished preprocessing and generated the data-quality review.
Please check the mean/std table and the input-target GIFs.
Can I proceed to model training?
```

Training is allowed only when:

```yaml
data_review:
  confirmed: true
```

---

## 4. Mandatory Interaction Points

The agent must ask the user before proceeding in the following cases.

### 4.1 Data Type and Schema Confirmation

First, confirm the data type. After profiling, report:

```text
I detected the following structure:
- Data type: graph ([T, N, C])  or  grid ([T, C, H, W])
- Time steps: T = ...
- Spatial dimension: N = ... (graph)  or  H x W = ... (grid)
- Channels/variables: ...
```

Then ask the user to confirm or correct the data type. Once confirmed, **ask the user to specify the prediction target**:

```text
The data has these channels/variables:
  [list all columns/channels with names/indices]

Which ones should the model predict?
(For example: "temp" for graph data, or "channel 0" for grid data)
```

The user's answer determines `target_cols`/`target_channels`. The remaining channels become `feature_cols`/`input_channels`.

For graph data, also confirm node columns and coordinate columns if applicable. Example:

```text
I detected the following candidate schema:
- time column: timestamp
- node column: node_id
- feature columns: temp, humidity, wind_speed
- target columns: temp
- coordinate columns: lat, lon

Please confirm whether this is correct.
```

### 4.2 Split Confirmation

Always ask the user how to split train / validation / test.

Example question:

```text
How should train / validation / test be split?

1. Use official splits already included in the dataset.
2. Split by temporal ratio, e.g., 70% / 10% / 20%.
3. Split by year, e.g., train=2018-2021, val=2022, test=2023.
4. Split by exact date range.
5. Use external index files.
6. Use a custom rule.

Please choose one and provide the required details.
```

Do not silently use 70/10/20.

### 4.3 Processed Data Review Confirmation

After preprocessing, always ask the user to confirm whether the processed train / validation / test data is acceptable.

The agent must show:

```text
1. shape summary
2. split time ranges
3. mean and standard deviation of input variables and target variables
4. input-target GIF visualization paths
```

Example question:

```text
The processed dataset is ready.
I generated feature statistics and input-target GIFs for visual inspection.
Please confirm whether the processed data looks correct.
Should I proceed to model training?
```

Do not start training until the user confirms.

### 4.4 GIF Timestamp Confirmation

If `configs/train.yaml` has:

```yaml
visualization:
  generate_gif: true
  gif_num_timestamps: null
```

Ask:

```text
How many timestamps should be used to form one prediction comparison GIF?
For example: 24, 48, 96.
```

---

## 5. Expected Project Structure

The generated project must follow this structure (relative to the `codes/` directory):

```text
codes/
└── spatiotemporal_forecasting/
    ├── README.md
    ├── requirements.txt
    ├── pyproject.toml
    │
    ├── configs/
    │   ├── data.yaml
    │   └── train.yaml
    │
    ├── data/
    │   ├── data_raw/
    │   │   ├── README.md
    │   │   └── (symlinks or copies of user raw files)
    │   ├── data_tar/
    │   │   ├── data.npy               # canonical data (shape depends on data_type)
    │   │   ├── data.zarr/             # chunked alternative for large data
    │   │   │                            # graph: [T, N, C]; grid: [T, C, H, W]
    │   │   ├── timestamps.npy
    │   │   ├── feature_names.json
    │   │   ├── node_ids.npy           # graph only
    │   │   ├── node_meta.npy          # [N, 2] — graph only, coordinates if available
    │   │   ├── adj.npy                # graph only
    │   │   ├── edge_index.npy         # graph only
    │   │   ├── schema.json            # includes data_type field
    │   │   ├── schema.json
    │   │   ├── profile_report.json
    │   │   ├── split_plan.json
    │   │   ├── scaler.npz
    │   │   └── metadata.json
    │   └── data_splits/
    │       ├── train/
    │       │   ├── manifest.json          # sharded_npz metadata (num_shards, shard_size, shapes)
    │       │   ├── shard_00000.npz        # graph: x[B,L_in,N,C_x] y[B,L_out,N,C_y]
    │       │                          # grid:  x[B,L_in,C_x,H,W] y[B,L_out,C_y,H,W]
    │       │   ├── shard_00001.npz
    │       │   └── ...
    │       ├── val/
    │       │   ├── manifest.json
    │       │   ├── shard_00000.npz
    │       │   └── ...
    │       └── test/
    │           ├── manifest.json
    │           ├── shard_00000.npz
    │           └── ...
    │
    ├── reports/
    │   └── data_quality/
    │       ├── data_quality_report.json
    │       ├── split_summary.csv
    │       ├── feature_stats.csv
    │       ├── input_target_review.gif
    │       ├── train_input_target_review.gif
    │       ├── val_input_target_review.gif
    │       └── test_input_target_review.gif
    │
    ├── runner/
    │   ├── run_profile.sh
    │   ├── run_preprocess.sh
    │   ├── run_data_review.sh
    │   ├── run_validate_config.sh
    │   ├── run_train.sh
    │   ├── run_val.sh
    │   ├── run_test.sh
    │   ├── run_predict.sh
    │   ├── run_visualize.sh
    │   └── run_tests.sh
    │
    ├── scripts/
    │   ├── profile_data.py
    │   ├── preprocess.py
    │   ├── review_data.py
    │   ├── train.py
    │   ├── validate.py
    │   ├── test.py
    │   ├── predict.py
    │   └── visualize.py
    │
    ├── src/
    │   ├── data/
    │   │   ├── __init__.py
    │   │   ├── discovery.py
    │   │   ├── profiler.py
    │   │   ├── schema.py
    │   │   ├── schema_prompt.py
    │   │   ├── validator.py
    │   │   ├── canonicalize.py
    │   │   ├── split.py
    │   │   ├── window.py
    │   │   ├── split_writer.py
    │   │   ├── split_reader.py
    │   │   ├── dataset.py
    │   │   ├── scaler.py
    │   │   ├── quality.py
    │   │   ├── review_gate.py
    │   │   ├── cache.py                # content-addressable processing cache
    │   │   ├── adapters/
    │   │   │   ├── __init__.py          # register_adapter / get_adapter registry
    │   │   │   ├── base.py
    │   │   │   ├── numpy_adapter.py
    │   │   │   ├── csv_adapter.py
    │   │   │   ├── parquet_adapter.py
    │   │   │   ├── hdf_adapter.py
    │   │   │   └── netcdf_adapter.py
    │   │   └── transforms/
    │   │       ├── __init__.py          # Transform base class + compose
    │   │       ├── outlier.py
    │   │       ├── interpolate.py
    │   │       └── normalize.py
    │   ├── models/
    │   │   ├── __init__.py
    │   │   ├── registry.py
    │   │   ├── transformer.py
    │   │   └── convlstm.py
    │   ├── layers/
    │   │   ├── temporal.py
    │   │   ├── graph.py
    │   │   └── embedding.py
    │   ├── engine/
    │   │   ├── trainer.py
    │   │   ├── evaluator.py
    │   │   ├── losses.py
    │   │   ├── metrics.py
    │   │   ├── checkpoint.py
    │   │   └── logger.py
    │   ├── utils/
    │   │   ├── config.py
    │   │   ├── config_validator.py      # cross-check data.yaml + train.yaml
    │   │   ├── seed.py
    │   │   ├── device.py
    │   │   ├── experiment.py
    │   │   └── shape_check.py
    │   └── visualization/
    │       ├── curves.py
    │       ├── prediction_plot.py
    │       ├── gif.py
    │       ├── input_target_gif.py
    │       └── node_map.py
    │
    ├── tests/
    │   ├── __init__.py
    │   ├── test_discovery.py
    │   ├── test_schema_inference.py
    │   ├── test_split_policy.py
    │   ├── test_split_writer_reader.py
    │   ├── test_preprocess.py
    │   ├── test_data_quality_review.py
    │   ├── test_training_requires_data_review.py
    │   ├── test_window.py
    │   ├── test_dataset.py
    │   ├── test_transformer.py
    │   ├── test_convlstm.py
    │   ├── test_train_step.py
    │   ├── test_metrics.py
    │   ├── test_cache.py
    │   ├── test_config_validator.py
    │   └── test_visualization_gif.py
    │
    └── outputs/
        └── {dataset_name}_{model_name}_{YYYYMMDD-HHMMSS}/
            ├── checkpoints/
            ├── logs/
            ├── preds/
            ├── visual/
            ├── figures/
            └── config_snapshot/
```

Training outputs must be created only after the processed data has passed the data review gate.

---

## 6. Output Directory Contract

Each experiment must create:

```text
codes/spatiotemporal_forecasting/outputs/{dataset_name}_{model_name}_{YYYYMMDD-HHMMSS}/
```

The directory name must contain:

- dataset name
- model name
- date/time

Required contents:

```text
checkpoints/
  {model_name}_best.pt
  {model_name}_last.pt

logs/
  train.log              # human-readable per-epoch training process
  metrics.csv            # epoch, train_loss, val_loss, train/val metrics, lr, elapsed_time

preds/
  val_pred.npy
  val_true.npy
  test_pred.npy
  test_true.npy

visual/
  val_comparison.gif
  test_comparison.gif
  prediction_vs_truth.png
  node_result_map.png           # graph mode only
  grid_frame_snapshots.png      # grid mode only

figures/
  loss_curve.png
  metric_curve.png
  prediction_vs_truth_static.png
  comparison.gif
  node_result_visualization.png  # graph mode only
  grid_result_visualization.png  # grid mode only

config_snapshot/
  data.yaml
  train.yaml
```

---

## 7. Model Scope

Models are selected based on `data_type`:

| data_type | Available models | File |
|---|---|---|
| `graph` | `transformer`, `convlstm` | `transformer.py`, `convlstm.py` |
| `grid` | `convlstm2d`, `cnn_lstm` | `convlstm2d.py`, `cnn_lstm.py` |

Rules:

- One model per file.
- Do not put multiple unrelated models in one file.
- Use `src/models/registry.py` for model selection. The registry must reject graph models for grid data and vice versa.

### Graph Model Forward Interface

```python
def forward(self, x, adj=None, edge_index=None, node_features=None, time_features=None):
    """
    x: [B, L_in, N, C_x]
    return:
        y_hat: [B, L_out, N, C_y]
    """
```

`convlstm.py` should implement a graph/node-oriented ConvLSTM-style forecaster, not a raster/grid ConvLSTM.

### Grid Model Forward Interface

```python
def forward(self, x):
    """
    x: [B, L_in, C_x, H, W]
    return:
        y_hat: [B, L_out, C_y, H, W]
    """
```

`convlstm2d.py` implements a spatiotemporal ConvLSTM with 2D convolutions over H×W grids.
`cnn_lstm.py` implements a CNN encoder + LSTM forecaster for grid data.

## 8. Data Split Storage Contract

`data_splits/` must not assume only one `.npy` format.

Supported backends (listed in order of recommendation):

```text
sharded_npz:        (RECOMMENDED DEFAULT)
  shard_00000.npz, shard_00001.npz, ...

lazy_index:
  indices.npy              # window start indices, data loaded on-the-fly

single_npy:         (LEGACY — small datasets only)
  x.npy, y.npy

npz:                (LEGACY — small datasets only)
  samples.npz

zarr:
  samples.zarr/

torch_pt:
  samples.pt
```

### sharded_npz (default)

Generated by the streaming sliding window algorithm: canonical data is read in overlapping time chunks, windowed samples are collected into batches, and each batch is saved as a shard.

```text
Shard file format:
  shard_XXXXX.npz
    Graph: x [B_shard, L_in, N, C_x]  y [B_shard, L_out, N, C_y]
    Grid:  x [B_shard, L_in, C_x, H, W]  y [B_shard, L_out, C_y, H, W]
```

Example `manifest.json`:

```json
{
  "split": "train",
  "backend": "sharded_npz",
  "num_shards": 42,
  "shard_size": 4096,
  "last_shard_size": 2731,
  "x_shape": [174483, 12, 64, 3],   # graph: [total, L_in, N, C_x]  grid: [total, L_in, C_x, H, W]
  "y_shape": [174483, 12, 64, 1],   # graph: [total, L_out, N, C_y]  grid: [total, L_out, C_y, H, W]
  "dtype": "float32",
  "shard_pattern": "shard_*.npz"
}
```

### lazy_index (no data duplication)

The `lazy_index` backend avoids duplicating canonical data into each split. Instead, it stores only window start indices, and `dataset.py` loads the actual windowed data on the fly from `data_tar/` via zarr lazy indexing or memory-mapped numpy.

```json
{
  "split": "train",
  "backend": "lazy_index",
  "canonical_source": "../data_tar/data.zarr",
  "indices_path": "indices.npy",
  "x_shape": [1000, 12, 50, 3],   # graph: [total, L_in, N, C_x]  grid: [total, L_in, C_x, H, W]
  "y_shape": [1000, 12, 50, 1],   # graph: [total, L_out, N, C_y]  grid: [total, L_out, C_y, H, W]
  "dtype": "float32"
}
```

### Legacy backends (single_npy, npz)

These load the full `[T, N, C]` tensor into memory and save all windows at once. Only use them for small, toy-sized datasets.

All dataset readers must load data through `manifest.json`.

---

## 9. Testing Requirements

The generated project must contain unit tests for:

- raw file discovery
- schema inference
- split policy
- split writer and reader
- preprocessing
- sliding-window generation
- dataset loading
- Transformer forward pass (graph)
- ConvLSTM forward pass (graph)
- ConvLSTM2D forward pass (grid)
- CNN-LSTM forward pass (grid)
- one training step
- metrics
- GIF visualization

The split policy test must verify that preprocessing refuses to continue if no user-confirmed split plan exists.

---

## 10. Execution Principle

Never skip stages.

Never make irreversible data-processing decisions without user confirmation.

Never train before:

1. data schema is confirmed or confidently inferred;
2. split policy is confirmed by the user;
3. `data_splits/` is generated;
4. unit tests pass.
