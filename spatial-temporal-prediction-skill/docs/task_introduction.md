# Spatiotemporal Forecasting Task Introduction

## 1. Definition

Spatiotemporal forecasting predicts future values across spatial dimensions using historical observations. This skill supports two data types:

- **Graph mode** (`[T, N, C]`): spatial units are represented as nodes (sensors, stations, regions, road segments, administrative units, etc.).
- **Grid mode** (`[T, C, H, W]`): spatial units are arranged on a regular grid (weather reanalysis, satellite imagery, climate model output, etc.).

The task is:

```text
given historical spatiotemporal observations,
predict future spatiotemporal observations.
```

---

## 2. Canonical Tensor Shapes

### Graph Mode: `[T, N, C]`

The canonical raw data tensor is:

```text
X: [T, N, C]
```

Where:

| Symbol | Meaning |
|---|---|
| `T` | number of timestamps |
| `N` | number of nodes / spatial units |
| `C` | number of variables/features |

For supervised forecasting, sliding windows convert `X` into:

```text
x:     [B, L_in,  N, C_x]
y:     [B, L_out, N, C_y]
y_hat: [B, L_out, N, C_y]
```

Where:

| Symbol | Meaning |
|---|---|
| `B` | batch size |
| `L_in` | input history length |
| `L_out` | prediction horizon |
| `C_x` | input feature channels |
| `C_y` | target channels |

### Grid Mode: `[T, C, H, W]`

The canonical raw data tensor is:

```text
X: [T, C, H, W]
```

Where:

| Symbol | Meaning |
|---|---|
| `T` | number of timestamps |
| `C` | number of channels/variables |
| `H` | grid height (rows) |
| `W` | grid width (columns) |

For supervised forecasting, sliding windows convert `X` into:

```text
x:     [B, L_in,  C_x, H, W]
y:     [B, L_out, C_y, H, W]
y_hat: [B, L_out, C_y, H, W]
```

---

## 3. Example

### Graph Mode Example

Given:

```text
X: [8760, 128, 5]
L_in = 24
L_out = 12
input channels = [0, 1, 2, 3, 4]
target channels = [0]
```

One training sample is:

```text
x_i = X[i : i + 24, :, [0, 1, 2, 3, 4]]    # [24, 128, 5]
y_i = X[i + 24 : i + 24 + 12, :, [0]]       # [12, 128, 1]
```

Batch shapes:

```text
x: [B, 24, 128, 5]
y: [B, 12, 128, 1]
y_hat: [B, 12, 128, 1]
```

### Grid Mode Example

Given:

```text
X: [8760, 5, 64, 64]
L_in = 24
L_out = 12
input_channels = [0, 1, 2, 3, 4]
target_channels = [0]
```

One training sample is:

```text
x_i = X[i : i + 24, [0, 1, 2, 3, 4], :, :]    # [24, 5, 64, 64]
y_i = X[i + 24 : i + 24 + 12, [0], :, :]       # [12, 1, 64, 64]
```

Batch shapes:

```text
x: [B, 24, 5, 64, 64]
y: [B, 12, 1, 64, 64]
y_hat: [B, 12, 1, 64, 64]
```

---

## 4. Graph Information (graph mode only)

A graph can be provided using:

```text
adj:        [N, N]
edge_index: [2, E]
edge_attr:  [E, C_e]
```

The graph may represent distance, correlation, road connectivity, hydrological flow, interaction strength, adjacency, learned similarity, or any domain-specific relation.

Node coordinates can be provided as:

```text
node_meta:  [N, 2]   # lat/lon or x/y coordinates per node
```

Coordinates enable spatial visualization (node maps) in the evaluation stage. They are optional — if absent, visualization falls back to heatmaps and line plots. The profiler must detect coordinate columns (lat, lon, x, y, latitude, longitude) in raw data and extract them during canonicalization.

If no graph is provided, the project should still support temporal-only models such as Transformer-based forecasting.

Grid data has no graph structure — adjacency, edge_index, and node_meta are not applicable.

---

## 5. Input Data Forms

The raw user data may appear in different forms.

### 5.1 Tensor Data (Graph)

```text
.npy / .npz
shape = [T, N, C]
```

### 5.2 Tensor Data (Grid)

```text
.npy / .nc / .h5
shape = [T, C, H, W]
```

### 5.3 Long Table

```text
timestamp,node_id,feature_1,feature_2,target
2020-01-01 00:00,A,1.2,3.4,5.6
2020-01-01 00:00,B,2.1,2.2,4.1
```

### 5.4 Variable-Value Long Table

```text
timestamp,node_id,variable,value
2020-01-01 00:00,A,temp,20.1
2020-01-01 00:00,A,humidity,80.5
```

### 5.5 Wide Table

```text
timestamp,A_temp,A_humidity,B_temp,B_humidity
2020-01-01 00:00,20.1,80.5,21.3,77.2
```

### 5.6 Scientific Data

```text
.nc, .h5, .hdf5, zarr
```

The skill must adaptively identify these forms, profile the data, and convert them into the canonical shape:

```text
graph: X: [T, N, C]
grid:  X: [T, C, H, W]
```

---

## 6. Data Split

Train / validation / test split is a scientific decision and must not be guessed silently.

Common split policies include:

| Policy | Example |
|---|---|
| official split | use split files provided by the dataset |
| temporal ratio | train=70%, val=10%, test=20% |
| year range | train=2018-2021, val=2022, test=2023 |
| date range | train=2020-01-01 to 2021-12-31 |
| index file | train_indices.npy, val_indices.npy, test_indices.npy |
| custom rule | user-defined Python function |

The data-flow stage must always ask the user to confirm the split policy before generating `data_splits/`.

---

## 7. Data Storage Optimization

Window samples must be stored on disk, not kept in memory. The pipeline supports two main storage strategies:

### sharded_npz (recommended default)

Generated by streaming sliding window: canonical data is read in overlapping time chunks, windowed samples are batched, and each batch is saved as a shard file. Memory usage is bounded by chunk size, not total data size.

Graph mode:

```text
data_tar/data.zarr  [T, N, C]      # canonical data, chunked on disk
  → data_splits/train/shard_00000.npz   x: [4096, L_in, N, C_x], y: [4096, L_out, N, C_y]
  → data_splits/train/shard_00001.npz
  → ...
```

Grid mode:

```text
data_tar/data.zarr  [T, C, H, W]      # canonical data, chunked on disk
  → data_splits/train/shard_00000.npz   x: [4096, L_in, C_x, H, W], y: [4096, L_out, C_y, H, W]
  → data_splits/train/shard_00001.npz
  → ...
```

During training, PyTorch Dataset loads one shard at a time — only `[shard_size, L_in, ...]` in memory at any moment.

### lazy_index (alternative for minimum storage)

Only window start indices are stored. The dataset loader reads data on-demand from `data_tar/` via zarr lazy indexing. Useful when storage is extremely limited.

```text
data_tar/data.zarr  [T, ...]       # canonical (graph or grid)
  → data_splits/train/indices.npy   [B_train]   # only indices, no data copy
```

### Legacy

`single_npy` / `npz` backends load all windows into memory and save as single files. Only for toy datasets.

The choice must be documented in `manifest.json`.

## 8. Metrics

Default regression metrics:

```text
MAE
MSE
RMSE
MAPE
```

For most physical variables, MAE and RMSE should be reported in the original physical scale after inverse normalization.

MAPE should be used carefully when target values may be close to zero.

---

## 9. Visualization

The project should produce:

```text
loss_curve.png
metric_curve.png
prediction_vs_truth_static.png
comparison.gif
```

Graph mode additionally produces:

```text
node_result_visualization.png
```

Grid mode additionally produces:

```text
grid_result_visualization.png
```

The prediction comparison GIF should show input sequence, ground truth, and model prediction side by side over time.

Input to GIF generation (graph):

```text
y_pred: [B, L_out, N, C_y]
y_true: [B, L_out, N, C_y]
```

Input to GIF generation (grid):

```text
y_pred: [B, L_out, C_y, H, W]
y_true: [B, L_out, C_y, H, W]
```

The sample-time dimension may be flattened:

```text
frames: [K, N_vis, C_y]   # graph: K timesteps, N_vis nodes
frames: [K, C_y, H, W]    # grid:  K timesteps, C_y channels
```

Where `K` is controlled by `gif_num_timestamps`.

If `gif_num_timestamps` is not configured, ask the user how many timestamps should form one GIF.

---

## Processed Data Review Gate

Before training, the processed data must be reviewed by the user. This review happens after raw data has been converted into canonical samples and before model training begins.

The review must include:

```text
canonical X shape: [T, N, C] (graph) or [T, C, H, W] (grid)
input sample shape
target sample shape
train / validation / test time ranges
feature-level mean and standard deviation
target-level mean and standard deviation
input-target GIF visualizations
```

The input-target GIF is used to verify that historical input frames and future target frames are temporally aligned. Training should only continue after the user confirms that the processed data looks correct.
