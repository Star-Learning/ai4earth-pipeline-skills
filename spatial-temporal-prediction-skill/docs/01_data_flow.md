# Data Discovery and Processing Pipeline

**This document spans two stages:**

| Stage | Steps | What Happens |
|---|---|---|
| **Stage 1** | Steps 1–2 | Profile data, confirm schema + split. Done by the agent interactively. |
| **Stage 3** | Steps 3–6 | Cache, canonicalize, scale, streaming window, quality review. Done via generated scripts. |

---

## Input Directory

The raw data path was provided in the First Interaction step. During Stage 1 the agent holds the path in context (no configs exist yet); from Stage 3 onward the path is read from `configs/data.yaml`.

---

## Part 1: Data Discovery (Stage 1)

*Runs before code generation. The agent does this manually — no scripts exist yet.*

### Step 1: Discover and Profile

List files in the raw data directory, identify candidates (`.npy`, `.csv`, `.parquet`, `.hdf5`, `.nc`, `.zarr`). For each candidate inspect: shape, columns, time range, temporal frequency, missing values, coordinate columns.

**Detect data type:**

| Shape | Data Type | Description |
|---|---|---|
| 4D `(T, C, H, W)` | `grid` | Gridded/raster data (e.g., weather reanalysis, satellite imagery) |
| 3D+node_col `(T, N, C)` | `graph` | Node-based data (e.g., sensors, stations, administrative units) |

- For **grid** data: record `H` (height), `W` (width), `C` (channels). No graph artifacts (adj, edge_index, node_ids).
- For **graph** data: record `N` (node count). Detect node column, coordinate columns (lat/lon or x/y), and graph files (adj, edge_index) if available.

Save findings:

```text
data/data_tar/profile_report.json
```

### Step 2: Schema and Split Confirmation

Infer candidate schema:

| Field | Description |
|---|---|
| `data_type` | `"graph"` or `"grid"` — detected during profiling |
| `time_col` | timestamp column name |
| `node_col` | node identifier column (graph only) |
| `feature_cols` | input variable columns / channels |
| `target_cols` | target variable columns / channels |
| `lat_col` / `lon_col` | coordinate columns (graph only, if available) |

Supported data layouts: `[T, N, C]` tensor (graph), `[T, C, H, W]` tensor (grid), long table (`timestamp, node, feat, ...`), wide table (node-named columns), or multi-dim scientific formats.

**Ask the user to specify the prediction target.** After profiling, list all available channels/variables and ask:

```text
The data has these channels/variables:
  [list all columns/channels with names/indices]

Which ones should the model predict?
```

The answer determines `target_cols`. Remaining channels become `feature_cols`.

Then ask the user to confirm the full schema. For graph data, also confirm node and coordinate columns.

Finally, always ask how to split train/val/test:

```text
Options: official splits, temporal ratio, year range, exact dates, external indices, custom rule.
```

Save both confirmations:

```text
data/data_tar/schema.json
data/data_tar/split_plan.json
```

### Stage 1 Completion

Stage 1 is complete when: schema confirmed, split plan confirmed, both saved to `data/data_tar/`.

---

## Part 2: Data Processing (Stage 3)

*Runs after code generation (Stage 2). All steps use the generated runner scripts.*

### Step 3: Cache Check and Canonicalize

**Cache check** (`run_preprocess.sh`): Compute hash of (raw_dir, schema, split policy, window params, normalization, storage backend, shard_size, transforms). If HIT, skip processing and reuse existing `data_tar/` + `data_splits/`.

**Canonicalize**: Read raw data in chunks, write to canonical format.

The output depends on `data_type`:

- **Graph** (`[T, N, C]`): chunk along T axis, write `[T, N, C]`. Extract node_ids and node_meta if available.
- **Grid** (`[T, C, H, W]`): chunk along T axis, write `[T, C, H, W]`. No graph artifacts.

```text
data/data_tar/data.zarr/        # chunked along T axis
data/data_tar/timestamps.npy
data/data_tar/feature_names.json
data/data_tar/node_ids.npy       # graph only
data/data_tar/node_meta.npy      # [N, 2] — graph only, coordinates if available
```

For large data, always use zarr with chunking (e.g., `chunks=(1024, N, C)` for graph, `chunks=(1024, C, H, W)` for grid).

### Step 4: Transform and Scale

**Optional transforms** (if enabled in `configs/data.yaml`): outlier clipping, NaN interpolation — applied via `compose()` pipeline before scaling.

**Scaling** (`run_preprocess.sh`): Fit scaler on training portion only, using chunked/incremental methods (Welford's algorithm or random-sample estimation). Never load the full training set into memory.

- **Graph**: compute per-node per-channel mean/std over `[T, N, C]`, producing `[N, C]` statistics.
- **Grid**: compute per-channel mean/std over `[T, C, H, W]`, producing `[C]` statistics (per-channel, spatial dimensions pooled).

Save:

```text
data/data_tar/scaler.npz
```

### Step 5: Streaming Window and Sharded Storage

This is the most memory-critical step. Generate sliding windows in streaming fashion — read canonical data in overlapping time chunks, produce windows, write shards immediately.

For each split, given time range `[start, end)`:

```python
chunk_step = shard_size * stride
chunk_size = chunk_step + L_in + L_out

for chunk_start in range(start, end - L_in - L_out + 1, chunk_step):
    chunk = data[chunk_start : min(chunk_start + chunk_size, end)]
    for t in range(0, len(chunk) - L_in - L_out + 1, stride):
        if data_type == "graph":
            x = chunk[t:t+L_in,  :, input_channels]    # [L_in, N, C_x]
            y = chunk[t+L_in:t+L_in+L_out, :, target_channels]  # [L_out, N, C_y]
        elif data_type == "grid":
            x = chunk[t:t+L_in,  input_channels, :, :]  # [L_in, C_x, H, W]
            y = chunk[t+L_in:t+L_in+L_out, target_channels, :, :]  # [L_out, C_y, H, W]
        buffer.append((x, y))
        if len(buffer) >= shard_size:
            write_shard(split, shard_idx, buffer)
            shard_idx += 1; buffer = []
    # chunk freed from memory
write_shard(split, shard_idx, buffer)  # flush remaining
write_manifest(split, total_samples, shard_idx, shard_size)
```

Memory bound rule: `chunk_size × spatial_dim × channels × 4 < 2 GB` (where spatial_dim = N for graph, H×W for grid). For very large data, reduce `shard_size` or use `lazy_index` backend.

**Output** per split (shapes depend on `data_type`):

```text
data_splits/{split}/
  shard_00000.npz    # graph: x[B,L_in,N,C_x] y[B,L_out,N,C_y]
                     # grid:  x[B,L_in,C_x,H,W] y[B,L_out,C_y,H,W]
  shard_00001.npz    ...
  manifest.json      # {split, backend, num_shards, shard_size, x_shape, y_shape, ...}
```

Supported backends: `sharded_npz` (default/recommended), `lazy_index` (zero-copy, for very large N), `single_npy`/`npz` (legacy).

### Step 6: Data Quality Review

**Validate** (`run_data_review.sh`): Check shapes, no empty splits, no NaN/Inf, correct time ordering, no future leakage, graph shape matches N.

**Statistics**: Compute per-feature mean/std incrementally across shards (never load all shards). Save:

```text
reports/data_quality/feature_stats.csv
reports/data_quality/data_quality_report.json
```

**Input-target GIFs**: Generate side-by-side comparison GIFs. Left panel shows input frames evolving over time, right panel shows corresponding target frames. This visual alignment check confirms the sliding window is correct — input and target should form a continuous temporal sequence.

```text
Layout: [Input frames (L_in timesteps)] | [Target frames (L_out timesteps)]
        ↓ time                            ↓ time
        (both panels animate as GIF)
```

```text
reports/data_quality/input_target_review.gif
reports/data_quality/train_input_target_review.gif
reports/data_quality/val_input_target_review.gif
reports/data_quality/test_input_target_review.gif
```

Coordinate-aware rendering depends on `data_type`:

- **Graph**: if `node_meta.npy` exists, draw spatial node maps; otherwise heatmaps or selected-node line plots.
- **Grid**: render frames as image snapshots (matplotlib imshow) with colorbars.

All visualizations are saved under `reports/data_quality/`.

**Mandatory user confirmation**: Show shapes, statistics, and GIF paths. Ask:

```text
The processed data is ready. Please check the statistics and input-target GIFs.
Can I proceed to model training?
```

Training must not start until `data_review.confirmed: true` in `configs/data.yaml`.

### Stage 3 Completion

Stage 3 is complete when: canonical data generated, shards + manifests written, quality checks pass, user confirms.
