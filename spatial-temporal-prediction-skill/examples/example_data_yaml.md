# Example `configs/data.yaml`

The `data_type` field must be set to `"graph"` or `"grid"` after user confirmation (Stage 1).

### Graph Mode Example

```yaml
dataset:
  name: example_graph_dataset
  data_type: graph                       # graph: [T, N, C]

paths:
  raw_dir: /path/to/user/data            # user-provided raw data directory
  canonical_dir: data/data_tar
  split_dir: data/data_splits
  report_dir: reports                    # quality reports (separate from data)

auto_detect:
  enabled: true
  allowed_file_types:
    - npy
    - npz
    - csv
    - parquet
    - h5
    - hdf5
    - nc
    - zarr

schema:
  confirmed: false
  time_col: null
  node_col: null                         # graph only
  feature_cols: null
  target_cols: null
  lat_col: null                          # graph only, latitude / y column (optional)
  lon_col: null                          # graph only, longitude / x column (optional)
  has_coordinates: auto                  # auto-detect coordinate columns
  timestamp_format: auto
  node_id_type: auto

graph:                                   # graph only
  adj_path: data/data_tar/adj.npy
  edge_index_path: data/data_tar/edge_index.npy
  node_meta_path: data/data_tar/node_meta.npy

split:
  require_user_confirmation: true
  confirmed: false
  policy: null
  options:
    - official
    - temporal_ratio
    - year_range
    - date_range
    - index_file
    - custom
  temporal_ratio:
    train: null
    val: null
    test: null
  year_range:
    train: null
    val: null
    test: null
  date_range:
    train: null
    val: null
    test: null
  index_file:
    train: null
    val: null
    test: null

window:
  input_length: 12
  output_length: 12
  stride: 1
  input_channels: auto
  target_channels: auto

normalization:
  enabled: true
  method: standard
  fit_on: train

transforms:                              # optional preprocessing pipeline
  enabled: false                         # set true to enable transform pipeline
  pipeline:
    - name: outlier_clipping
      method: iqr
      factor: 3.0
    - name: interpolate_nan
      method: linear

storage:
  split_backend: sharded_npz             # default: sharded_npz (streaming); alternatives: lazy_index, single_npy (legacy)
  shard_size: 4096                       # samples per shard file

cache:                                   # processing cache
  enabled: true
  invalidate: false                      # set true to force reprocess

data_review:
  required_before_training: true
  confirmed: false
  report_dir: reports/data_quality
  show_feature_stats: true
  stats_file: reports/data_quality/feature_stats.csv
  generate_input_target_gif: true
  gif_file: reports/data_quality/input_target_review.gif
  gif_split: train
  gif_num_examples: 3
  gif_num_nodes: 8                       # graph only: limit nodes in GIF
  gif_fps: 4
  node_display_mode: auto                # graph only: auto | coordinates | heatmap | selected_nodes

validation:
  strict_shape_check: true
  check_time_order: true
  check_graph_node_consistency: true     # graph only
  require_data_review_confirmation: true
```

### Grid Mode Example

```yaml
dataset:
  name: example_grid_dataset
  data_type: grid                        # grid: [T, C, H, W]

paths:
  raw_dir: /path/to/user/grid_data
  canonical_dir: data/data_tar
  split_dir: data/data_splits
  report_dir: reports

auto_detect:
  enabled: true
  allowed_file_types:
    - npy
    - npz
    - nc
    - h5
    - hdf5
    - zarr

schema:
  confirmed: false
  time_col: null
  feature_cols: null                     # input channels
  target_cols: null                      # target channels
  timestamp_format: auto
  # No graph fields: node_col, lat_col, lon_col not needed for grid data

split:
  require_user_confirmation: true
  confirmed: false
  policy: null
  options:
    - official
    - temporal_ratio
    - year_range
    - date_range
    - index_file
    - custom

window:
  input_length: 12
  output_length: 12
  stride: 1
  input_channels: auto                   # indices into C axis
  target_channels: auto                  # indices into C axis

normalization:
  enabled: true
  method: standard
  fit_on: train

storage:
  split_backend: sharded_npz
  shard_size: 4096

cache:
  enabled: true
  invalidate: false

data_review:
  required_before_training: true
  confirmed: false
  report_dir: reports/data_quality
  show_feature_stats: true
  stats_file: reports/data_quality/feature_stats.csv
  generate_input_target_gif: true
  gif_file: reports/data_quality/input_target_review.gif
  gif_split: train
  gif_num_examples: 3
  gif_fps: 4

validation:
  strict_shape_check: true
  check_time_order: true
  require_data_review_confirmation: true
```
