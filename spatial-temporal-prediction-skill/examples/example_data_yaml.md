# Example `configs/data.yaml`

```yaml
dataset:
  name: example_graph_dataset

paths:
  raw_dir: /path/to/user/data   # user-provided raw data directory
  canonical_dir: data/data_tar
  split_dir: data/data_splits
  report_dir: reports           # quality reports (separate from data)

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
  node_col: null
  feature_cols: null
  target_cols: null
  lat_col: null              # latitude / y column (optional)
  lon_col: null              # longitude / x column (optional)
  has_coordinates: auto      # auto-detect coordinate columns
  timestamp_format: auto
  node_id_type: auto

graph:
  use_graph: auto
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

transforms:                    # optional preprocessing pipeline
  enabled: false               # set true to enable transform pipeline
  pipeline:
    - name: outlier_clipping
      method: iqr
      factor: 3.0
    - name: interpolate_nan
      method: linear

storage:
  split_backend: sharded_npz     # default: sharded_npz (streaming); alternatives: lazy_index, single_npy (legacy)
  backend_options:
    - sharded_npz                # recommended: streaming, bounded memory
    - lazy_index                 # no data duplication, on-the-fly loading
    - single_npy                 # legacy: small datasets only
    - npz
    - zarr
    - torch_pt
  shard_size: 4096               # samples per shard file

cache:                         # processing cache
  enabled: true
  invalidate: false            # set true to force reprocess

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
  gif_num_nodes: 8
  gif_fps: 4
  node_display_mode: auto       # auto | coordinates | heatmap | selected_nodes

validation:
  strict_shape_check: true
  check_time_order: true
  check_graph_node_consistency: true
  require_data_review_confirmation: true
```
