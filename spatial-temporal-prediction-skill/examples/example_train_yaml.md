# Example `configs/train.yaml`

Model selection must match `data_type` in `configs/data.yaml`:

| `data_type` | Valid Models |
|---|---|
| `graph` | `transformer`, `convlstm` |
| `grid` | `convlstm2d`, `cnn_lstm` |

### Graph Model Config

```yaml
model:
  name: transformer                      # graph: transformer | convlstm
  input_dim: auto
  output_dim: auto
  hidden_dim: 128
  num_layers: 3
  dropout: 0.1

transformer:                             # graph: transformer options
  n_heads: 4
  dim_feedforward: 256
  use_node_embedding: true
  use_time_embedding: true

convlstm:                                # graph: convlstm options
  hidden_dim: 128
  num_layers: 2
  graph_conv: true
  dropout: 0.1

train:
  epochs: 100
  batch_size: 32
  learning_rate: 0.001
  weight_decay: 0.0001
  optimizer: adamw
  scheduler: cosine
  loss: mae
  gradient_clip_norm: 5.0
  device: cuda
  seed: 42
  num_workers: 4
  early_stopping:
    enabled: true
    patience: 20
    monitor: val_loss
    mode: min

eval:
  metrics:
    - mae
    - mse
    - rmse
    - mape
  inverse_transform: true

output:
  root_dir: outputs
  experiment_name: auto
  save_best: true
  save_last: true
  save_config_snapshot: true

logging:
  log_interval: 20
  log_file: train.log
  metrics_file: metrics.csv
  record_train_loss: true
  record_val_loss: true
  record_train_metrics: true
  record_val_metrics: true
  flush_each_epoch: true

visualization:
  enable: true
  generate_gif: true
  gif_num_timestamps: null
  gif_fps: 4
  gif_split: test
  gif_node_mode: auto                   # graph only
  gif_num_nodes: 8                      # graph only
  static_num_examples: 5
```

### Grid Model Config

```yaml
model:
  name: convlstm2d                       # grid: convlstm2d | cnn_lstm
  input_dim: auto
  output_dim: auto
  hidden_dim: 64
  num_layers: 3
  dropout: 0.1

convlstm2d:                              # grid: convlstm2d options
  hidden_dim: [64, 64, 64]
  kernel_size: 3
  num_layers: 3
  batch_first: true
  bias: true

cnn_lstm:                                # grid: cnn-lstm options
  cnn_hidden_channels: [32, 64, 128]
  cnn_kernel_sizes: [3, 3, 3]
  cnn_pool_kernel: 2
  lstm_hidden_dim: 128
  lstm_num_layers: 2

train:
  epochs: 100
  batch_size: 32
  learning_rate: 0.001
  weight_decay: 0.0001
  optimizer: adamw
  scheduler: cosine
  loss: mae
  gradient_clip_norm: 5.0
  device: cuda
  seed: 42
  num_workers: 4
  early_stopping:
    enabled: true
    patience: 20
    monitor: val_loss
    mode: min

eval:
  metrics:
    - mae
    - mse
    - rmse
    - mape
  inverse_transform: true

output:
  root_dir: outputs
  experiment_name: auto
  save_best: true
  save_last: true
  save_config_snapshot: true

logging:
  log_interval: 20
  log_file: train.log
  metrics_file: metrics.csv
  record_train_loss: true
  record_val_loss: true
  record_train_metrics: true
  record_val_metrics: true
  flush_each_epoch: true

visualization:
  enable: true
  generate_gif: true
  gif_num_timestamps: null
  gif_fps: 4
  gif_split: test
  static_num_examples: 5
```
