# Example `configs/train.yaml`

```yaml
model:
  name: transformer
  input_dim: auto
  output_dim: auto
  hidden_dim: 128
  num_layers: 3
  dropout: 0.1

transformer:
  n_heads: 4
  dim_feedforward: 256
  use_node_embedding: true
  use_time_embedding: true

convlstm:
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
  gif_node_mode: auto
  gif_num_nodes: 8
  static_num_examples: 5
```
