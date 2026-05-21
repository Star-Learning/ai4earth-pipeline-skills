# Stage 4: Model Training

## Goal

Train a selected forecasting model after data processing is complete.

This stage begins only after:

1. `data/data_tar/` exists;
2. `data/data_splits/` exists;
3. each split has `manifest.json` with sharded_npz or other valid backend;
4. processed-data review artifacts exist under `reports/data_quality/`;
5. the user has confirmed the processed data;
6. `configs/data.yaml` has `data_review.confirmed: true`;
7. data loading tests pass;
8. config validation passes (`run_validate_config.sh`).

---

## Configuration Files

The user sets parameters in:

```text
configs/data.yaml
configs/train.yaml
```

### `configs/data.yaml`

Controls:

```text
dataset name
data type (graph / grid)
raw data directory
canonical data directory
split directory
schema
split policy
input length
output length
input channels
target channels
storage backend
normalization
graph file paths (graph mode only)
```

### `configs/train.yaml`

Controls:

```text
model name
epochs
batch size
learning rate
weight decay
optimizer
scheduler
loss
metrics
device
seed
output directory
visualization options
```

---

## Tell the User Where to Set Parameters

Before training, tell the user:

```text
You can set the main training parameters in configs/train.yaml:

- model.name: depends on data_type
  - graph: transformer, convlstm
  - grid:  convlstm2d, cnn_lstm
- train.epochs
- train.batch_size
- train.learning_rate
- train.weight_decay
- train.loss
- train.device
- visualization.generate_gif
- visualization.gif_num_timestamps

You can set data parameters in configs/data.yaml:

- dataset.name
- window.input_length
- window.output_length
- window.input_channels
- window.target_channels
- split.policy
- split.confirmed
```

---

## Required Commands

### Validate config consistency first

```bash
bash runner/run_validate_config.sh
```

This cross-checks `configs/data.yaml` and `configs/train.yaml`:
- window.input_channels matches model.input_dim
- window.target_channels matches model.output_dim
- model selection matches data_type (graph models for graph data, grid models for grid data)
- storage backend is valid
- data_review.confirmed is true

### Run tests

```bash
bash runner/run_tests.sh
```

`run_tests.sh` must include a test that fails training when `data_review.confirmed` is false.

### Train

```bash
bash runner/run_train.sh
```

### Validate

```bash
bash runner/run_val.sh
```

### Test

```bash
bash runner/run_test.sh
```

---

## Experiment Directory

Each training run must create:

```text
outputs/{dataset_name}_{model_name}_{YYYYMMDD-HHMMSS}/
```

Example:

```text
outputs/metr_la_transformer_20260519-142355/
```

This directory must contain:

```text
checkpoints/
logs/
preds/
visual/
figures/
config_snapshot/
```

---

## Checkpoints

Save:

```text
checkpoints/{model_name}_best.pt
checkpoints/{model_name}_last.pt
```

The best checkpoint should be selected according to validation loss unless otherwise configured.

---

## Logs

Save:

```text
logs/train.log
logs/metrics.csv
```

`train.log` records the training process.

`metrics.csv` records epoch-level values. It must record training loss, validation loss, and every configured metric for both train and validation splits.

Required default columns:

```text
epoch
train_loss
val_loss
train_mae
val_mae
train_mse
val_mse
train_rmse
val_rmse
train_mape
val_mape
learning_rate
elapsed_time
best_val_loss
```

If `eval.metrics` is changed in `configs/train.yaml`, the CSV schema must automatically add columns using the pattern:

```text
train_{metric_name}
val_{metric_name}
```

For example, if `eval.metrics=[mae, rmse, smape]`, the file must contain `train_mae`, `val_mae`, `train_rmse`, `val_rmse`, `train_smape`, and `val_smape`.

---

## Training Loop Requirements

The training code must:

1. load config files;
2. create experiment directory;
3. copy config snapshots;
4. set random seed;
5. build dataset and dataloader from `manifest.json`;
6. build model from registry;
7. check input and output shapes (graph: [B,L_in,N,C_x]/[B,L_out,N,C_y]; grid: [B,L_in,C_x,H,W]/[B,L_out,C_y,H,W]);
8. run training;
9. run validation each epoch;
10. compute and record training loss every epoch;
11. run validation every epoch and record validation loss;
12. compute and record all configured train/validation metrics every epoch;
13. save last checkpoint every epoch;
14. save best checkpoint when validation loss improves;
15. write both human-readable `.log` and machine-readable `.csv`.

---

## Per-Epoch Logging Contract

At the end of every epoch, the training code must append one row to `logs/metrics.csv` and one readable summary line to `logs/train.log`.

Example `train.log` line:

```text
Epoch 003/100 | train_loss=0.4213 | val_loss=0.4389 | val_mae=0.4389 | val_rmse=0.6124 | val_mape=12.35 | lr=0.00098
```

The logger must flush after each epoch so that training can be monitored while it is running.

---

## Training Monitoring (After Launch)

After training is launched, monitor these aspects:

### 1. Startup

Log should contain: `config loaded`, `dataset loaded`, `model initialized`, `training started`, `epoch 1 started`.

If training fails before epoch 1, check: config paths, missing `manifest.json`, tensor shape errors, graph-node mismatch (graph mode), grid H/W mismatch (grid mode), CUDA errors, missing packages, data_type/model mismatch.

### 2. Loss Validity

Loss must be finite — no NaN, Inf, or explosion. Danger signals:

```text
train_loss = nan, val_loss = nan
train_loss rapidly increases
gradient norm extremely large
```

Fixes: lower learning rate, enable gradient clipping, check normalization/target channels, verify input-target alignment.

### 3. Loss Trend

Normal: `train_loss` decreases early, `val_loss` decreases or stabilizes.

**Loss not decreasing**: LR too low/high, model too small, wrong target, data not normalized, bad window config, data_type/model mismatch (e.g., using graph model on grid data).

**Training loss decreases but validation loss increases**: overfitting, distribution shift. Fixes: increase dropout, reduce model size, use weight decay, early stopping, add more data.

### 4. Checkpoints

Verify `checkpoints/{model_name}_best.pt` and `{model_name}_last.pt` exist. If missing: training may not have reached validation, checkpoint saving failed, or val metric is NaN.

### 5. Metrics CSV

`logs/metrics.csv` must have one row per epoch with columns: `epoch, train_loss, val_loss, train_mae, val_mae, train_mse, val_mse, train_rmse, val_rmse, train_mape, val_mape, learning_rate, elapsed_time, best_val_loss`.

Check for: missing/repeated epochs, NaN values, missing validation rows, zero learning rate.

### 6. Monitoring Summary

Report:

```text
Training status: normal / abnormal / uncertain
Epochs completed: ...
Best val_loss: ...
Latest train_loss / val_loss: ...
Checkpoint status: ...
Recommended next action: ...
```

---

## Stage Completion Criteria

Stage 4 is complete when:

1. training starts successfully;
2. per-epoch logs and metrics are written;
3. checkpoints are saved;
4. loss behavior is classified as normal or diagnosed;
