# Stage 6: Evaluation and Visualization

## Goal

After training, inspect outputs, run model prediction, evaluate performance, and generate visualizations.

---

## Input

The latest or user-specified experiment directory:

```text
outputs/{dataset_name}_{model_name}_{YYYYMMDD-HHMMSS}/
```

---

## Step 1: Inspect Output Directory

Check:

```text
checkpoints/
logs/
preds/
visual/
figures/
config_snapshot/
```

Required files:

```text
checkpoints/{model_name}_best.pt
checkpoints/{model_name}_last.pt
logs/train.log
logs/metrics.csv
config_snapshot/data.yaml
config_snapshot/train.yaml
```

---

## Step 2: Run Validation and Testing

Commands:

```bash
bash runner/run_val.sh
bash runner/run_test.sh
```

Testing should load:

```text
checkpoints/{model_name}_best.pt
```

Unless the user asks to evaluate the last checkpoint.

---

## Step 3: Save Predictions

Save:

```text
preds/val_pred.npy
preds/val_true.npy
preds/test_pred.npy
preds/test_true.npy
```

Expected shape (depends on `data_type`):

```text
# Graph mode
val_pred:  [B_val,  L_out, N, C_y]
val_true:  [B_val,  L_out, N, C_y]
test_pred: [B_test, L_out, N, C_y]
test_true: [B_test, L_out, N, C_y]

# Grid mode
val_pred:  [B_val,  L_out, C_y, H, W]
val_true:  [B_val,  L_out, C_y, H, W]
test_pred: [B_test, L_out, C_y, H, W]
test_true: [B_test, L_out, C_y, H, W]
```

---

## Step 4: Generate Static Figures

Save:

```text
figures/loss_curve.png
figures/metric_curve.png
figures/prediction_vs_truth_static.png
figures/node_result_visualization.png   # graph mode only
figures/grid_result_visualization.png   # grid mode only
```

Also save user-facing copies to:

```text
visual/
```

---

## Step 5: Generate Prediction Comparison GIF

The GIF shows a three-panel comparison: input sequence → ground truth output → model prediction, all animating over time. The user can visually assess whether the model's predictions align with the actual targets given the input context.

Input (shapes depend on `data_type`):

```text
# Graph mode
x_input: [B, L_in,  N, C_x]    # model input
y_true:  [B, L_out, N, C_y]    # ground truth output
y_pred:  [B, L_out, N, C_y]    # model prediction

# Grid mode
x_input: [B, L_in,  C_x, H, W]    # model input
y_true:  [B, L_out, C_y, H, W]    # ground truth output
y_pred:  [B, L_out, C_y, H, W]    # model prediction
```

Layout per frame:

```text
[Input frames (L_in)] → [Ground Truth (L_out)] → [Prediction (L_out)]
                                       ↓ time (all panels animate as GIF)
```

Select `K = gif_num_timestamps` frames, then generate:

```text
visual/test_comparison.gif
figures/comparison.gif
```

If `gif_split = both`, also generate:

```text
visual/val_comparison.gif
```

---

## Mandatory GIF Question

If config contains:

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

Do not generate a GIF until `gif_num_timestamps` is set.

---

## Spatial Visualization

Spatial visualization depends on `data_type`. The pipeline must branch at runtime based on `schema.data_type`.

### Graph Mode: With Coordinates (node_meta.npy exists with lat/lon or x/y)

Generate a spatial node map using:

- Matplotlib scatter plot (always available, no extra dependency).
- Cartopy if installed, for proper map projections (longitude/latitude data). If Cartopy is not available, fall back to plain scatter with equal aspect ratio.

The spatial map colors each node by prediction error or predicted value.

### Graph Mode: Without Coordinates

If `node_meta.npy` is missing or contains no coordinate columns, use one of:

```text
1. top-error node line plot (show time series for nodes with highest error)
2. node index heatmap (x-axis = time steps, y-axis = node index, color = value)
3. graph layout visualization (e.g., spring layout on adjacency / edge_index)
```

### Grid Mode: Frame Snapshots

For grid data, there are no nodes or coordinates. Render prediction frames as image panels:

- Use matplotlib `imshow` to display each channel as a 2D image with colorbar.
- Arrange multiple timesteps in a grid layout (rows = timesteps, columns = channels).
- For comparison: show input, ground truth, and prediction side by side.
- Save to `visual/` and `figures/`.

### Implementation Rule

`node_map.py` must check `node_meta.npy` availability at runtime:

```python
import os
import numpy as np

node_meta_path = "data/data_tar/node_meta.npy"
if os.path.exists(node_meta_path):
    coords = np.load(node_meta_path)
    if coords.shape[-1] >= 2 and not np.all(np.isnan(coords)):
        # Mode 1: spatial node map
    else:
        # Mode 2: fallback
else:
    # Mode 2: fallback
```

Do not invent coordinates. If coordinates are absent, always use Mode 2.

### GIF Rendering

The prediction comparison GIF and input-target review GIF must respect the data type:

- **Graph mode**: render node maps for each frame if coordinates available; otherwise heatmaps.
- **Grid mode**: render image frame panels for each timestep using imshow.

---

## Evaluation Metrics

Compute and save metrics:

```text
MAE
MSE
RMSE
MAPE
```

Save summary:

```text
outputs/{experiment}/test_metrics.json
outputs/{experiment}/val_metrics.json
```

---

## Stage Completion Criteria

Stage 6 is complete when:

1. checkpoints are loaded;
2. validation/test predictions are saved;
3. metrics are computed;
4. static figures are generated;
5. prediction comparison GIF is generated or the user is asked for `gif_num_timestamps`;
6. output directory is summarized;
7. visualization matches data_type (node_map for graph, grid_frame for grid).
