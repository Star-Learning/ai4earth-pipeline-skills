# Example Runner Commands

## Stage 1: Data Discovery

### 1. Profile raw data

```bash
bash runner/run_profile.sh
```

This scans the user-provided raw data directory (from `configs/data.yaml` `paths.raw_dir`), profiles the files, and proposes schema and split candidates.

### 2. Confirm schema and split

The agent interacts with the user to confirm:
- schema (time_col, node_col, feature_cols, target_cols, lat_col, lon_col);
- split policy (temporal, random, sequential, etc.).

After confirmation, `schema.json` and `split_plan.json` are saved to `data/data_tar/`.

Stage 1 must complete before code generation so the generated code reflects the confirmed schema.

---

## Stage 2: Code Generation

Code generation is performed by the agent, not by runner scripts. The agent reads `schema.json` and `split_plan.json` from Stage 1 and generates the full project codebase under `codes/spatiotemporal_forecasting/` with pre-filled configs.

No runner commands are used in this stage.

---

## Stage 3: Data Processing

### 3. Preprocess

```bash
bash runner/run_preprocess.sh
```

Reads raw data, canonicalizes to `data/data_tar/`, applies transforms, fits scaler, generates sliding windows, writes sharded npz files to `data/data_splits/`.

Requires:
- schema is confirmed;
- split policy is confirmed;
- `configs/data.yaml` has `schema.confirmed: true`;
- `configs/data.yaml` has `split.confirmed: true`.

### 4. Review processed data before training

```bash
bash runner/run_data_review.sh
```

This generates:

```text
reports/data_quality/feature_stats.csv
reports/data_quality/data_quality_report.json
reports/data_quality/input_target_review.gif
```

The user must confirm the data review before training proceeds.

---

## Stage 4: Training

### 5. Validate config consistency

```bash
bash runner/run_validate_config.sh
```

This cross-checks `configs/data.yaml` and `configs/train.yaml` for consistency:
- window.input_channels == model.input_dim  
- window.target_channels == model.output_dim  
- dataset.name matches experiment naming  
- storage backend is valid  

### 6. Run unit tests

```bash
bash runner/run_tests.sh
```

### 7. Train

```bash
bash runner/run_train.sh
```

### 8. Validate

```bash
bash runner/run_val.sh
```

### 9. Test

```bash
bash runner/run_test.sh
```

---

Monitoring is done during training by inspecting live logs and metrics — no specific runner command.

---

## Stage 5: Evaluation and Visualization

### 10. Predict

```bash
bash runner/run_predict.sh
```

### 11. Visualize

```bash
bash runner/run_visualize.sh
```

Generates static figures, prediction comparison GIF (input | ground truth | prediction), and node visualizations.

---

## Recommended Full Workflow

```bash
# === Stage 1: Data Discovery ===
bash runner/run_profile.sh
# confirm schema and split (interactive)

# === Stage 2: Code Generation ===
# (agent generates codebase with confirmed schema)

# === Stage 3: Data Processing ===
bash runner/run_preprocess.sh
bash runner/run_data_review.sh
# confirm data quality review

# === Stage 4: Training (with monitoring) ===
bash runner/run_validate_config.sh
bash runner/run_tests.sh
bash runner/run_train.sh
bash runner/run_val.sh
bash runner/run_test.sh
# (agent monitors live training logs)

# === Stage 5: Evaluation and Visualization ===
bash runner/run_predict.sh
bash runner/run_visualize.sh
```
