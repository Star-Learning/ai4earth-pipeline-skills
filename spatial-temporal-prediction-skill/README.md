# Spatiotemporal Forecasting Skill Package

This package contains a main `SKILL.md` and staged documentation for building a graph-oriented spatiotemporal forecasting workflow with AI coding agents.

## Files

```text
SKILL.md
docs/task_introduction.md
docs/01_data_flow.md
docs/02_code_generation.md
docs/03_training.md
docs/04_evaluation_visualization.md
examples/example_data_yaml.md
examples/example_train_yaml.md
examples/example_runner_commands.md
```

## Recommended Usage

Give `SKILL.md` to the coding agent as the main instruction file.

Keep `docs/` as referenced stage documents.

Use `examples/` as configuration templates.


## Workflow Note

After preprocessing, the workflow must run a data-quality review gate before training. The review shows shape checks, mean/std tables, and input-target GIFs. Training may continue only after the user confirms the processed data.


## Training Logging Requirement

Every generated project must record `train_loss`, `val_loss`, and all configured train/validation metrics at every epoch in `outputs/{dataset}_{model}_{date}/logs/metrics.csv`. A readable epoch summary must also be written to `outputs/{dataset}_{model}_{date}/logs/train.log`.
