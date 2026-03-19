# Task And Checkpoint Contract V1

## Scope

This document defines the run-time contract for:

- data/task schema (`outputs/task_contract.json`)
- checkpoint schema (`checkpoints/manifest.json`)

The policy is:

- new runs must generate contract artifacts
- historical runs are compatible without backfilling
- default behavior is warning-compatible (non-blocking)

## Task Contract (`outputs/task_contract.json`)

Generated for every new run by `experiments/train.py`.

Required fields:

- `contract_version`: fixed `v1`
- `data_source`
- `task`
- `risk_semantics`
- `split_mode`
- `test_condition_id`
- `val_condition_id`
- `cwru_input_mode`
- `cwru_harmonic_orders`
- `cwru_harmonic_bandwidth_hz`
- `multi_heads`
- `label_schema`
- `warnings`

Field semantics:

- `multi_heads`:
  - `risk`: whether risk head is part of this run task definition
  - `fault`: whether fault head is part of this run task definition
  - `condition_aux`: whether condition auxiliary head is enabled
- `label_schema`:
  - `risk_binary_definition`: risk label semantics
  - `fault_label_definition`: fault label class semantics
  - `condition_id_definition`: operating-condition identifier semantics
- `warnings`:
  - warning-compatible schema issues detected at run time
  - all warning logs use `[CONTRACT_WARN]` prefix

## Data Schema Checks (Runtime, Warning-Compatible)

For CWRU and `sound_api_cache`, lightweight checks run before dataloader returns.

Core fields:

- `domain_id`
- `condition_id`
- task-dependent core label:
  - risk tasks: `risk_binary`
  - fault/classification tasks: `fault_label`

Behavior:

- if field exists: continue
- if field missing: emit `[CONTRACT_WARN]` and continue
- warning is recorded into task contract `warnings`

## Checkpoint Manifest (`checkpoints/manifest.json`)

Generated whenever best checkpoint is updated.

Required fields:

- `manifest_version`: fixed `v1`
- `created_at`
- `run_name`
- `task`
- `data_source`
- `model_signature`
- `head_signature`
- `contract_ref`

Field semantics:

- `model_signature`:
  - `model_scale`
  - `embedding_dim`
  - `head_dropout`
- `head_signature`:
  - `task_head_name`
  - `condition_aux`
  - `head_keys`
- `contract_ref`:
  - fixed relative path `../outputs/task_contract.json`

## Init Checkpoint Compatibility

When `--init_checkpoint_dir` is used:

- if `manifest.json` is missing: warn and continue
- if `manifest.json` exists but key signatures mismatch: warn and continue
- if `--init_mode strict_full` and explicit head tensors are incompatible:
  - keep current strict behavior (raise when incompatible)
  - keep historical compatibility filter for `condition_fc` mismatch

This preserves default compatibility while making mismatch reasons explicit.

## Historical Artifacts

- historical runs are not backfilled with `manifest.json`
- only runs produced after this contract rollout are guaranteed to contain:
  - `outputs/task_contract.json`
  - `checkpoints/manifest.json`
