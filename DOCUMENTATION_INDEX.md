# Documentation Index

This index is for handoff on the current mainline, not for every historical branch. The entrypoint is the current `risk + fault` mainline with fixed-split LOCO comparisons.

## Read In This Order

1. [README.md](README.md)
   - Mainline entrypoint.
   - Canonical vs non-canonical artifact surfaces.
   - Remote-run and comparison guardrails.

2. [QUICK_START_INDEX.md](QUICK_START_INDEX.md)
   - Current commands for smoke runs, matrix runs, and artifact checks.
   - Minimal checklist before handing a run to someone else.

3. [docs/PRODUCT_MAINLINE_V1.md](docs/PRODUCT_MAINLINE_V1.md)
   - Frozen product-line rules.
   - Acceptance gates and promotion logic.
   - Remote execution requirements.

4. [docs/TASK_AND_CHECKPOINT_CONTRACT_V1.md](docs/TASK_AND_CHECKPOINT_CONTRACT_V1.md)
   - `outputs/task_contract.json` and `checkpoints/manifest.json` contract definitions.
   - Compatibility behavior for historical runs and init checkpoints.

5. [docs/REMOTE_LOCAL_HANDOFF_STATE_20260401.md](docs/REMOTE_LOCAL_HANDOFF_STATE_20260401.md)
   - Combined remote/local handoff state.
   - Actual remote host, workspace paths, and the split between current canonical results and historical strongest remote LOCO results.

6. [docs/LATEST_EXPERIMENT_ARTIFACT_HANDOFF_20260402.md](docs/LATEST_EXPERIMENT_ARTIFACT_HANDOFF_20260402.md)
   - Latest experiment-artifact handoff entry.
   - Representative copied files for canonical 2026-03-20, latest inspected remote formal 2026-03-18, and historical strongest remote LOCO 2026-03-10.

6. [docs/LATEST_EXPERIMENT_ARTIFACT_HANDOFF_20260402.md](docs/LATEST_EXPERIMENT_ARTIFACT_HANDOFF_20260402.md)
   - Small, copied artifact bundle for the latest handoff.
   - Use this when the next owner needs actual result files without browsing the remote host first.

## Mainline Docs

- [docs/CURRENT_MAINLINE_BASELINE_20260310.md](docs/CURRENT_MAINLINE_BASELINE_20260310.md)
  - Baseline snapshot, current-best candidate context, and rejected branches.
  - Use this as historical context, not as a replacement for current contract rules.

- [docs/FAST_ITERATION_WORKFLOW.md](docs/FAST_ITERATION_WORKFLOW.md)
  - Matrix-run launcher and summarizer usage.
  - Useful when you need repeatable local validation before a remote formal run.

- [docs/OUTPUT_SPEC_LIEGROUP_V1.md](docs/OUTPUT_SPEC_LIEGROUP_V1.md)
  - Data/output specification for the lie-group pipeline.
  - Relevant when debugging `sound_api_cache` conversion or cache integrity.

- [docs/MODEL_ARCHITECTURE_COMPATIBILITY.md](docs/MODEL_ARCHITECTURE_COMPATIBILITY.md)
  - Model-shape compatibility notes.
  - Read this before reusing checkpoints across branches.

## Supporting Docs

- [docs/INSTALL.md](docs/INSTALL.md)
  - Environment setup.

- [docs/CONDA_ENV_GUIDE.md](docs/CONDA_ENV_GUIDE.md)
  - Conda environment management.

- [docs/README_loader.md](docs/README_loader.md)
  - Dataset loader background and older preprocessing notes.

- [docs/README_experiment.md](docs/README_experiment.md)
  - Classic ML / legacy experiment flow.
  - Not the canonical mainline route.

- [docs/SOUND_DATA_STRUCTURE.md](docs/SOUND_DATA_STRUCTURE.md)
  - Sound-data structure notes.

- [docs/DEVICE_ONBOARDING_TEMPLATE.md](docs/DEVICE_ONBOARDING_TEMPLATE.md)
  - Onboarding template for new devices or deployment targets.

## Historical Archive

- [docs/archive/README.md](docs/archive/README.md)
  - Archive index for older cleanup notes, root-organization reports, and early project summaries.
  - Use these files only for background, not as current handoff entrypoints.

## Canonical Artifact References

For handoff, point people to archived run directories under `experiments/runs/<run_name>/` and verify these artifacts there:

- `config.json`
- `outputs/overall_metrics.csv`
- `outputs/splits/`
- `outputs/task_contract.json`
- `checkpoints/manifest.json`
- run log with commit id and command

If a historical run does not contain the contract files, document that as a compatibility warning instead of trying to retrofit missing files.

## Non-Canonical Surfaces To Ignore In Reviews

These surfaces are often present locally but should not drive conclusions about the current mainline:

- root `checkpoints/*.pth`
- root `experiments/outputs/*`
- root `experiments/reports/*`
- root `experiments/logs/*`
- root `experiments/tmp_*`
- `docs/snapshots/*`
- root `*.bundle`

## Known Stale Paths Removed From This Index

Do not rely on older references to these paths as current handoff entrypoints:

- `deploy_ubuntu/REMOTE_TRAINING_GUIDE.md`
- root `PROJECT_STRUCTURE.md`
- ad hoc `PROJECT_SUMMARY.md`, `SOUND_API_PROCESS_FLOW.md`, or `SOUND_API_ARCHITECTURE_DEEP_DIVE.md` references from older root indexes

Those paths are either absent in this checkout or no longer the canonical entrypoints for the current mainline.

Last updated: 2026-04-01
