# Product Mainline V1

## Frozen Decisions

- Formal product line: `Lie-group dual-channel features`
- Formal model shape: `single backbone + dual heads`
- Formal outputs:
  - `risk detection`
  - `fault diagnosis`
- Current formal multi-head definition:
  - main heads: `risk=true`, `fault=true`
  - auxiliary head: `condition_aux=false` by default and required for formal `liegroup_v1`

## Stage Definition

### StageA Pretrain

- data source: `XJTU / sound_api_cache`
- purpose:
  - upstream representation learning
  - product-domain detection generalization check
- allowed tasks:
  - `hi`
  - `risk`
- not allowed:
  - `task=multi`

### StageB Transfer

- data source: `CWRU`
- purpose:
  - clean-label downstream diagnosis comparison
- required task:
  - `multi`
- required transfer rule:
  - `init_mode=backbone_only`
- formal input rule:
  - `feature_spec=liegroup_v1`
  - `cwru_input_mode=as_is`
- not allowed:
  - `strict_full`
  - legacy `multi_head` reuse
  - `condition_aux=true`

## Acceptance Gates

### Gate A

- scope: `sound_api/XJTU`
- purpose: product-domain detection or representation quality
- primary metric:
  - `risk_balanced_acc`
- secondary metric:
  - `risk_auc`
- note:
  - `task=hi` is allowed as representation pretraining source, but it is not a direct risk metric run

### Gate B

- scope: `CWRU LieGroup`
- purpose: diagnosis accuracy under fixed LOCO split
- primary metric:
  - `fault_macro_f1`
- secondary metrics:
  - `B_file_f1`
  - `B hard files`

## Promotion Rule

1. Filter candidates with clear Gate A regression when Gate A risk metrics are available.
2. Rank remaining candidates by `fault_macro_f1_mean`.
3. If close, break ties with `B_file_f1_mean`.
4. If no candidate is defensible on both gates, report `暂无可推广正式模型`.

## Contract Outputs

Every new formal run must generate:

- `config.json`
- `outputs/task_contract.json`
- `outputs/data_manifest.json`
- `checkpoints/manifest.json`

Runtime metadata written into `config.json` and `task_contract.json`:

- `run_role`
- `feature_spec`
- `acceptance_gate`

## Compatibility Rules

- legacy raw CWRU experiments remain runnable as historical controls via:
  - `feature_spec=raw_legacy`
  - `feature_spec=raw_harmonic_legacy`
- `sound_api_cache + multi` remains disabled
- missing legacy checkpoint manifest is warning-compatible
- post-fix formal runs must emit `data_manifest.json`

## Remote Execution Rule

- formal remote experiments must run in a git-managed workspace
- remote commit must be aligned with local commit before launch
- remote logs and artifacts must preserve:
  - command
  - commit
  - `run_role`
  - `feature_spec`
  - checkpoint source
