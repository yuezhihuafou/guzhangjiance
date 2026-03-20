# Pretrain Mismatch Analysis And Next Matrix (2026-03-13)

## Short Answer

The current result does **not** prove that pretraining is useless.

It proves a narrower point:

- the **existing** pretrain checkpoints under `checkpoints/`
- when loaded into the **current** CWRU `multi` mainline
- do **not** beat scratch training on `fault_macro_f1`

So the likely issue is **task/recipe mismatch**, not "pretraining as a method is wrong".

## What The Old Winning Story Actually Was

The March 10 reports refer to this pipeline:

1. StageA pretrain on XJTU / `sound_api_cache`
2. task = `hi`
3. keep only the pretrained backbone
4. StageB finetune on CWRU `multi`
5. at that time `multi` was still discussed as `risk + fault + condition`

Evidence:

- [CURRENT_MAINLINE_BASELINE_20260310.md](/D:/guzhangjiance/docs/CURRENT_MAINLINE_BASELINE_20260310.md)
- [CURRENT_BEST_CANDIDATE_MULTI_SEED_REPORT_20260310.md](/D:/guzhangjiance/docs/CURRENT_BEST_CANDIDATE_MULTI_SEED_REPORT_20260310.md)

The key point is:

- the old promoted recipe was **StageA HI pretrain + StageB backbone-only transfer**
- it was **not** "full multi head transfer is proven best"

## What The Current Checkpoints Actually Contain

Current local artifacts under `checkpoints/`:

- `backbone.pth`
- `multi_head.pth`
- `risk_head.pth`
- `hi_head.pth`

Observed head keys in `multi_head.pth`:

- `risk_fc.weight`
- `risk_fc.bias`
- `fault_fc.weight`
- `fault_fc.bias`
- `condition_fc.weight`
- `condition_fc.bias`

This means the saved `multi_head.pth` comes from the **older three-head definition**.

## What The Current Mainline Changed

The current `multi` mainline was refactored to:

- main heads: `risk + fault`
- auxiliary head: `condition` is optional and defaults to off
- training/logging/reporting now emphasize fault detection + classification

Relevant code:

- [train.py](/D:/guzhangjiance/experiments/train.py)

Important lines:

- `use_condition_head` exists in the current `MultiTaskHead`
- `--no_condition_aux` is now the default path for the mainline

So the downstream task definition is no longer exactly the same as the one that
produced the old `multi_head.pth`.

## Why The Current Audit Can Lose To Scratch

This is the most likely chain:

1. The old backbone was pretrained for an upstream `hi` objective, not the current
   `fault`-first objective.
2. The old `multi_head.pth` encodes a three-head downstream structure that no
   longer matches the current mainline semantics.
3. The current LOCO split and evaluation are stricter than earlier random/less
   controlled comparisons.
4. Therefore the transferred representation can become a **negative prior**
   instead of a helpful initialization.

In short:

- current audit result = **old checkpoints are not aligned enough**
- current audit result != **fresh pretraining under the current recipe would fail**

## What The Audit Actually Showed

Under fixed LOCO split and 3 seeds, ranking by mean `fault_macro_f1` was:

- `no_pretrain`: `0.8120 +- 0.0080`
- `full_if_compatible`: `0.8059 +- 0.0103`
- `backbone_only`: `0.8050 +- 0.0159`
- `strict_full`: `0.7984 +- 0.0057`

Interpretation:

- the current **old** checkpoints are not a reliable mainline advantage
- full head reuse is especially not validated

## Correct Next Experiment Matrix

If we want to answer whether pretraining still helps, we need a **new pretrain**,
not more arguments over the current old checkpoints.

Recommended next matrix:

### StageA-New

Run fresh upstream pretraining under the current codebase:

- A1: `task=hi`, backbone pretrain
- A2: `task=risk`, backbone pretrain
- optional A3: current-style `multi` pretrain with `risk + fault` main heads and
  `condition_aux` explicitly controlled

Minimum requirement:

- vary StageA seed, not only StageB seed
- keep train logs and saved configs

### StageB-New

For one fixed LOCO split:

- `scratch`
- `new_backbone_hi`
- `new_backbone_risk`
- `new_full_multi_current_recipe` if A3 exists

For each config:

- 3 seeds minimum
- 30 to 50 epochs
- fixed `test_condition_id`
- fixed `val_condition_id`

### Ranking Metrics

Only use:

- `fault_macro_f1`
- `B_file_f1`
- `B hard files`

Do not use `risk_auc` as the main ranking metric because it is saturated.

## Practical Decision Right Now

Before a fresh StageA is rebuilt, the correct operational stance is:

- do not claim that full pretraining is currently validated
- do not claim that pretraining in principle is useless
- treat the old checkpoint family as **historically useful but currently stale**

The current mainline should therefore prefer:

- the simplest defensible downstream recipe
- and treat pretraining as a new experiment branch that must be rebuilt under the
  current task definition

## Contractization Fixes Landed (2026-03-19)

To avoid repeating schema/head mismatch ambiguity, contractization has been added
to the training mainline:

- fixed the `train_ratio` runtime bug in `dl/data_loader.py` (comment-polluted
  assignment causing `NameError`)
- added run-time task/data contract output:
  - `outputs/task_contract.json`
- added checkpoint manifest output on best-save:
  - `checkpoints/manifest.json`
- added warning-compatible init checks for manifest mismatch:
  - missing manifest => warn + continue
  - signature mismatch => warn + continue
  - strict head incompatibility still follows existing strict behavior

Canonical schema and compatibility behavior are documented in:

- [TASK_AND_CHECKPOINT_CONTRACT_V1.md](/D:/guzhangjiance/docs/TASK_AND_CHECKPOINT_CONTRACT_V1.md)

## Product Mainline Reset (2026-03-20)

The project mainline has now been explicitly reset to:

- StageA: `sound_api_cache` pretraining only
- StageB: `CWRU` diagnosis transfer only
- formal feature input: `liegroup_v1`
- formal model shape: `single backbone + dual heads (risk + fault)`

This means:

- `XJTU / sound_api_cache` is treated as the upstream representation and product-domain
  source, not as the current formal multi-head diagnosis battleground
- `sound_api_cache + multi` remains disabled on purpose
- formal StageB transfer is restricted to `backbone_only`
- formal promotion is no longer based on one dataset alone, but on a dual-gate view:
  - Gate A: product-domain detection/generalization
  - Gate B: clean-label diagnosis quality

Canonical product-line definition is documented in:

- [PRODUCT_MAINLINE_V1.md](/D:/guzhangjiance/docs/PRODUCT_MAINLINE_V1.md)
