# Pretrain Completeness Audit (2026-03-13)

## Short Conclusion

Current pretraining is **real but incomplete**.

The mature, validated part is:

- `backbone` pretraining and transfer into downstream CWRU runs

The incomplete part is:

- a fully validated `multi` pretraining story where downstream `risk/fault`
  heads are also meaningfully pretrained and shown to help

## What Exists Now

Current local checkpoint set under `checkpoints/`:

- `backbone.pth`
- `multi_head.pth`
- `risk_head.pth`
- `hi_head.pth`

So from an artifact perspective, we do have both backbone and task-head weights.

## What The Loader Actually Supports

`experiments/train.py` supports three init modes:

- `backbone_only`
- `strict_full`
- `full_if_compatible`

Loading logic:

- `backbone_only`: always load `backbone.pth`, never reuse task head
- `strict_full`: require both backbone and current task head checkpoint
- `full_if_compatible`: load backbone, then only load head tensors with matching
  names and shapes

This means code support for full initialization exists.

## What The Mainline Actually Used

From the formal LOCO comparison runs:

- `raw_backbone` used `init_mode=backbone_only`
- `harm_backbone` used `init_mode=backbone_only`
- `raw_strict_full` used `init_mode=strict_full`

And the ranking stayed stable across both `e30` and `e50`:

- `raw_backbone > raw_strict_full > harm_backbone`

Therefore the current best-performing mainline still relies on **backbone-only
transfer**, not full downstream head transfer.

## Why This Counts As Incomplete

Because the part that is actually validated and selected is only:

- pretrain backbone
- re-learn downstream `risk/fault` heads on CWRU

What is not yet established:

- that `multi_head.pth` contains a head representation worth preserving for the
  current downstream objective
- that loading the full head improves `fault_macro_f1` or B-hard-file behavior
- that pretraining itself is stable across pretrain seeds rather than only
  downstream finetune seeds

## Practical Status

So the correct status label is:

- **backbone pretraining: integrated and validated**
- **full multi pretraining: implemented, but not validated as the best path**

## Recommended Next Step

If we want to make pretraining "complete" in a defensible way, the next proper
experiment is:

1. same fixed LOCO split
2. same 3 seeds downstream
3. compare:
   - `no pretrain`
   - `backbone_only`
   - `strict_full`
   - `full_if_compatible`
4. rank only by:
   - `fault_macro_f1`
   - `B_file_f1`
   - B hard-file misses

Only if full-load variants consistently beat `backbone_only`, we can say the
pretraining story is complete at the multi-task level.
