# Device Onboarding Checklist (Risk Unified Binary)

Use this checklist when adding a new device/domain without changing the training core.

## 1) Metadata sampling check
- Collect 50-200 sample records from the new domain.
- Confirm required raw fields exist:
  - raw label field(s)
  - operating condition fields (load/speed or equivalent)
  - sample identity field(s)

## 2) Mapping implementation
- Implement a mapper that outputs:
  - `risk_binary` (`0=healthy`, `1=faulty`)
  - `condition_id` (stable condition string)
  - `domain_id` (domain name)
- Keep original files unchanged. Mapping must happen in loader stage.

## 3) Semantic check gate
- Run semantic check mode before training:
  - `risk_binary` only in `{0,1}`
  - `condition_id` coverage is 100%
  - `sample_weight` is finite and in configured range

## 4) Domain evaluation gate
- Start with eval-only domain report first.
- Add domain to training only after:
  - semantic check passes
  - per-domain metrics are generated
  - no severe class/condition leakage is observed
