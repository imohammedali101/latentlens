# 04-training
- Status: loss, deterministic training, evaluation, timing implemented.
- Evidence: `tests/test_training.py` (three required checks, identities, weighted averages), `results/tables/10-release/training_log.csv`.
- Decisions: 30 epochs, last epoch kept, one noise sample per image, fixed evaluation noise seed.
- Limits: latency is from one shared desktop GPU and varies with other load.
- AI use: Claude Code wrote these files and ran the checks on 2026-12-25. Member review: pending.
