# 02-data
- Status: split, scaling, mask and test-set guard implemented; ethics section drafted.
- Evidence: `tests/test_data.py`; split checksum in every run record.
- Decisions: split seed 1628 is fixed and separate from the training seed; central 14x14 zero mask. The optional shifted mask was not run.
- U2 background check (2026-12-27, `experiments/mask_check.py`): validation queries with the smallest quarter of
  hidden item pixels (mean 0.34, rest 0.47) lose less when masked. Their class mix differs strongly, so hidden
  share and class cannot be separated. Table and examples in `results/tables/02-data/` and
  `results/figures/02-data/`. The quarter cut was fixed before the scores were read.
- Related work: a separate data module by teammate Tasnuba-Mehjabin exists in the team's GitHub repository (read once, not copied). Its `get_loaders(seed)` passes the training seed to the split.
- AI use: Claude Code wrote these files and ran the checks on 2026-12-25. Member review: pending.
