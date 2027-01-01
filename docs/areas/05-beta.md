# 05-beta
- Status: experiment A run for beta 0.5, 1, 4 on both seeds with clean and masked search.
- Evidence: `results/tables/05-beta/`, `results/figures/05-beta/`, `tests/test_beta.py`.
- Findings: best mean negative ELBO at beta 1; lowest reconstruction at 0.5; best masked P@5 at 4, with a large seed gap (0.368 vs 0.442).
- AI use: Claude Code wrote these files and ran the checks on 2026-12-25. Member review: pending.
