# 06-size
- Status: experiment B, storage, latency and PCA baseline run.
- Evidence: `results/tables/06-size/`, `results/figures/06-size/`, `tests/test_size.py`.
- Findings: smaller index, but not a smaller complete system if display images are kept. PCA needs far fewer model bytes.
- Failures: a latency measurement taken while another job used the GPU was discarded and repeated.
- AI use: Claude Code wrote these files and ran the checks on 2026-12-25. Member review: pending.
