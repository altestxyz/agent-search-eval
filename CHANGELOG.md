# Changelog

## 1.0 (2026-12-01)

First public release.

- The pipeline in `ase/`, the frozen test plan and the settings and prompts behind it.
- `results/`: one row per model and question, per-reply numbers for the rules built after the test, the report and the analysis.
- `scripts/verify_post.py` recomputes the numbers in the blog post and in `docs/FINDINGS.md`.
- `scripts/coverage_rule.py` and `scripts/demo.py` run offline, without keys or private files.
- Automated checks in `.github/workflows/ci.yml`.

Not included: test questions, answer keys, raw model replies, document text, run folders and credentials.
