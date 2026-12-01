.PHONY: install test verify freeze-design verify-design

# Includes the tokenizer library that `python3 -m ase corpus build` needs.
install:
	python3 -m pip install -e ".[dev,tokens]"

test:
	python3 -m pytest -q

# Recompute the numbers quoted in the blog post from results/runs_table.csv. Offline, no keys.
verify:
	python3 scripts/verify_post.py

# Run after the author approves plan/PLAN.md. It records the hash as frozen.
freeze-design:
	python3 -m ase freeze-design --status frozen

verify-design:
	python3 -m ase verify-design
