setup:
	pip install -e ".[dev]"
generate:
	python -m mutations.generate && python -m verification.calibrate
validate:
	python -m experiments.validate_variants
test:
	pytest -q
dry-run:
	python -m experiments.run_pilot --model stub --dry-run --reps 2 --out results/dryrun && python -m experiments.analyze results/dryrun
natural-dry-run:
	python -m experiments.natural_errors --model stub --dry-run --n 3 --out results/natural_dryrun
