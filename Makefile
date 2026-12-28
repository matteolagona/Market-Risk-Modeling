.PHONY: install data test notebooks paper clean

install:
	pip install -e ".[dev]"

data:
	python -m vol_models.data.loader
	python -m var_engine.data
	python -m frtb_sbm.data

test:
	pytest tests/ -v

notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

paper:
	Rscript src/analysis.R

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache htmlcov .coverage
