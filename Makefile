.PHONY: install test bench run serve docker-build docker-run docker-serve clean

PYTHON ?= $(shell command -v python3 >/dev/null 2>&1 && echo python3 || echo python)

install:
	@if command -v uv >/dev/null 2>&1; then \
		uv sync --extra dev --frozen; \
	else \
		$(PYTHON) -m pip install -e ".[dev]" || $(PYTHON) -m pip install -r requirements-dev.txt; \
	fi

test:
	@if command -v uv >/dev/null 2>&1; then \
		uv run --frozen pytest; \
	else \
		$(PYTHON) -m pytest; \
	fi

run:
	@if command -v uv >/dev/null 2>&1; then \
		uv run --frozen python -m src.main --clients 50 --days 504 --seed 42 --output-dir output; \
	else \
		$(PYTHON) -m src.main --clients 50 --days 504 --seed 42 --output-dir output; \
	fi

serve:
	@if command -v uv >/dev/null 2>&1; then \
		uv run --frozen python -m src.main --clients 50 --days 504 --seed 42 --output-dir output --serve --port 8000; \
	else \
		$(PYTHON) -m src.main --clients 50 --days 504 --seed 42 --output-dir output --serve --port 8000; \
	fi

bench:
	@if command -v uv >/dev/null 2>&1; then \
		uv run --frozen python -m src.main --clients 50 --days 504 --seed 42 --benchmark --output-dir output; \
	else \
		$(PYTHON) -m src.main --clients 50 --days 504 --seed 42 --benchmark --output-dir output; \
	fi

docker-build:
	docker build -t yubi-portfolio-pms:1.0.0 .

docker-run: docker-build
	docker run --rm -v "$(PWD)/output:/app/output" yubi-portfolio-pms:1.0.0

docker-serve: docker-build
	docker run --rm -p 8000:8000 yubi-portfolio-pms:1.0.0 uv run --frozen python -m src.main --serve --port 8000

clean:
	rm -rf output __pycache__ .pytest_cache .venv *.egg-info
