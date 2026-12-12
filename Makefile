.PHONY: test lint

test:
	uv run --locked pytest -q

lint:
	uv run --locked ruff check .

