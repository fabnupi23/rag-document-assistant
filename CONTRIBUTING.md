# Contributing

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,ui]"
pre-commit install
cp .env.example .env
```

The tests need a PostgreSQL database whose name ends in `_test`, set in
`RAG_TEST_DATABASE_URL`. The suite drops and recreates its schema, so it refuses to run
against any other database. The tests use the offline `fake` provider, so Ollama is not
required.

## Before opening a pull request

```bash
ruff check . && ruff format --check .
mypy src tests ui
pytest                      # coverage must stay at or above 90%
pip-audit
```

- Add or update tests for every behaviour change.
- If you change the ORM models, add a migration with
  `alembic revision --autogenerate -m "..."`, then review it.
- To validate changes to prompts or retrieval against real models, run
  `RAG_RUN_OLLAMA_TESTS=1 pytest -m ollama`.
- Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`,
  `docs:`, and so on).
- Never commit `.env`, model files or the `data/` directory.
