# Contributing to DocuIntelligence

Thank you for contributing to DocuIntelligence!

## Development Principles

- Keep the entire stack **100% local and open-source** — never introduce paid APIs, external telemetry, or cloud LLM dependencies.
- Maintain clear separation of concerns across `backend/app/api/`, `services/`, `database/`, `models/`, `schemas/`, and `frontend/components/`.
- Add type hints and concise docstrings for all new public functions and classes.
- Never commit `.env`, virtual environments, uploaded user files, SQLite databases, ChromaDB indices, or model weights.

## Local Setup & Testing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v -m "not integration"
```

To run live Ollama integration tests (requires Ollama running with `qwen3.5:4b` and `nomic-embed-text`):

```bash
RUN_OLLAMA_INTEGRATION=1 pytest -v -m integration
```

## Pull Request Checklist

1. Ensure all unit and API tests pass (`pytest -v -m "not integration"`).
2. Update documentation in `README.md` or `docs/` if endpoints, settings, or workflows changed.
3. Verify no sensitive paths or sample user documents are staged in git.
