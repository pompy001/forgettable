# Contributing to forgettable

Thank you for your interest in contributing. This document covers the development setup, conventions, and PR process.

---

## Setup

```bash
git clone https://github.com/yourusername/forgettable
cd forgettable
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Running tests

```bash
pytest                           # all tests + coverage report
pytest tests/test_unit.py -v     # specific file
pytest -k "test_decay"           # specific test name pattern
```

Coverage target: **90%+** on `forgettable/` package.

## Running the linter

```bash
ruff check forgettable/ tests/
ruff format forgettable/ tests/
```

---

## Conventions

### Code style
- Type hints on all public functions and class attributes
- One-line docstring per class (no multi-paragraph blocks)
- No comments explaining WHAT the code does — only WHY (non-obvious constraints)
- `ruff` enforced — CI blocks on lint failure

### Memory operations must never raise
All public methods in `Memory` catch exceptions and emit `RuntimeWarning`.
A memory failure should never crash an agent. This is non-negotiable.

### Zero required dependencies
The `forgettable` package core must work with Python stdlib only.
Optional deps go in `pyproject.toml` under `[project.optional-dependencies]`.
Never add a hard dependency without opening an issue first.

### Test coverage expectations
- Every new public method → at least one happy-path test and one edge-case test
- Every new `if` branch that handles an error → one test covering that branch
- Use `mem.freeze_time(t)` to make time-dependent tests deterministic

---

## PR process

1. Open an issue first for non-trivial changes
2. Branch from `main`: `git checkout -b feat/your-feature`
3. Write tests before or alongside implementation (not after)
4. Update `CHANGELOG.md` under `[Unreleased]` with your change
5. Open a PR — CI must be green before review

---

## Adding a new backend

1. Create `forgettable/backends/your_backend.py`
2. Subclass `AbstractBackend` and implement `save()`, `load()`, `clear()`
3. Add to `forgettable/backends/__init__.py`
4. Add a resolution case in `Memory._resolve_backend()` (e.g., `"sqlite:<path>"`)
5. Add tests in `tests/test_backends.py`
6. Document in README under "Backends"

## Adding a new retriever

1. Create `forgettable/retrieval/your_retriever.py`
2. Subclass `AbstractRetriever` and implement `score(query, content) -> float`
3. Add to `forgettable/retrieval/__init__.py`
4. Note any optional dependencies in the class docstring
