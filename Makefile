# All targets run through uv; `uv sync` creates .venv from uv.lock on first use.
.PHONY: install serve test test-fast test-exercises exercises smoke lock
install:        ; uv sync --extra examples
serve:          ; uv run varcourse
test:           ; uv run pytest
test-fast:      ; uv run pytest -m "not slow"
test-exercises: ; uv run pytest --impl=exercises
exercises:      ; uv run python scripts/make_exercises.py
smoke:          ; for f in examples/[mc]*.py; do uv run python $$f --smoke || exit 1; done
lock:           ; uv lock
