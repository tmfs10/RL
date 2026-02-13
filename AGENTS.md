# Repository Guidelines

## Project Structure & Module Organization
`nemo_rl/` contains the core library, organized by domain (`algorithms/`, `models/`, `data/`, `environments/`, `distributed/`, `utils/`).  
`tests/unit/` and `tests/functional/` hold automated tests, while `tests/test_suites/` stores nightly/release driver scripts.  
`examples/` includes runnable entrypoints and configs (`examples/configs/*.yaml`, `examples/configs/recipes/**`).  
`docs/` is the Sphinx documentation tree, `tools/` has developer utilities, and `3rdparty/` contains workspace submodules.

## Build, Test, and Development Commands
- `uv venv`: create the local environment from `.python-version`.
- `uv run python examples/run_grpo.py`: quick local smoke run.
- `uv run --group dev pre-commit run --all-files`: run lint, format, and type checks.
- `uv run --group test bash tests/run_unit.sh`: run unit tests (full suite expects 2 GPUs).
- `uv run bash tests/functional/sft.sh`: run one functional training/eval path.
- `make -C docs docs-html`: build docs. Use `make -C docs docs-live` for live preview.

## Coding Style & Naming Conventions
Use Python 3.12+, 4-space indentation, and Google-style docstrings.  
Naming: `snake_case` for files/functions/variables, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants.  
Run commands with `uv run` instead of activating a venv manually.  
Keep configuration defaults in YAML (for example `examples/configs/*.yaml`), not hidden in Python code.  
Repository checks are enforced via pre-commit (`ruff`, `ruff-format`, `pyrefly`, `taplo`).

## Testing Guidelines
Pytest discovery uses `test_*.py`; key markers include `mcore`, `hf_gated`, `automodel`, `vllm`, and `sglang`.  
Prefer targeted runs while iterating, for example:  
`uv run --group test pytest tests/unit/models/policy/test_dtensor_worker.py`  
For Ray remote actors, follow existing coverage conventions (including `# pragma: no cover` where required) and add focused unit tests nearby.

## Commit & Pull Request Guidelines
Follow the observed conventional format: `feat:`, `fix:`, `docs:`, `refactor:`, `ci:`, `chore:` with an imperative subject.  
All commits must be signed off (DCO): `git commit -s -m "feat: ..."`  
PRs should target `main`, summarize behavior changes, include test evidence, and link relevant issue/PR context.  
New key features must include documentation updates in `docs/`.

## Security & Configuration Tips
Keep secrets (HF/W&B tokens, API keys) in environment variables; never commit credentials.  
When changing branches, resync submodules: `git submodule update --init --recursive`.
