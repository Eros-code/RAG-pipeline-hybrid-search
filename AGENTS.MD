# Repository guide
 
## What this project is
 
A production-grade Retrieval-Augmented Generation system that ingests a company’s internal documentation, indexes it with both dense vector and sparse keyword search, retrieves the most relevant context for any question, and generates grounded answers with inline source citations.
 
## Commands
 
- Install dependencies: `uv sync add <library>`
- Run unit tests: `uv run pytest`
- Run lint: `uv run ruff format` + `uv run ruff check --fix`
 
## Project layout
 
- `tests/` contains pytest files with pytests for each corresponding python file in root
- `RAG/` contains runnable python scripts relevant to the RAG application.
- `pyproject.toml` contains the list of available dependencies
 
## Coding conventions
 
- Prefer small, focused modules with explicit types.
- Keep changes scoped to the requested task.
- Match existing component and file naming patterns.
- Do not add a new dependency unless the existing stack cannot solve the problem.
- Ensure that each function does not mix several responsibilities or handles too many steps
- When a new function is created, ensure the parameters of the function include type hints
- Add or update tests when changing behavior.
- Follow PEP-8 style guide coding conventions for python related changes.
 
## Verification
 
Before calling work finished, run:

1. `uv run pytest tests/test_<script_modified>.py -v` 

For focused changes and For individual test files for example the test_embedding_generator.py file it is possible to run.

And then the required project checks:

2. `uv run pytest`

 
If a command fails, fix the issue and rerun it.

- If a test fails do not just skip it, find and fix the issue in the main code to ensure it acts as expected.

## Safety
 
- Do not commit secrets or credentials.
- Do not run destructive commands without explicit approval.