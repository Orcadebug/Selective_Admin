# Repository Guidelines

## Project Structure & Module Organization
This repository is currently empty, so use a simple top-level layout as the project grows:

- `src/` for application or library code
- `tests/` for automated tests
- `docs/` for design notes, research, and reference material
- `assets/` for static files such as images, datasets, or sample inputs

Keep new modules small and grouped by feature when possible, for example `src/data_loader/` or `src/analysis/`.

## Build, Test, and Development Commands
No build system is configured yet. When you add one, document the exact commands here and in `README.md`. Common examples:

- `make build` or `npm run build` to produce a release artifact
- `make test` or `npm test` to run the full test suite
- `make dev` or `npm run dev` to start a local development workflow

Prefer repeatable commands over ad hoc scripts.

## Coding Style & Naming Conventions
Use clear, descriptive names and keep formatting consistent within each language used in the repo.

- Use `snake_case` for Python files and `camelCase` or `kebab-case` where the ecosystem expects it
- Name feature folders after their purpose, not implementation details
- Keep indentation consistent with the language default, typically 2 spaces for JavaScript/TypeScript and 4 spaces for Python

If you add formatters or linters, commit their config and run them before opening a PR.

## Testing Guidelines
Add tests alongside the code they cover when practical, or place them in `tests/` with matching names.

- Prefer descriptive test names such as `test_data_loader.py` or `user-auth.spec.ts`
- Cover core logic, edge cases, and regressions
- Document how to run targeted tests once the test runner exists

## Commit & Pull Request Guidelines
This folder has no Git history yet, so no commit convention is established. Use short, imperative commit messages such as `Add data parser` or `Fix export path`.

Pull requests should include:

- A brief summary of the change
- Any setup or migration notes
- Screenshots or sample output when behavior changes visibly
- Links to related issues or research notes, if applicable

## Agent-Specific Instructions
Before editing, inspect the repository for existing conventions and follow them. Keep changes minimal, avoid introducing unused tooling, and update this guide if the project structure or workflow becomes more specific.
