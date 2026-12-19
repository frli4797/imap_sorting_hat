# Copilot Instructions

Use [../AGENTS.md](../AGENTS.md) as the canonical project guide.

For this repository:

- avoid live IMAP and OpenAI calls unless the user explicitly asks for them
- prefer unit tests with mocks over live mailbox runs
- use `pytest tests` for the full validation path
- see the [sorter usage guide](../docs/usage.md) for `ish` and `python -m ish.app` examples
- be careful with changes to message movement, SQLite cache compatibility, and move-threshold defaults
- prefer explicit change-type naming for branches and PRs such as `feature/...`, `fix/...`, or `refactor/...`

Helpful context lives in:

- [../AGENTS.md](../AGENTS.md)
- [../docs/architecture.md](../docs/architecture.md)
- [../docs/codex-playbook.md](../docs/codex-playbook.md)
