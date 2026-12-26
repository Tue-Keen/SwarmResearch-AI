# Contributing

## Set up

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

The default test suite needs no API keys and makes no outside network calls.

## Before opening a pull request

```bash
ruff format .
ruff check .
pytest
```

`main` accepts changes only through a pull request whose `gate` check passes. It covers the tests on Linux
and Windows, the end-to-end and Docker tests, and the scan for known weaknesses.

Add a test for any behaviour you change. `tests/fakes.py` replaces only the network (web pages,
search APIs and the model's replies), so end-to-end tests exercise the real Swarms workflows.

Using an AI coding agent? Read [AGENTS.md](AGENTS.md): each gets one task, its own branch and folder, and a
check of its diff before anyone merges it.

## Rules that protect the results

Changes must keep these true:

1. A source enters the registry only when a tool has retrieved it.
2. A quote counts as evidence only if code finds it in the stored source text.
3. Code may lower a claim's status or a report's score. It never raises one.
4. Agents that read web content are given no tools.
5. Progress shown to users comes from recorded events, never from an estimate.
6. A failure is shown to the user: as a warning, a missing score or a failed run.

## Common changes

- **A search provider:** subclass `SearchProvider` in `tools/web_search.py`, add it to `PROVIDERS`
  and to the `search_provider` choices in `config/settings.py`, and add its response shape to
  `tests/test_tools.py`.
- **An academic database:** the same, in `tools/academic_search.py`.
- **An agent:** define its output in `models/research.py` and its `AgentSpec` in `agents/`, then run
  it from `orchestration/research_workflow.py` and add it to `TEAM` in `app/components/monitor.py`.
- **A Swarms upgrade:** only `orchestration/agent_manager.py` imports Swarms. Check it against the
  new version, run the tests, then raise the limit in `requirements.txt`.

## Security problems

Please report these privately through the repository's Security tab, not in a public issue.
