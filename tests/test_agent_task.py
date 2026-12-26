"""The limits placed on coding agents (AGENTS.md)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from dev import agent_task
from dev.agent_task import Refused, problems, start


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    for name in ("GIT_AUTHOR", "GIT_COMMITTER"):
        monkeypatch.setenv(f"{name}_NAME", "Tester")
        monkeypatch.setenv(f"{name}_EMAIL", "tester@example.com")
    root = tmp_path / "project"
    root.mkdir()
    run(root, "init", "-q", "-b", "main")
    (root / ".gitignore").write_text("TASK.md\n")
    (root / "tools").mkdir()
    (root / "tools" / "a.py").write_text("A = 1\n")
    run(root, "add", "-A")
    run(root, "commit", "-qm", "First")
    return root


def run(folder: Path, *arguments: str) -> None:
    subprocess.run(["git", *arguments], cwd=folder, check=True, capture_output=True)


def commit(folder: Path, path: str, text: str) -> None:
    (folder / path).parent.mkdir(exist_ok=True)
    (folder / path).write_text(text)
    run(folder, "add", "-A", "-f", path)
    run(folder, "commit", "-qm", "Change")


def test_a_task_gets_its_own_branch_folder_and_limits(project):
    one = start("one", "Do this.", "It works.", ["tools/"], root=project)
    two = start("two", "Do that.", "It works.", ["tools"], root=project)
    assert one != two and one.parent.name == "project-agents"
    text = (one / "TASK.md").read_text()
    assert "Do this." in text and "It works." in text and "- `tools`" in text
    commit(one, "tools/a.py", "A = 2\n")
    assert problems(one) == []
    assert (project / "tools" / "a.py").read_text() == (two / "tools" / "a.py").read_text() == "A = 1\n"


def test_the_gate_names_every_kind_of_overreach(project):
    folder = start("one", "Do this.", "It works.", ["tools"], root=project)
    assert problems(folder) == ["Nothing was changed."]
    commit(folder, "tools_extra.py", "X = 1\n")
    assert "Outside the task: tools_extra.py" in problems(folder)
    commit(folder, "tools/.env", "KEY=1\n")
    assert any("never committed" in p for p in problems(folder))
    commit(folder, "tools/big.py", "x = 1\n" * 900)
    assert any("too many to review" in p for p in problems(folder))
    (folder / "tools" / "a.py").write_text("A = 3\n")
    assert any("Not committed" in p for p in problems(folder))


def test_a_key_is_found_even_after_it_was_removed_again(project):
    folder = start("one", "Do this.", "It works.", ["tools"], root=project)
    commit(folder, "tools/a.py", f"KEY = 'tvly-{'a1' * 12}'\n")
    commit(folder, "tools/a.py", "KEY = ''\n")
    assert any("looks like a key" in p for p in problems(folder))


def test_moving_a_file_out_counts_as_changing_it(project):
    folder = start("one", "Do this.", "It works.", ["other"], root=project)
    (folder / "other").mkdir()
    run(folder, "mv", "tools/a.py", "other/a.py")
    run(folder, "commit", "-qm", "Move")
    assert problems(folder) == ["Outside the task: tools/a.py"]


def test_the_work_must_be_on_its_own_branch(project):
    folder = start("one", "Do this.", "It works.", ["tools"], root=project)
    run(folder, "switch", "-qc", "elsewhere")
    commit(folder, "tools/a.py", "A = 2\n")
    assert problems(folder) == ["The branch is elsewhere, not agent/one."]
    with pytest.raises(Refused, match="not made by"):
        problems(project)


@pytest.mark.parametrize(
    "change",
    [{"name": "../x"}, {"task": " "}, {"done": ""}, {"task": "x" * 2001}, {"allow": ["."]}, {"allow": ["../other"]}],
)
def test_unbounded_tasks_are_refused(project, change):
    arguments = {"name": "one", "task": "Do this.", "done": "It works.", "allow": ["tools"]} | change
    with pytest.raises(Refused):
        start(**arguments, root=project)


def test_tests_do_not_run_when_the_diff_is_refused(project, monkeypatch, capsys):
    folder = start("one", "Do this.", "It works.", ["tools"], root=project)
    commit(folder, "conftest.py", "raise SystemExit\n")
    monkeypatch.chdir(folder)
    assert agent_task.main(["check"]) == 1
    assert "$ pytest" not in capsys.readouterr().out
