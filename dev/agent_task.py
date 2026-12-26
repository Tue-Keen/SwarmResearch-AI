"""Gives a coding agent one bounded task in its own branch and folder, and checks what it did.

    python -m dev.agent_task start NAME --task "..." --done "..." --allow PATH...
    python -m dev.agent_task check

See AGENTS.md. Nothing here starts an agent, pushes or merges.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

MOST_TASK_CHARS = 2000
MOST_LINES = 800
# Changing these can switch off the checks themselves, so the person is told when a task allows it.
GUARDED = (".github", "dev", "AGENTS.md", "CLAUDE.md", "pyproject.toml", "requirements.txt", "requirements-dev.txt")
SECRET = re.compile(r"(?:sk|tvly)-(?!test-)[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY")
PROMPT = """Read AGENTS.md and TASK.md in this folder, then do the task in TASK.md and nothing else.
Work only in this folder. When the task is done, commit to this branch and run
python -m dev.agent_task check. Report what you changed and the check's real result. Do not push."""


class Refused(RuntimeError):
    pass


def git(*arguments: str, folder: Path | None = None) -> str:
    done = subprocess.run(["git", *arguments], cwd=folder, capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise Refused(f"git {arguments[0]} failed: {done.stderr.strip()}")
    return done.stdout


def record_file(folder: Path) -> Path:
    """Kept in Git's own data for this worktree, apart from the files the agent is asked to edit."""
    return Path(folder, git("rev-parse", "--git-path", "agent-task.json", folder=folder).strip())


def start(name: str, task: str, done: str, allow: list[str], base: str = "main", root: Path | None = None) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,40}", name):
        raise Refused("Use a short name of lower-case letters, digits and hyphens.")
    if not task.strip() or not done.strip() or len(task) + len(done) > MOST_TASK_CHARS:
        raise Refused(f"Give a task and its completion criteria, together at most {MOST_TASK_CHARS} characters.")
    allow = [Path(p).as_posix().rstrip("/") for p in allow]
    if any(p in ("", ".") or p.startswith("/") or ".." in p.split("/") or ":" in p for p in allow):
        raise Refused("Allow particular files or folders inside the project.")
    root = root or Path(git("rev-parse", "--show-toplevel").strip())
    folder = root.parent / f"{root.name}-agents" / name
    commit = git("rev-parse", "--verify", f"{base}^{{commit}}", folder=root).strip()
    git("worktree", "add", "-b", f"agent/{name}", str(folder), commit, folder=root)
    record = {"base": commit, "allow": allow, "branch": f"agent/{name}"}
    record_file(folder).write_text(json.dumps(record), encoding="utf-8")
    allowed = "\n".join(f"- `{p}`" for p in allow)
    text = f"# Task: {name}\n\n{task}\n\n## Done when\n\n{done}\n\n## You may change only\n\n{allowed}\n"
    (folder / "TASK.md").write_text(text, encoding="utf-8")
    return folder


def problems(folder: Path) -> list[str]:
    """What is wrong with the diff itself, before any of its code is run."""
    try:
        record = json.loads(record_file(folder).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise Refused("This folder was not made by 'agent_task start'.") from error
    found = []
    if (branch := git("branch", "--show-current", folder=folder).strip()) != record["branch"]:
        found.append(f"The branch is {branch or 'detached'}, not {record['branch']}.")
    if left := [line[3:] for line in git("status", "--porcelain", folder=folder).splitlines()]:
        found.append(f"Not committed: {', '.join(left[:10])}")
    span = f"{record['base']}...HEAD"
    changed = [p for p in git("diff", "--no-renames", "--name-only", "-z", span, folder=folder).split("\0") if p]
    if not changed:
        found.append("Nothing was changed.")
    for path in changed:
        if not any(path == a or path.startswith(f"{a}/") for a in record["allow"]):
            found.append(f"Outside the task: {path}")
        name = path.rsplit("/", 1)[-1]
        if name.startswith(".env") and name != ".env.example":
            found.append(f"Settings files hold keys and are never committed: {path}")
    counts = [line.split("\t")[:2] for line in git("diff", "--numstat", span, folder=folder).splitlines()]
    lines = sum(int(n) for pair in counts for n in pair if n.isdigit())
    if lines > MOST_LINES:
        found.append(f"{lines} changed lines are too many to review well (at most {MOST_LINES}). Split the task.")
    if SECRET.search("\n".join(git("log", "-p", "--format=%B", f"{record['base']}..HEAD", folder=folder).splitlines())):
        found.append("Something that looks like a key or token was committed. Remove it from the history too.")
    return found


def check(folder: Path) -> list[str]:
    if found := problems(folder):
        return found
    for command in (["ruff", "check", "."], ["ruff", "format", "--check", "."], ["pytest", "-q"]):
        print("$", *command, flush=True)
        if subprocess.run([sys.executable, "-m", *command], cwd=folder).returncode:
            found.append(f"{' '.join(command)} failed.")
    return found


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dev.agent_task")
    commands = parser.add_subparsers(dest="command", required=True)
    begin = commands.add_parser("start", help="make a branch and folder for one task")
    begin.add_argument("name")
    begin.add_argument("--task", required=True)
    begin.add_argument("--done", required=True, help="how to tell that the task is finished")
    begin.add_argument("--allow", required=True, nargs="+", help="files or folders the agent may change")
    begin.add_argument("--base", default="main")
    commands.add_parser("check", help="check the finished task in this folder")
    options = parser.parse_args(arguments)
    try:
        if options.command == "start":
            folder = start(options.name, options.task, options.done, options.allow, options.base)
            guarded = [p for p in options.allow if p.split("/")[0] in GUARDED]
            if guarded:
                print(f"Note: {', '.join(guarded)} can change the checks. Read that part of the diff closely.")
            print(f"Start the agent in {folder} with this prompt:\n\n{PROMPT}")
            return 0
        found = check(Path(git("rev-parse", "--show-toplevel").strip()))
    except Refused as error:
        found = [str(error)]
    for problem in found:
        print(f"- {problem}", file=sys.stderr)
    print("Refused." if found else "Passed. A person should now read the diff and merge it.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
