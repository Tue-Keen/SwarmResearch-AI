"""The Windows launcher: it must ask for settings once and then get as far as the dashboard."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "config" / "lmstudio.example.ini"


def test_every_jump_has_a_label():
    text = (ROOT / "start.bat").read_text()
    jumps = set(re.findall(r"goto :(\w+)", text))
    labels = set(re.findall(r"^:(\w+)", text, re.MULTILINE))
    assert jumps and jumps <= labels


@pytest.mark.skipif(sys.platform != "win32", reason="runs the real batch file")
@pytest.mark.parametrize("existing", [None, "blank", "ready"])
def test_launcher_reaches_the_dashboard(tmp_path, monkeypatch, existing):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "start.bat", tmp_path)
    shutil.copy(TEMPLATE, tmp_path / "config")
    (tmp_path / "requirements.txt").write_text("")  # no Streamlit, so the last step fails and ends
    settings = tmp_path / ".env"
    if existing:
        settings.write_text("OPENAI_MODEL=\n" if existing == "blank" else "OPENAI_MODEL=mine\n")

    log = tmp_path / "log.txt"
    with log.open("w") as out:
        subprocess.run(["cmd", "/c", "start.bat"], cwd=tmp_path, input=b"L\r\n", stdout=out, stderr=out, timeout=180)

    output = log.read_text(errors="replace")
    assert "Opening http://localhost:8501" in output, output
    if existing == "ready":
        assert settings.read_text() == "OPENAI_MODEL=mine\n"
    else:
        assert settings.read_bytes() == TEMPLATE.read_bytes(), output
    assert (tmp_path / ".env.old").exists() == (existing == "blank")


@pytest.mark.skipif(sys.platform != "win32", reason="runs the real batch file")
@pytest.mark.parametrize("key", ["tvly-dev-abc123_DEF-456", "not a key", "tvly-your-key-here"])
def test_web_search_setup(tmp_path, key):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "web-search.bat", tmp_path)
    shutil.copy(ROOT / "config" / "set_search_key.ps1", tmp_path / "config")
    shutil.copy(TEMPLATE, tmp_path / ".env")
    done = subprocess.run(
        ["cmd", "/c", "web-search.bat"], cwd=tmp_path, input=f"{key}\r\n\r\n".encode(), capture_output=True, timeout=120
    )
    settings = (tmp_path / ".env").read_text(encoding="utf-8").splitlines()
    if key.startswith("tvly-dev"):
        assert f"SEARCH_API_KEY={key}" in settings and "SEARCH_PROVIDER=tavily" in settings, done.stdout
        assert "SEARCH_API_KEY=" not in settings and "SEARCH_PROVIDER=none" not in settings
        assert settings[0].startswith("# Settings for") and "OPENAI_MODEL=google/gemma-4-e4b" in settings
        assert key.encode() not in done.stdout
    else:
        assert settings == TEMPLATE.read_text(encoding="utf-8").splitlines()
