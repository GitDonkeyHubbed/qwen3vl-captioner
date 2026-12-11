"""Exercise the release and download checks offline, without tagging or publishing."""

import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from engine.cuda_setup import _WHEEL_TAGS
from gui.version import APP_VERSION, GITHUB_REPO

REPO = Path(__file__).resolve().parents[1]
ASSET = "QWEN3-VL-Captioner.zip"
BUTTON = f"https://github.com/{GITHUB_REPO}/releases/latest/download/{ASSET}"


def _workflow(name):
    # BaseLoader keeps GitHub's 'on' key as text instead of a YAML 1.1 boolean.
    source = (REPO / ".github" / "workflows" / name).read_text(encoding="utf-8")
    return yaml.load(source, Loader=yaml.BaseLoader)


def _python_step(job, step_id):
    """Read only the selected Python heredoc. No shell or GitHub CLI required."""
    step = next(s for s in job["steps"] if s.get("id") == step_id)
    assert "if" not in step and "continue-on-error" not in step
    start, *lines, end = step["run"].strip().splitlines()
    assert start.startswith("python") and start.endswith("<<'EOF'") and end == "EOF"
    return "\n".join(lines)


def test_url_job_runs_independently_on_publication():
    workflow = _workflow("lint.yml")
    assert "published" in workflow["on"]["release"]["types"]
    assert "pull_request" in workflow["on"]
    assert "main" in workflow["on"]["push"]["branches"]
    jobs = workflow["jobs"]
    for name in ("lint", "test"):
        assert jobs[name]["if"] == "github.event_name != 'release'"
    urls = jobs["wheel-urls"]
    # Depending on either skipped job would silently skip the URL check too.
    assert "needs" not in urls and "if" not in urls and "continue-on-error" not in urls
    checkout = next(s for s in urls["steps"] if s.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"]["ref"] == (
        "${{ github.event_name == 'release' && github.event.repository.default_branch || '' }}"
    )


def test_release_checks_the_button_before_tagging_and_publishing(tmp_path, monkeypatch, capsys):
    job = _workflow("release.yml")["jobs"]["release"]
    ids = [s.get("id") for s in job["steps"]]
    assert ids.index("verify-release") < ids.index("create-tag") < ids.index("publish-release")
    assert job["env"]["DOWNLOAD_ZIP"] == ASSET
    publish = job["steps"][ids.index("publish-release")]["run"]
    assert 'gh release create "$TAG_NAME"' in publish and '"$DOWNLOAD_ZIP"' in publish

    gate = tmp_path / "verify.py"
    gate.write_text(_python_step(job, "verify-release"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_REPOSITORY", GITHUB_REPO)
    monkeypatch.setenv("DOWNLOAD_ZIP", ASSET)
    monkeypatch.setattr(sys, "argv", [str(gate), f"V{APP_VERSION}"])
    for name in ("pyproject.toml", "CHANGELOG.md", "README.md"):
        shutil.copyfile(REPO / name, tmp_path / name)
    (tmp_path / "gui").mkdir()
    readme = tmp_path / "README.md"
    original = readme.read_text(encoding="utf-8")
    assert BUTTON in original and "archive/refs/heads/" not in original

    # Both quote styles are accepted by the PR's version guard.
    for quote in ("'", '"'):
        (tmp_path / "gui/version.py").write_text(
            f"APP_VERSION = {quote}{APP_VERSION}{quote}\n", encoding="utf-8"
        )
        runpy.run_path(str(gate))

    stale = f"https://github.com/{GITHUB_REPO}/archive/refs/heads/main.zip"
    readme.write_text(original.replace(BUTTON, stale), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(gate))
    assert error.value.code == 1
    assert "::error::" in capsys.readouterr().out


@pytest.mark.parametrize("event", ["release", "push", "pull_request"])
def test_download_probes_by_event(event, tmp_path, monkeypatch):
    job = _workflow("lint.yml")["jobs"]["wheel-urls"]
    probe = tmp_path / "probe.py"
    probe.write_text(_python_step(job, "check-urls"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    shutil.copyfile(REPO / "README.md", tmp_path / "README.md")
    if event == "release":
        # Neither the Windows installer nor the CUDA module should be needed.
        monkeypatch.setitem(sys.modules, "engine.cuda_setup", None)
    else:
        shutil.copyfile(REPO / "setup.bat", tmp_path / "setup.bat")

    curl = Mock(return_value=subprocess.CompletedProcess([], 0, "200", ""))
    monkeypatch.setattr(subprocess, "run", curl)
    runpy.run_path(str(probe))
    commands = [call.args[0] for call in curl.call_args_list]
    for command in commands:
        assert command[0] == "curl"
        assert {"--head", "--location", "--fail"}.issubset(command)
    urls = [command[-1] for command in commands]
    assert urls.count(BUTTON) == 1
    if event == "release":
        assert urls == [BUTTON]
        # curl can exit successfully on a redirect without a Location header.
        # Neither a stranded redirect nor a missing ZIP is a working download.
        monkeypatch.setattr(time, "sleep", lambda _: None)
        for status, code in (("302", 0), ("404", 22)):
            curl.return_value = subprocess.CompletedProcess([], code, status, "")
            with pytest.raises(SystemExit, match="README download button"):
                runpy.run_path(str(probe))
    else:
        assert len(urls) == len(_WHEEL_TAGS) + 1
        for _, tag in _WHEEL_TAGS:
            assert any(f"%2B{tag}-" in url for url in urls)
