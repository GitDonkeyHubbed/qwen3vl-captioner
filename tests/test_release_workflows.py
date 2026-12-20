"""Exercise the release and download checks offline, without tagging or publishing."""

import re
import runpy
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

import engine
from engine.cuda_setup import _WHEEL_TAGS
from gui.version import APP_VERSION, GITHUB_REPO

REPO = Path(__file__).resolve().parents[1]
ASSET = "QWEN3-VL-Captioner.zip"
BUTTON = f"https://github.com/{GITHUB_REPO}/releases/latest/download/{ASSET}"


def _workflow(name):
    # BaseLoader keeps GitHub's 'on' key as text instead of a YAML 1.1 boolean.
    source = (REPO / ".github" / "workflows" / name).read_text(encoding="utf-8")
    return yaml.load(source, Loader=yaml.BaseLoader)


def _python_step(job, step_id, command):
    """Read only the selected Python heredoc. No shell or GitHub CLI required."""
    step = next(s for s in job["steps"] if s.get("id") == step_id)
    assert not {"if", "continue-on-error", "shell", "working-directory"} & set(step)
    start, *lines, end = step["run"].strip().splitlines()
    # The whole first line is pinned: a pipe, redirect or || on it can hand the
    # heredoc to another program or hide the script's exit status.
    assert start == f"{command} <<'EOF'" and end == "EOF"
    return "\n".join(lines)


def _shell_commands(script):
    """Split a run block into commands roughly as bash reads them, without running it."""
    commands = []
    for line in script.replace("\\\n", "").splitlines():  # bash drops backslash-newlines
        # punctuation_chars splits ; & | off a glued word, as bash does; # starts a comment.
        lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        if words := list(lexer):
            commands.append(words)
    return commands


# The reviewed gh release create flags, and whether each takes a value. Others,
# such as --draft, --prerelease or --latest=false, publish a release the button
# does not serve, so adding one means reviewing it here first.
_GH_FLAGS = {"--title": True, "--notes-file": True, "--verify-tag": False, "--latest": False}

# A status function in an if: replaces GitHub's implicit success(), so that
# step or job would also run after the verify-release gate failed.
_STATUS_CHECK = re.compile(r"\b(always|failure|cancelled|success)\s*\(", re.I)

# Shell commands that publish or tag, at the start of a line or after ; & | (
_PUBLISHES = re.compile(r"(^|[;&|(])\s*gh\s+release\b", re.M)
_TAGS = re.compile(r"(^|[;&|(])\s*git\s+(tag|push)\b", re.M)


def _gh_positional_args(words):
    positional, words = [], iter(words)
    for word in words:
        if word.startswith("-"):
            assert word in _GH_FLAGS, f"unreviewed gh release create flag: {word}"
            if _GH_FLAGS[word]:
                next(words)
        else:
            positional.append(word)
    return positional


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
    jobs = _workflow("release.yml")["jobs"]
    job = jobs["release"]
    steps = job["steps"]
    ids = [s.get("id") for s in steps]
    assert ids.index("verify-release") < ids.index("create-tag") < ids.index("publish-release")
    assert job["env"]["DOWNLOAD_ZIP"] == ASSET
    for name, other in jobs.items():
        assert not _STATUS_CHECK.search(other.get("if", "")), name
    for step in steps[ids.index("verify-release") + 1 :]:
        assert not _STATUS_CHECK.search(step.get("if", "")), step.get("name")
    assert steps[ids.index("create-tag")]["if"] == "github.event_name == 'workflow_dispatch'"
    publish = steps[ids.index("publish-release")]
    for step in steps:
        run, name = step.get("run", ""), step.get("name", step.get("uses"))
        # Only the checked steps may tag or publish, so a stray copy can't skip the gate.
        assert bool(_PUBLISHES.search(run)) == (step is publish), name
        assert bool(_TAGS.search(run)) == (step.get("id") == "create-tag"), name
        # A step-level value would shadow the job's, which the checks here rely on.
        assert not {"DOWNLOAD_ZIP", "TAG_NAME"} & set(step.get("env", {})), name
    # Read the command as bash would, so a commented-out or detached ZIP line
    # fails here instead of publishing a release the button can't download.
    commands = _shell_commands(publish["run"])
    assert len(commands) == 1, f"publish-release must stay one gh release create: {commands}"
    assert commands[0][:3] == ["gh", "release", "create"]
    assert _gh_positional_args(commands[0][3:]) == ["$TAG_NAME", "$DOWNLOAD_ZIP"]

    gate = tmp_path / "verify.py"
    gate.write_text(
        _python_step(job, "verify-release", 'python3 - "$TAG_NAME"'), encoding="utf-8"
    )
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

    def gate_refuses():
        with pytest.raises(SystemExit) as error:
            runpy.run_path(str(gate))
        assert error.value.code == 1
        assert "::error::" in capsys.readouterr().out

    # The next patch release, so comparing only part of a version is not enough.
    *head, patch = APP_VERSION.split(".")
    near = ".".join([*head, str(int(patch) + 1)])
    title = re.search(r"<h1[^>]*>[^<]*</h1>", original).group(0)
    bumped_title = title.replace(f"V{APP_VERSION}", f"V{near}")
    stale = f"https://github.com/{GITHUB_REPO}/archive/refs/heads/main.zip"
    # One wrong value at a time: the gate must refuse each of them on its own.
    for name, current, outdated in (
        ("README.md", BUTTON, stale),
        ("README.md", f"badge/version-{APP_VERSION}-", f"badge/version-{near}-"),
        ("README.md", title, bumped_title),
        ("pyproject.toml", f'version = "{APP_VERSION}"', f'version = "{near}"'),
        # A newer entry on top: the newest heading has to match, not just any heading.
        ("CHANGELOG.md", f"## [{APP_VERSION}]", f"## [{near}]\n\n## [{APP_VERSION}]"),
        ("gui/version.py", APP_VERSION, near),
    ):
        path = tmp_path / name
        text = path.read_text(encoding="utf-8")
        assert current != outdated and current in text, name
        path.write_text(text.replace(current, outdated), encoding="utf-8")
        gate_refuses()
        path.write_text(text, encoding="utf-8")
    # A tag that disagrees with an otherwise consistent tree is refused too. It
    # still is once the README title alone says that tag, so the title check
    # passes and only the comparison of the tag with the version files is left.
    runpy.run_path(str(gate))
    monkeypatch.setattr(sys, "argv", [str(gate), f"V{near}"])
    gate_refuses()
    readme.write_text(original.replace(title, bumped_title), encoding="utf-8")
    gate_refuses()


@pytest.mark.parametrize("event", ["release", "push", "pull_request"])
def test_download_probes_by_event(event, tmp_path, monkeypatch):
    job = _workflow("lint.yml")["jobs"]["wheel-urls"]
    probe = tmp_path / "probe.py"
    probe.write_text(_python_step(job, "check-urls", "python -"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    # CI sets GITHUB_WORKSPACE to the checkout, where setup.bat does exist.
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    shutil.copyfile(REPO / "README.md", tmp_path / "README.md")
    if event == "release":
        # Neither the Windows installer nor the CUDA module should be needed.
        # Block both import forms: `from engine import cuda_setup` reads the
        # package attribute this module's own import already set.
        monkeypatch.setitem(sys.modules, "engine.cuda_setup", None)
        monkeypatch.delattr(engine, "cuda_setup", raising=False)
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
