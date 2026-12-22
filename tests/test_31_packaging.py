"""Packaging (issue #29): one version everywhere, and a PyPI description that renders on PyPI.

PyPI renders Markdown without GitHub's math, and relative links or images point
nowhere there, so the project description (``PYPI_README.md``) must use absolute links
only. Its Python quick start must run.
"""

from __future__ import annotations

from pathlib import Path
import re
import tomllib

import combusta

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _description() -> str:
    readme = PYPROJECT["project"]["readme"]
    assert readme["content-type"] == "text/markdown"
    return (ROOT / readme["file"]).read_text(encoding="utf-8")


def test_one_version_everywhere() -> None:
    version = PYPROJECT["project"]["version"]
    assert combusta.__version__ == version
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(rf'^version: "{re.escape(version)}"$', citation, re.M)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"**Project status — {version} (alpha).**" in readme
    assert f"version = {{{version}}}," in readme
    assert f"## [{version}] - " in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    # The supported line in the security policy was once left at the previous version.
    minor = ".".join(version.split(".")[:2])
    assert f"| {minor}.x | Yes |" in (ROOT / "SECURITY.md").read_text(encoding="utf-8")


def test_pypi_description_uses_absolute_links_and_no_github_math() -> None:
    text = _description()
    targets = re.findall(r"\]\(([^)]+)\)", text)
    assert all(t.startswith("https://") for t in targets), targets
    assert "$`" not in text and "```math" not in text
    assert "not at low load" in text  # the limits of the comparison with measurements are stated


def test_pypi_quick_start_runs() -> None:
    text = _description()
    code = re.search(r"```python\n(.*?)```", text, re.S)
    assert code is not None
    cases = ROOT / "examples" / "cases"
    snippet = code.group(1).replace('"case_a"', repr(str(cases / "synthetic_slow_burn"))).replace(
        '"case_b"', repr(str(cases / "synthetic_fast_burn")))
    namespace: dict[str, object] = {}
    exec(compile(snippet, "PYPI_README.md", "exec"), namespace)  # noqa: S102


def test_readme_quick_start_gives_the_table_shown(monkeypatch, capsys) -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    code = re.search(r"```python\n(.*?)```", text, re.S)
    assert code is not None
    monkeypatch.chdir(ROOT)
    exec(compile(code.group(1), "README.md", "exec"), {})  # noqa: S102
    printed = {line.split("|")[1].strip(): line for line in capsys.readouterr().out.splitlines() if line.startswith("|")}
    shown = [line for line in text.splitlines() if "(Δ " in line]
    assert len(shown) == 4
    for line in shown:
        assert printed[line.split("|")[1].strip()] == line.replace("\u2212", "-")
