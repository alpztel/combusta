"""The tutorial runs as written (issue #25), and the command line expands wildcards.

``docs/tutorial.md`` is executed block by block in an empty directory: ``python``
blocks share one namespace, and every line of a ``bash`` block is a ``combusta``
command run through :func:`combusta.cli.main`, which must return 0. Afterwards the
files the tutorial describes must exist.
"""

from __future__ import annotations

from pathlib import Path
import re
import shlex

import pytest

from combusta.cli import expand_case_patterns, main

TUTORIAL = Path(__file__).resolve().parents[1] / "docs" / "tutorial.md"
BLOCK = re.compile(r"^```(python|bash)\n(.*?)^```$", re.M | re.S)


def tutorial_blocks() -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in BLOCK.finditer(TUTORIAL.read_text(encoding="utf-8"))]


def test_tutorial_has_python_and_command_blocks() -> None:
    kinds = [kind for kind, _ in tutorial_blocks()]
    assert kinds.count("python") >= 5 and kinds.count("bash") >= 5
    # Every bash line is a single combusta command (no shell features that would not be tested).
    for kind, code in tutorial_blocks():
        if kind == "bash":
            for line in code.strip().splitlines():
                assert line.startswith("combusta ") and not re.search(r"[|;&><`$]", line), line


@pytest.mark.strict_audit
def test_tutorial_runs_as_written(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "tutorial"}
    for i, (kind, code) in enumerate(tutorial_blocks()):
        if kind == "python":
            exec(compile(code, f"{TUTORIAL.name}[block {i}]", "exec"), namespace)  # noqa: S102
            continue
        for line in code.strip().splitlines():
            argv = shlex.split(line)[1:]
            assert main(argv) == 0, f"block {i}: {line}\n{capsys.readouterr().err}"

    reports = tmp_path / "reports"
    for name in ("compare/report.md", "compare/metrics.csv", "compare/table.tex",
                 "compare/pressure_heat_release.svg", "matched_ca50/matched_report.md",
                 "matched_mbt/matched_report.md", "matched_mbt/table.tex",
                 "prechamber/prechamber_report.md", "measurement/measurement_uncertainty.md"):
        assert (reports / name).is_file(), name
    # The uncertainty attached in step 3 reaches the comparison: p_max is judged.
    text = (reports / "compare" / "report.md").read_text(encoding="utf-8")
    p_max_row = next(line for line in text.splitlines() if line.startswith("| Peak cylinder pressure |"))
    assert " *)" in p_max_row or " ~)" in p_max_row
    # Step 5: same baseline as step 4; at matched CA50 the peak-pressure difference is about a
    # quarter of the one at equal spark timing.
    ca50 = (reports / "matched_ca50" / "matched_report.md").read_text(encoding="utf-8")
    assert "| Metric | Unit | fast_burn | slow_burn (baseline) |" in ca50
    matched_row = next(line for line in ca50.splitlines() if line.startswith("| Peak cylinder pressure |"))

    def delta(row: str) -> float:
        match = re.search(r"\(Δ ([+-][0-9.e+-]+)", row)
        assert match is not None, row
        return float(match.group(1))

    assert delta(p_max_row) > 0.0 and delta(matched_row) > 0.0
    assert 0.15 < delta(matched_row) / delta(p_max_row) < 0.35
    mbt = (reports / "matched_mbt" / "matched_report.md").read_text(encoding="utf-8")
    assert "MBT-timing contribution" in mbt
    assert len(list((tmp_path / "sweeps").glob("*/*/case.toml"))) == 12


class TestWildcardExpansion:
    def test_patterns_expand_sorted_and_existing_paths_stay(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        for d in ("s/b/1", "s/a/2", "s/a/1", "odd[name]"):
            (tmp_path / d).mkdir(parents=True)
        out = expand_case_patterns([Path("s/*/*"), Path("odd[name]")])
        assert out == [Path("s/a/1"), Path("s/a/2"), Path("s/b/1"), Path("odd[name]")]

    def test_pattern_without_match_is_an_error(self, tmp_path: Path, monkeypatch, capsys) -> None:
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError, match="No case matches"):
            expand_case_patterns([Path("missing/*")])
        with pytest.raises(SystemExit):
            main(["compare", "missing/*", "other/*"])
        assert "No case matches the pattern" in capsys.readouterr().err
