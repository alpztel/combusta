"""The tutorial with measured recordings runs as written, and its numbers are right (issue #89).

``docs/tutorial-measured-data.md`` is executed block by block in an empty directory. The
download of step 1 is served from ``tests/data/open_engines`` (CC BY 4.0, see the README there).
Every line of a ``text`` block and every cell of a table has to appear in the output or in a
report so far, and the statements of the text that are not shown there are tested one by one.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import re
import shlex
import shutil
import urllib.request

import pandas as pd
import pytest

from combusta.cli import main

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = ROOT / "docs" / "tutorial-measured-data.md"
SOURCE = "https://raw.githubusercontent.com/alpztel/combusta/main/"
# A fenced block with its language, or a table without one.
BLOCK = re.compile(r"^```(\w+)\n(.*?)^```$|^((?:\|[^\n]*\n)+)", re.M | re.S)


def _words(line: str) -> str:
    return " ".join(line.split())


def _blocks() -> list[tuple[str, str]]:
    found = BLOCK.findall(TUTORIAL.read_text(encoding="utf-8"))
    return [("table", table) if table else (kind, code) for kind, code, table in found]


def _table_rows(text: str) -> list[tuple[str, str, str]]:
    """Row name, column name, and content of all cells of the Markdown tables in a text."""
    cells, header, previous = [], [], []
    for line in text.splitlines():
        row = [_words(c) for c in line.strip().strip("|").split("|")] if line.startswith("|") else []
        if row and all(re.fullmatch(r":?-+:?", c) for c in row):
            header = previous
        elif row and header:
            cells.extend((row[0], name, value) for name, value in zip(header, row, strict=True))
        elif not row:
            header = []
        previous = row
    return cells


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[tuple[str, str]]]:
    """Directory after all blocks, and every shown line with the output that came before it."""
    folder = tmp_path_factory.mktemp("tutorial")
    shown: list[tuple[str, str]] = []

    def local_copy(url: str, target: str) -> None:
        assert url.startswith(SOURCE), url
        shutil.copy(ROOT / url.removeprefix(SOURCE), target)

    output = io.StringIO()
    namespace: dict[str, object] = {"__name__": "tutorial"}
    start = 0
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(output):
        patch.chdir(folder)
        patch.setattr(urllib.request, "urlretrieve", local_copy)
        for i, (kind, code) in enumerate(_blocks()):
            if kind == "python":
                exec(compile(code, f"{TUTORIAL.name}[block {i}]", "exec"), namespace)  # noqa: S102
            elif kind == "bash":
                start = len(output.getvalue())
                for line in code.strip().splitlines():
                    assert line.startswith("combusta ") and not re.search(r"[|;&><`$]", line), line
                    assert main(shlex.split(line)[1:]) == 0, line
            elif kind == "table":
                # Only what the last command printed: two commands show the same table with other numbers.
                printed = {(name, column): value for name, column, value in _table_rows(output.getvalue()[start:])}
                shown.extend((f"{name}, {column}: {value}", f"{name}, {column}: {printed.get((name, column))}")
                             for name, column, value in _table_rows(code))
            else:
                assert kind == "text", kind
                reports = "".join(p.read_text(encoding="utf-8") for p in sorted(folder.glob("reports/*/*.md")))
                so_far = "\n".join(_words(x) for x in (output.getvalue() + reports).splitlines())
                shown.extend((_words(line), so_far) for line in code.splitlines())
    return folder, shown


@pytest.fixture(scope="module")
def metrics(run) -> dict[str, pd.DataFrame]:
    folder = run[0] / "reports"
    return {
        "cycles": pd.read_csv(folder / "cycles" / "multicycle_cycles.csv", index_col="cycle"),
        "uncertainty": pd.read_csv(folder / "uncertainty" / "measurement_uncertainty.csv", index_col="metric"),
        "calibration": pd.read_csv(folder / "calibration" / "calibration.csv", index_col="case"),
    }


@pytest.mark.strict_audit
def test_every_output_shown_is_the_real_one(run) -> None:
    _, shown = run
    assert len(shown) >= 90
    for line, output in shown:
        assert line in output, line


def test_the_page_has_commands_scripts_and_outputs() -> None:
    kinds = [kind for kind, _ in _blocks()]
    assert kinds.count("bash") >= 5 and kinds.count("python") >= 5 and kinds.count("text") >= 7 and kinds.count("table") == 4


def test_statements_about_the_cfr_cycles(run, metrics) -> None:
    published = pd.read_csv(run[0] / "cfr_fired" / "published.csv", index_col="cycle")
    own = metrics["cycles"]
    assert (own["imep_gross"] / 1e5 - published["imep_gross_kpa"] / 100).abs().max() < 1e-3
    net = own["imep_net"] / 1e5 - published["imep_net_kpa"] / 100
    assert [round(net.min(), 2), round(net.max(), 2)] == [0.06, 0.08]


def test_statements_about_the_uncertainty(metrics) -> None:
    table = metrics["uncertainty"]
    parts = table.filter(like="contribution_").fillna(0.0) ** 2
    share = parts.div(parts.sum(axis=1), axis=0)
    assert share.loc["ca50", "contribution_compression_ratio_si"] > 0.99
    assert share.loc["imep_gross", ["contribution_gain_si", "contribution_tdc_si"]].sum() > 0.999


def test_statements_about_the_energy_balance(run, metrics) -> None:
    points = metrics["calibration"]
    assert (points["combustion_efficiency"] > 0.99).all()
    lowest, highest = points.loc["TNO, 40 Nm"], points.loc["TNO, 417 Nm"]
    assert 0.32 < lowest["combustion_efficiency"] - lowest["released_without_loss"] < 0.35  # a third
    assert [round(highest["multiplier"], 1), round(lowest["multiplier"], 1)] == [1.4, 2.2]
    assert points["multiplier"].between(highest["multiplier"], lowest["multiplier"]).all()
    assert round(points["common_multiplier"].iloc[0], 2) == 1.83
    residual = points.loc[[f"TNO, {n} Nm" for n in (40, 100, 209, 302, 417)], "residual"]
    assert list(residual > 0) == [True, True, False, False, False]
    assert (residual.abs() > 2 * points["u_residual"].loc[residual.index]).all()

    def value(report: str, metric: str) -> float:
        rows = pd.read_csv(run[0] / "reports" / report / "metrics.csv")
        row = rows[(rows["metric"] == metric) & (rows["case"] == "TNO, 417 Nm")]
        assert len(row) == 1
        return float(row["value_si"].iloc[0])

    assert round(value("hohenberg", "ca50") - value("no_wall_loss", "ca50"), 1) == 0.6
    assert round(value("hohenberg", "ca90") - value("no_wall_loss", "ca90"), 1) == 4.4
