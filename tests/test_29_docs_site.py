"""Documentation site (issue #26): API reference coverage and the README-to-theory conversion.

The site itself is built with ``mkdocs build --strict`` by the documentation workflow;
these tests need no MkDocs installation.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def _load_hooks():
    spec = importlib.util.spec_from_file_location("mkdocs_hooks", ROOT / "tools" / "mkdocs_hooks.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # imports MkDocs only inside the build hook
    return module


def test_every_module_has_a_reference_entry() -> None:
    modules = {
        ".".join(p.relative_to(ROOT / "src").with_suffix("").parts)
        for p in (ROOT / "src" / "combusta").rglob("*.py")
        if p.name != "__init__.py"
    }
    documented = {
        m.group(1)
        for page in (ROOT / "docs" / "reference").glob("*.md")
        for m in re.finditer(r"^::: ([\w.]+)$", page.read_text(encoding="utf-8"), re.M)
    }
    assert modules - documented == set(), "modules without an API reference entry"
    assert documented - modules == set(), "reference entries for modules that do not exist"


def test_every_reference_page_is_in_the_navigation() -> None:
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in (ROOT / "docs" / "reference").glob("*.md"):
        assert f"reference/{page.name}" in config, page.name


def test_theory_page_conversion() -> None:
    hooks = _load_hooks()
    readme = (
        "# Title\n\n## Mathematical formulation\n\n### 1. Kinematics\n\n"
        "Volume $`V(\\theta)`$ from [the case file](docs/case-file.md#trace) and [Section 1](#1-kinematics), "
        "see [Verification](#verification).\n\n```math\nV = V_c + A s\n```\n\n"
        "## Verification\n\nNot part of the page.\n\n## References\n\n1. A reference.\n"
    )
    page = hooks.readme_theory(readme)
    assert page.startswith("# Mathematical formulation\n")
    assert "Volume $V(\\theta)$" in page
    assert "$$\nV = V_c + A s\n$$" in page and "```math" not in page
    assert "](case-file.md#trace)" in page
    assert "](#1-kinematics)" in page
    assert "](https://github.com/alpztel/combusta#verification)" in page
    assert "Not part of the page." not in page and "1. A reference." in page


def test_readme_formulation_converts_completely() -> None:
    hooks = _load_hooks()
    page = hooks.readme_theory((ROOT / "README.md").read_text(encoding="utf-8"))
    assert "$`" not in page and "```math" not in page
    assert "](docs/" not in page
    assert page.count("$$") % 2 == 0


def test_changelog_page_and_figures() -> None:
    hooks = _load_hooks()
    page = hooks.changelog_page((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    assert page.startswith("# Changelog") and "](docs/" not in page
    assert all((ROOT / "assets" / name).is_file() for name in hooks.SITE_FIGURES)


def test_roadmap_and_readme_list_the_same_issues() -> None:
    def issues(text: str) -> set[str]:
        return set(re.findall(r"combusta/issues/(\d+)\)", text))

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme[readme.index("## Roadmap\n"):readme.index("## Development\n")]
    roadmap = (ROOT / "docs" / "roadmap.md").read_text(encoding="utf-8")
    planned = roadmap[:roadmap.index("## Not in v")]
    assert issues(section) == issues(planned) and len(issues(planned)) > 5
