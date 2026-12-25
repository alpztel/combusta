"""Documentation site (issue #26): API reference coverage, links, and the conversion of GitHub Markdown.

The site itself is built with ``mkdocs build --strict`` by the documentation workflow;
these tests need no MkDocs installation.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name: str = "mkdocs_hooks"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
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


def test_math_and_links_of_a_docs_page() -> None:
    hooks = _load_tool()
    page = hooks.docs_page(
        "# Title\n\nVolume $`V(\\theta)`$ from [the case file](case-file.md#trace), [Section 1](#1-kinematics), "
        "[the changelog](../CHANGELOG.md#anchor), [a script](../examples/demo.py), and [a site](https://example.org/a).\n\n"
        "```math\nV = V_c + A s\n```\n\n![Figure](../assets/figure.png)\n"
    )
    assert "Volume $V(\\theta)$" in page
    assert "$$\nV = V_c + A s\n$$" in page and "```math" not in page
    assert "](case-file.md#trace)" in page and "](#1-kinematics)" in page
    assert "](changelog.md#anchor)" in page
    assert f"]({hooks.REPOSITORY}/blob/main/examples/demo.py)" in page
    assert "](https://example.org/a)" in page
    assert "![Figure](figures/figure.png)" in page


def test_links_of_a_page_from_the_repository_root() -> None:
    hooks = _load_tool()
    page = hooks.root_page("[a](SECURITY.md#data-hygiene) [b](docs/theory.md#references) [c](LICENSE) [d](#here) [e](assets/brand/README.md)")
    assert page == (f"[a](security.md#data-hygiene) [b](theory.md#references) "
                    f"[c]({hooks.REPOSITORY}/blob/main/LICENSE) [d](#here) "
                    f"[e]({hooks.REPOSITORY}/blob/main/assets/brand/README.md)")


def test_formulation_converts_completely() -> None:
    hooks = _load_tool()
    page = hooks.docs_page((ROOT / "docs" / "theory.md").read_text(encoding="utf-8"))
    assert "$`" not in page and "```math" not in page
    assert page.count("$$") % 2 == 0 and page.count("$$") > 100


def test_relative_links_lead_to_existing_files() -> None:
    """The same files are read on GitHub, where a broken link raises no build error."""
    pages = [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), *(ROOT / "examples").glob("*.md")]
    broken = [
        f"{page.relative_to(ROOT)}: {target}"
        for page in pages
        for target in re.findall(r"\]\((?!https?://|#)([^)#\s]+)[^)]*\)", page.read_text(encoding="utf-8"))
        if not (page.parent / target).exists()
    ]
    assert broken == []


def test_pages_from_the_repository_root_are_in_the_navigation() -> None:
    hooks = _load_tool()
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for source, page in hooks.ROOT_PAGES.items():
        assert (ROOT / source).is_file() and f": {page}\n" in config, source


def test_roadmap_and_readme_list_the_same_issues() -> None:
    def issues(text: str) -> set[str]:
        return set(re.findall(r"combusta/issues/(\d+)\)", text))

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme[readme.index("## Roadmap\n"):readme.index("## Development\n")]
    roadmap = (ROOT / "docs" / "roadmap.md").read_text(encoding="utf-8")
    planned = roadmap[:roadmap.index("## Candidates")]
    assert issues(section) == issues(planned) and issues(planned)
    still_open = issues("".join(row for row in section.splitlines(keepends=True) if row.startswith("| Open")))
    assert still_open == issues(planned[planned.index("### Open"):planned.index("### Finished")])


def test_logo_files_come_from_the_generator() -> None:
    """The versions of the logo must not drift apart through edits of single files."""
    for path, content in _load_tool("make_brand").vector_files().items():
        assert path.read_text(encoding="utf-8") == content, path.name


def test_site_and_readme_use_existing_logo_files() -> None:
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    used = re.findall(r"^  (?:logo|favicon): figures/(\S+)$", config, re.M)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    used += re.findall(r'(?:src|srcset)="assets/([^"]+)"', readme)
    assert len(used) == 4
    assert all((ROOT / "assets" / name).is_file() for name in used)
