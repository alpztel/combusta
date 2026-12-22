"""MkDocs hooks of the Combusta documentation site.

``theory.md`` is generated from the README at build time, so the mathematical
formulation has one source. The README uses GitHub's math syntax; the hook converts
it to the delimiters of ``pymdownx.arithmatex``:

* inline ``$`...`$`` becomes ``$...$``;
* a fenced ``math`` block becomes a ``$$ ... $$`` block.

README links into ``docs/`` are rewritten relative to the site, and links to README
sections outside the generated page point to the README on GitHub.

``changelog.md`` is generated from ``CHANGELOG.md`` in the same way, and the figures the
site shares with the README are taken from ``assets/``.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # MkDocs is needed only to build the site, not to test the conversion
    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.structure.files import Files

README = Path(__file__).resolve().parents[1] / "README.md"
REPOSITORY = "https://github.com/alpztel/combusta"
CHANGELOG = README.with_name("CHANGELOG.md")
ASSETS = README.with_name("assets")
THEORY_PAGE = "theory.md"
CHANGELOG_PAGE = "changelog.md"
SITE_FIGURES = ("case_comparison.png", "open_data_validation.png", "open_energy_balance.png")
# README part that becomes the theory page: from this heading up to the next level-2 one.
FIRST_HEADING = "## Mathematical formulation"
APPENDED_HEADING = "## References"

_INLINE_MATH = re.compile(r"\$`(.+?)`\$")
_MATH_FENCE = re.compile(r"^```math\n(.*?)^```$", re.M | re.S)
_DOCS_LINK = re.compile(r"\]\(docs/([^)#]+\.md)(#[^)]*)?\)")
_README_ANCHOR = re.compile(r"\]\(#([^)]+)\)")


def _section(text: str, heading: str) -> str:
    start = text.index(heading + "\n")
    end = text.find("\n## ", start + len(heading))
    return text[start:] if end < 0 else text[start:end]


def _anchor(heading_line: str) -> str:
    """GitHub-style anchor of a Markdown heading (lowercase, punctuation removed, spaces to '-')."""
    text = heading_line.lstrip("#").strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def readme_theory(readme: str) -> str:
    """The theory page in arithmatex syntax (see the module docstring)."""
    body = _section(readme, FIRST_HEADING) + "\n" + _section(readme, APPENDED_HEADING)
    local = {_anchor(line) for line in body.splitlines() if line.startswith("#")}
    body = _MATH_FENCE.sub(lambda m: "$$\n" + m.group(1).rstrip("\n") + "\n$$", body)
    body = _INLINE_MATH.sub(lambda m: "$" + m.group(1) + "$", body)
    body = _DOCS_LINK.sub(lambda m: f"]({m.group(1)}{m.group(2) or ''})", body)
    body = _README_ANCHOR.sub(
        lambda m: f"](#{m.group(1)})" if m.group(1) in local else f"]({REPOSITORY}#{m.group(1)})", body
    )
    body = body.replace(FIRST_HEADING, "# Mathematical formulation", 1)
    note = ("Generated from the [README](" + REPOSITORY + "#mathematical-formulation); "
            "edit the formulation there.\n\n")
    first_break = body.index("\n") + 1
    return body[:first_break] + "\n" + note + body[first_break:]


def changelog_page(changelog: str) -> str:
    """The changelog with links into ``docs/`` made relative to the site."""
    return _DOCS_LINK.sub(lambda m: f"]({m.group(1)}{m.group(2) or ''})", changelog)


def on_files(files: Files, config: MkDocsConfig) -> Files:
    from mkdocs.structure.files import File

    files.append(File.generated(config, THEORY_PAGE, content=readme_theory(README.read_text(encoding="utf-8"))))
    files.append(File.generated(config, CHANGELOG_PAGE, content=changelog_page(CHANGELOG.read_text(encoding="utf-8"))))
    for name in SITE_FIGURES:
        files.append(File.generated(config, f"figures/{name}", abs_src_path=str(ASSETS / name)))
    return files
