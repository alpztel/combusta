"""MkDocs hooks of the Combusta documentation site.

The pages in ``docs/`` are written so that they also read correctly on GitHub. The hooks
convert what differs on the site:

* GitHub math, inline ``$`...`$`` and fenced ``math`` blocks, becomes the ``$...$`` and
  ``$$ ... $$`` of ``pymdownx.arithmatex``;
* images in ``../assets/`` are served from ``figures/``;
* links to files outside ``docs/`` lead to their page on the site, or to GitHub.

The changelog, the contribution guide, the code of conduct, the security policy, and the
accessibility statement are generated from the files in the repository root, so each has
one source.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # MkDocs is needed only to build the site, not to test the conversion
    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.structure.files import Files
    from mkdocs.structure.pages import Page

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/alpztel/combusta"
ASSETS = ROOT / "assets"
FIGURE_TYPES = (".png", ".svg")
# Files of the repository root that are also pages of the site.
ROOT_PAGES = {
    "CHANGELOG.md": "changelog.md",
    "CONTRIBUTING.md": "contributing.md",
    "CODE_OF_CONDUCT.md": "code-of-conduct.md",
    "SECURITY.md": "security.md",
    "ACCESSIBILITY.md": "accessibility.md",
}

_INLINE_MATH = re.compile(r"\$`(.+?)`\$")
_MATH_FENCE = re.compile(r"^```math\n(.*?)^```$", re.M | re.S)
_LINK = re.compile(r"\]\((?!https?://|mailto:|#)([^)#\s]+)(#[^)\s]*)?\)")


def _site_target(repository_path: str, anchor: str) -> str:
    """Target of a link to a file, given by its path from the repository root."""
    if repository_path in ROOT_PAGES:
        return ROOT_PAGES[repository_path] + anchor
    if repository_path.startswith("docs/") and repository_path.endswith(".md"):
        return repository_path.removeprefix("docs/") + anchor
    if repository_path.startswith("assets/") and repository_path.endswith(FIGURE_TYPES):
        return "figures/" + repository_path.removeprefix("assets/")
    return f"{REPOSITORY}/blob/main/{repository_path}{anchor}"


def convert_math(text: str) -> str:
    """GitHub math syntax to the delimiters of arithmatex."""
    text = _MATH_FENCE.sub(lambda m: "$$\n" + m.group(1).rstrip("\n") + "\n$$", text)
    return _INLINE_MATH.sub(lambda m: "$" + m.group(1) + "$", text)


def root_page(text: str) -> str:
    """A file of the repository root as a page of the site."""
    return _LINK.sub(lambda m: f"]({_site_target(m.group(1), m.group(2) or '')})", text)


def docs_page(text: str) -> str:
    """A page of ``docs/``: math, and links that leave the directory (``../``)."""
    def link(m: re.Match[str]) -> str:
        if not m.group(1).startswith("../"):
            return m.group(0)
        return f"]({_site_target(m.group(1).removeprefix('../'), m.group(2) or '')})"

    return convert_math(_LINK.sub(link, text))


def on_files(files: Files, config: MkDocsConfig) -> Files:
    from mkdocs.structure.files import File

    for source, page in ROOT_PAGES.items():
        text = (ROOT / source).read_text(encoding="utf-8")
        files.append(File.generated(config, page, content=root_page(text)))
    for figure in sorted(ASSETS.rglob("*")):
        if figure.suffix in FIGURE_TYPES:
            name = figure.relative_to(ASSETS).as_posix()
            files.append(File.generated(config, f"figures/{name}", abs_src_path=str(figure)))
    return files


def on_page_markdown(markdown: str, page: Page, config: MkDocsConfig, files: Files) -> str:
    if page.file.src_uri == "theory.md":
        # Room for the equations. Set here because GitHub shows front matter as a table.
        page.meta["hide"] = ["navigation"]
    sources = {name: source for source, name in ROOT_PAGES.items()}
    if page.file.src_uri in sources:  # already converted; the edit button opens the source
        page.edit_url = f"{REPOSITORY}/edit/main/{sources[page.file.src_uri]}"
        return markdown
    return markdown if page.file.src_uri.startswith("reference/") else docs_page(markdown)
