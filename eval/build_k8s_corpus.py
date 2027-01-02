"""Download a slice of the Kubernetes documentation as a larger test corpus.

    python -m eval.build_k8s_corpus        # writes corpora/k8s/

Pages come from one pinned commit of kubernetes/website, so every run produces
the same corpus. No API keys are needed. The content is CC BY 4.0; an
ATTRIBUTION file is written next to the pages.
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

_REPO = "kubernetes/website"
_COMMIT = "12bc3abf3336d3a3788120ebc9271d7b2326626a"
_BASE = "content/en/docs/concepts/"
_SECTIONS = ("workloads/", "services-networking/", "storage/")
_OUTPUT = Path(__file__).resolve().parent.parent / "corpora" / "k8s"

_HEADINGS = {"whatsnext": "What's next", "prerequisites": "Before you begin"}


def output_name(repo_path: str) -> str:
    """Flatten a page path into a unique file name (many pages are _index.md)."""
    parts = repo_path.removeprefix(_BASE).removesuffix(".md").split("/")
    return "-".join(part for part in parts if part != "_index") + ".md"


def _attribute(tag: str, name: str) -> str | None:
    match = re.search(rf'\b{name}="([^"]*)"', tag)
    return match.group(1) if match else None


def _tooltip(match: re.Match) -> str:
    tag = match.group(0)
    return _attribute(tag, "text") or (_attribute(tag, "term_id") or "").replace("-", " ")


def clean(page: str) -> str:
    """Turn a Hugo page into plain Markdown."""
    title = None
    front_matter = re.match(r"\A---\r?\n(.*?)\r?\n---\r?\n", page, re.DOTALL)
    if front_matter:
        found = re.search(r"^title:\s*(.+?)\s*$", front_matter.group(1), re.MULTILINE)
        title = found.group(1).strip("\"'") if found else None
        page = page[front_matter.end():]

    page = re.sub(r"<!--.*?-->", "", page, flags=re.DOTALL)
    page = re.sub(r"\{\{<\s*comment\s*>\}\}.*?\{\{<\s*/comment\s*>\}\}", "", page, flags=re.DOTALL)
    page = re.sub(r"\{\{<\s*mermaid\b.*?\{\{<\s*/mermaid\s*>\}\}", "", page, flags=re.DOTALL)
    page = re.sub(r"\{\{[<%]\s*glossary_tooltip\b.*?[>%]\}\}", _tooltip, page, flags=re.DOTALL)
    page = re.sub(
        r'\{\{[<%]\s*heading\s+"(\w+)"\s*[>%]\}\}',
        lambda m: _HEADINGS.get(m.group(1), m.group(1)),
        page,
    )
    page = re.sub(r"\{\{[<%]\s*skew\b.*?[>%]\}\}", "the current version", page)
    # Any other shortcode goes; text between paired shortcodes stays.
    page = re.sub(r"\{\{[<%].*?[>%]\}\}", "", page, flags=re.DOTALL)
    page = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", page)            # images
    page = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", page)         # links -> text
    page = re.sub(r"[ \t]*\{#[\w-]+\}", "", page)                # heading anchors
    page = re.sub(r"\n{3,}", "\n\n", page).strip()
    return f"# {title}\n\n{page}\n" if title else page + "\n"


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "corpus-builder"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def main() -> None:
    tree = json.loads(
        _get(f"https://api.github.com/repos/{_REPO}/git/trees/{_COMMIT}?recursive=1")
    )
    prefixes = tuple(_BASE + section for section in _SECTIONS)
    pages = [
        item["path"]
        for item in tree["tree"]
        if item["path"].startswith(prefixes) and item["path"].endswith(".md")
    ]

    _OUTPUT.mkdir(parents=True, exist_ok=True)
    for path in pages:
        raw = _get(f"https://raw.githubusercontent.com/{_REPO}/{_COMMIT}/{path}")
        (_OUTPUT / output_name(path)).write_text(clean(raw.decode("utf-8")), encoding="utf-8")

    (_OUTPUT / "ATTRIBUTION").write_text(
        "Pages from the Kubernetes documentation, (c) The Kubernetes Authors,\n"
        "licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).\n"
        f"Source: https://github.com/{_REPO} at commit {_COMMIT}.\n"
        "Modified: website markup, images and link targets removed.\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(pages)} pages to {_OUTPUT}")


if __name__ == "__main__":
    main()
