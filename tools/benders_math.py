# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""The Benders how-to's source, master and subproblem tabs, from the splits the suite compares.

    pixi run python -m tools.benders_math           # rewrite every block
    pixi run python -m tools.benders_math --check   # fail if one has drifted

Each block is one row of tabs, a spec per tab, and each spec holds its file and
the math the typesetter prints from it. The inner tabs share their labels, so
``content.tabs.link`` switches every one of them on the page at once.
"""

from __future__ import annotations

from mathspec import to_spec
from mathspec._typesetting import to_markdown
from tools._page import ROOT, splice
from tools._page import main as page_main
from tools.expansion_math import HEADING, tab

PAGE = ROOT / 'docs' / 'howto' / 'see-a-benders-split.md'
CASES = ROOT / 'tests' / 'benders'

#: Each block on the page: the specs a reader compares, as a tab title and the
#: file under `tests/benders/` that holds that spec.
BLOCKS: dict[str, list[tuple[str, str]]] = {
    'split': [
        ('Source', 'where-and-assumptions/source.yaml'),
        ('Master', 'where-and-assumptions/master.yaml'),
        ('Subproblem', 'where-and-assumptions/sub.yaml'),
    ],
}


def math(path: str) -> str:
    """The document the typesetter prints from *path*, its headings as labels so the table of contents stays short."""
    printed = to_markdown(to_spec(CASES / path), numbered=False, legend=False).strip()
    return HEADING.sub(r'_\1_', printed)


def stage(path: str) -> str:
    """One spec: the file, and the math beside it."""
    return '\n\n'.join((tab('YAML', f'```yaml\n{(CASES / path).read_text().strip()}\n```'), tab('Math', math(path))))


def block(name: str) -> str:
    """The row of tabs for block *name*, a spec per tab."""
    return '\n\n'.join(tab(title, stage(path)) for title, path in BLOCKS[name])


def rendered_page(page: str) -> str:
    """Prettier wants a blank line on each side of the markers, so each block carries them."""
    for name in BLOCKS:
        page = splice(page, f'<!-- benders:{name}:begin -->', f'<!-- benders:{name}:end -->', f'\n{block(name)}\n')
    return page


def main(argv: list[str] | None = None) -> int:
    return page_main(argv, {PAGE: rendered_page}, 'benders_math')


if __name__ == '__main__':
    raise SystemExit(main())
