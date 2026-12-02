# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/decomposition.md`, run rather than read: one spec into its master and subproblem, end to end.

The page's YAML block is the source spec, written to disk under the name its
title gives. Its Python blocks run in page order in one namespace, and a
``text`` block right after a Python block is what that block prints, or the
error it raises, byte for byte. The tables of names are checked against the
split the page made, so a page that drifts from `benders` fails here.
"""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / 'docs'
PAGE = DOCS / 'reference' / 'decomposition.md'
HOWTO = DOCS / 'howto' / 'see-a-benders-split.md'

_FENCE = re.compile(r'^```(?P<lang>yaml|python|text)(?P<info>[^\n]*)\n(?P<code>.*?)^```$', re.DOTALL | re.MULTILINE)


def _fences(page: Path = PAGE) -> list[tuple[str, str, str]]:
    """Every fenced ``yaml``, ``python`` and ``text`` block at the left margin, as ``(lang, info, code)``, in page order.

    A block inside a tab is indented, and a generator writes it, so it is not read here.
    """
    return [(m['lang'], m['info'], m['code']) for m in _FENCE.finditer(page.read_text())]


def _checked(fences: list[tuple[str, str, str]]) -> int:
    """Run every Python block in order, compare each to the ``text`` block after it, and count the comparisons."""
    namespace: dict[str, object] = {}
    checked = 0
    for (lang, _, code), following in zip(fences, [*fences[1:], ('', '', '')], strict=True):
        if lang != 'python':
            continue
        printed = _printed(code, namespace)
        if following[0] == 'text':
            assert printed.rstrip('\n') == following[2].rstrip('\n'), (
                f'the page shows other output than this block prints:\n{code}'
            )
            checked += 1
    return checked


def _printed(code: str, namespace: dict[str, object]) -> str:
    """What *code* prints, or the error it raises as ``Name: message``."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            exec(compile(code, str(PAGE), 'exec'), namespace)  # the page is the input, so running it is the point
        except Exception as raised:
            out.write(f'{type(raised).__name__}: {raised}\n')
    return out.getvalue()


def test_every_block_on_the_page_prints_what_the_page_shows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fences = _fences()
    sources = [(info, code) for lang, info, code in fences if lang == 'yaml']
    assert len(sources) == 1, 'the page states one source spec'
    info, code = sources[0]
    (tmp_path / re.search(r'title="([^"]+)"', info)[1]).write_text(code)

    assert _checked(fences) == 4, 'the subproblem, the master and two refusals are each checked against the page'


def test_the_howto_runs_on_the_spec_its_source_tab_shows(tmp_path, monkeypatch):
    """The tabs are generated from `tests/benders/where-and-assumptions/`, so the how-to runs on that source."""
    monkeypatch.chdir(tmp_path)
    case = Path(__file__).parent / 'benders' / 'where-and-assumptions'
    (tmp_path / 'source.yaml').write_text((case / 'source.yaml').read_text())
    assert _checked(_fences(HOWTO)) == 1, 'the check of the split is compared against the page'


def _names_in_table(heading: str) -> list[str]:
    """The backticked names in the first column of the table under *heading*."""
    section = PAGE.read_text().split(f'\n{heading}\n', 1)[1].split('\n## ', 1)[0]
    return re.findall(r'^\| `([^`]+)`', section, re.MULTILINE)


def test_the_page_names_every_entry_the_split_adds():
    """The tables write a first-stage variable as ``v``; the split adds exactly those names, and no other."""
    import mathspec as ms

    split = ms.benders(_source(), ['cap'])
    added = {
        *split.fixed.values(),
        *split.fixing.values(),
        split.recourse,
        split.recourse_lower,
        *(
            name
            for cuts in (split.optimality, split.feasibility)
            for name in (cuts.dimension, cuts.constant, cuts.constraint, *cuts.slopes.values())
        ),
    }
    named = {name.replace('v_', 'cap_') for name in _names_in_table('## The names `benders` adds')}
    assert named == added, 'the page lists every name the split adds, and only those'


def test_the_attached_data_is_what_each_spec_declares_beyond_the_source():
    """Each spec declares the source's parameters it reads, and the page names the rest a tool attaches."""
    import mathspec as ms

    source = ms.to_spec(_source())
    split = ms.benders(source, ['cap'])
    section = PAGE.read_text().split('\n## What a tool attaches to each spec\n', 1)[1].split('\n## ', 1)[0]
    rows = dict(re.findall(r'^\| the (subproblem|master) +\| (.*?) *\|$', section, re.MULTILINE))
    for spec, row in ((split.sub, rows['subproblem']), (split.master, rows['master'])):
        added = set(spec.parameters) - set(source.parameters)
        stated = set(re.findall(r'`([^`]+)`', row))
        assert {name for name in added if not name.startswith(('cap_', 'optimality_', 'feasibility_'))} <= stated, (
            'a parameter a tool attaches is named in the row'
        )
    assert set(split.sub.parameters) - set(source.parameters) == {'cap_fixed'}, 'the subproblem adds only the fixing'


def _source() -> str:
    """The page's source spec, as YAML text."""
    return next(code for lang, _, code in _fences() if lang == 'yaml')
