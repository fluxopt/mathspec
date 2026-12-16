# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Per-format spelling the golden document does not pin, and what compiles."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import mathspec.__main__ as front
from mathspec import to_spec, typeset_line
from mathspec._typesetting import FORMATS, to_markdown, to_typst, typeset
from mathspec._typesetting.format import OPERATOR_NAMES
from tests.fixtures import DISPATCH_MODEL, EXAMPLES, varied
from tests.typesetting import golden
from tests.typesetting.fixtures import EVERY_FORMAT, TYPST_SYMBOLS

if TYPE_CHECKING:
    from mathspec._typesetting import FormatName
    from mathspec._typesetting.format import Format


def _math_spans(markdown: str) -> list[str]:
    """Every span in *markdown* that GitHub hands to MathJax, and nothing outside one."""
    return _BLOCK.findall(markdown) + _INLINE.findall(_BLOCK.sub('', markdown))


_BLOCK = re.compile(r'^```math\n(.+?)\n```$', re.DOTALL | re.MULTILINE)
"""Every math span of a Markdown document: a `math` fence, then the verbatim
inline pair."""

_INLINE = re.compile(r'\$`([^`\n]+)`\$')

_ENTRIES = [*to_spec(golden.MODEL).constraints, *to_spec(golden.MODEL).expressions]
"""Every line the golden model can be asked for on its own — the constructs
whose spelling the two formats have to agree on, all of them."""


def test_typst_standalone_adds_page_setup():
    assert to_typst(DISPATCH_MODEL, standalone=True).startswith('#set page')
    assert not to_typst(DISPATCH_MODEL).startswith('#set page'), 'a fragment carries no page setup'


@pytest.fixture(scope='module')
def typst():
    return pytest.importorskip('typst', reason='typst is a dev dependency; the bare install skips it')


def test_typst_output_with_a_symbol_table_compiles(typst, tmp_path: Path):
    """The gap that let #321 through: the compile test never ran with `symbols=`."""
    source = tmp_path / 'symbols.typ'
    source.write_text(to_typst(DISPATCH_MODEL, symbols=TYPST_SYMBOLS, standalone=True))
    typst.compile(str(source), output=str(tmp_path / 'symbols.pdf'))


def test_every_typst_operator_compiles(typst, tmp_path: Path):
    probe = tmp_path / 'operators.typ'
    probe.write_text('\n'.join(f'$ a {FORMATS["typst"].operators[name]} b $' for name in sorted(OPERATOR_NAMES)))
    typst.compile(str(probe), output=str(tmp_path / 'operators.pdf'))


@EVERY_FORMAT
@pytest.mark.parametrize(
    'options', [pytest.param({}, id='with-a-legend'), pytest.param({'legend': False}, id='without-one')]
)
def test_the_model_description_opens_the_document(name: FormatName, fmt: Format, options: dict):
    described = varied(DISPATCH_MODEL, description='least-cost dispatch of a generator fleet')
    out = typeset(described, name, **options)
    assert 'least-cost dispatch of a generator fleet' in out
    assert out.index('least-cost dispatch') < out.index(fmt.operators['min']), 'it opens the document'
    assert 'least-cost dispatch' not in typeset(DISPATCH_MODEL, name), 'a model without one prints no empty paragraph'


SPECIALS = r'flow to link_to, 100% & #1 costs $5 {net} ~ ^ \ *star* @ref <label> a/b [x] `raw`'
"""Every character the three formats have to escape, in prose a
modeller would plausibly write: the underscore in a coordinate's name is
what #827 hit, on a description `examples/ports/pypsa_ac_dc.yaml` carried."""

ESCAPED = {
    'latex': (
        r'link\_to',
        r'100\% \& \#1',
        r'\$5 \{net\}',
        r'\textasciitilde{} \textasciicircum{} \textbackslash{}',
        r'*star* @ref <label> a/b [x] \texttt{raw}',
    ),
    'typst': (r'link\_to', r'100% & \#1', r'\$5 {net}', r'\~ ^ \\', r'\*star\* \@ref \<label\> a\/b \[x\] `raw`'),
    'markdown': (r'link\_to', r'100% & \#1', r'\$5 {net}', r'\~ ^ \\', r'\*star\* @ref \<label\> a/b \[x\] `raw`'),
}


@pytest.mark.parametrize('notation', sorted(ESCAPED), ids=sorted(ESCAPED))
@pytest.mark.parametrize('position', ['file', 'entry'], ids=['file-description', 'entry-description'])
def test_a_description_sets_as_text_rather_than_as_markup(notation: str, position: str):
    """A `description:` is prose in no notation, so a special in it is a character rather than an instruction (#827)."""
    where = 'description' if position == 'file' else 'parameters.load.description'
    out = typeset(varied(DISPATCH_MODEL, **{where: SPECIALS}), notation)
    for expected in ESCAPED[notation]:
        assert expected in out, 'each special is escaped, and a character the notation reads as text is left alone'
    assert SPECIALS not in out, 'the raw prose reached the document unescaped'


SPANNED = "PyPSA's `p_nom` column, ` unpaired"
"""A name in backticks, with the special every format escapes inside it, and a
lone backtick after it — a character, since nothing closes it."""

SPANNED_AS = {
    'latex': r"PyPSA's \texttt{p\_nom} column, ` unpaired",
    'typst': r"PyPSA's `p_nom` column, \` unpaired",
    'markdown': r"PyPSA's `p_nom` column, \` unpaired",
}


@pytest.mark.parametrize('notation', sorted(SPANNED_AS), ids=sorted(SPANNED_AS))
def test_a_name_in_backticks_in_a_description_sets_in_monospace(notation: str):
    """A backtick span is the one notation a description carries, and every format sets it the same way (#401)."""
    out = typeset(varied(DISPATCH_MODEL, **{'parameters.load.description': SPANNED}), notation)
    assert SPANNED_AS[notation] in out, (
        'the span is monospace, its underscore escaped where the format needs it, and the lone backtick a character'
    )


MODEL = str(golden.MODEL)
"""The golden model, not `examples/dispatch.yaml`: the CLI travels with the
renderer and this fixture travels with both."""


def test_check_prints_nothing_for_a_canonical_file(capsys):
    assert front.main(['check', str(EXAMPLES / 'dispatch.yaml')]) == 0
    assert capsys.readouterr() == ('', ''), 'no advice, no output'


def test_check_accepts_the_model_that_carries_every_construct(capsys):
    assert front.main(['check', str(golden.MODEL)]) == 0, 'the whole language loads'
    assert capsys.readouterr() == ('', ''), 'no advice, no output'


def test_check_reads_a_curve_as_written(capsys):
    assert front.main(['check', str(EXAMPLES / 'piecewise.yaml')]) == 0, 'a curve left as written is checked as written'
    assert capsys.readouterr() == ('', ''), 'no advice, no output'
    with pytest.raises(SystemExit) as left:
        front.main(['check', str(EXAMPLES / 'piecewise.yaml'), '--expand'])
    assert left.value.code == 2, 'check has no --expand, since it would change nothing'


def test_the_shell_front_needs_no_import_outside_the_package():
    tree = ast.parse(Path(front.__file__).read_text())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split('.')[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split('.')[0])

    assert roots <= sys.stdlib_module_names | {'mathspec'}, f'the shell front grew a dependency: {roots}'


def test_inline_expressions_substitutes_the_named_expressions_away(capsys):
    assert front.main(['latex', MODEL, '--no-legend']) == 0
    defined = capsys.readouterr().out
    assert front.main(['latex', MODEL, '--no-legend', '--inline-expressions']) == 0
    expanded = capsys.readouterr().out
    assert r'\mathit{spend}' in defined and r'\mathit{spend}' not in expanded


def test_expand_prints_the_rows_the_entries_state_rather_than_the_entries(capsys):
    assert front.main(['latex', MODEL, '--no-legend']) == 0
    stated = capsys.readouterr().out
    assert front.main(['latex', MODEL, '--no-legend', '--expand']) == 0
    written = capsys.readouterr().out

    assert r'\mathrm{pwl}' in stated and r'\mathrm{pwl}' not in written, 'the curve prints as a curve, once'
    assert r'\mathrm{SOS}' in stated and r'\mathrm{SOS}' not in written, 'and the set as a set, once'
    assert r'\mathit{hull\_curve\_lam}' in written, 'the weights print where the rows do'


def test_a_format_nothing_can_render_is_refused_rather_than_guessed():
    with pytest.raises(SystemExit) as raised:
        front.main(['docx', MODEL])
    assert raised.value.code != 0


def test_markdown_keeps_names_out_of_the_math():
    """A name is not math, so the label goes outside the `$$` as the code span prose has."""
    md = to_markdown(DISPATCH_MODEL, legend=False)
    assert '**`balance`**' in md
    assert all('balance' not in span for span in _math_spans(md)), (
        'the label is the code span above the block, not a term in it'
    )


def test_markdown_delimits_math_the_one_way_github_hands_over_verbatim():
    r"""GitHub runs Markdown's escape pass inside a `$…$` span, so the math has to be delimited out of its reach."""
    md = typeset(golden.MODEL, 'markdown', standalone=True)
    assert _math_spans(md), 'the golden model prints math to scan'
    assert r'$\mathrm' not in md and '$$' not in md, 'no span is left in the pair GitHub reaches into'
    assert r'\mathrm{bp\_x}' in md, 'the escape TeX needs survives, because nothing is going to eat it'


@pytest.mark.parametrize('entry', sorted(_ENTRIES), ids=sorted(_ENTRIES))
def test_markdown_prints_the_math_latex_prints(entry: str):
    r"""Markdown's math *is* LaTeX's, and the delimiters are now the whole of the difference."""
    assert typeset_line(golden.MODEL, entry, 'markdown') == typeset_line(golden.MODEL, entry, 'latex')
