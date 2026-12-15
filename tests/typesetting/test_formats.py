# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Per-format spelling the golden document does not pin, and what compiles."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mathspec._typesetting import FORMATS, to_latex, to_markdown, to_typst, typeset
from mathspec._typesetting.format import OPERATOR_NAMES
from tests.fixtures import DISPATCH_MODEL, varied
from tests.typesetting import golden
from tests.typesetting.fixtures import EVERY_FORMAT, TYPST_SYMBOLS

if TYPE_CHECKING:
    from pathlib import Path

    from mathspec._typesetting import FormatName
    from mathspec._typesetting.format import Format


def test_latex_numbering_can_be_turned_off():
    assert r'\begin{align*}' in to_latex(DISPATCH_MODEL, numbered=False)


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
    """Only a handful of operators appear in `examples/`; the rest would otherwise first fail on somebody's own model."""
    probe = tmp_path / 'operators.typ'
    probe.write_text('\n'.join(f'$ a {FORMATS["typst"].operators[name]} b $' for name in sorted(OPERATOR_NAMES)))
    typst.compile(str(probe), output=str(tmp_path / 'operators.pdf'))


@EVERY_FORMAT
@pytest.mark.parametrize(
    'options', [pytest.param({}, id='with-a-legend'), pytest.param({'legend': False}, id='without-one')]
)
def test_the_model_description_opens_the_document(name: FormatName, fmt: Format, options: dict):
    """What the file says it is, printed before anything it declares — and printed with `legend=False` too, since it is not a symbol table."""
    described = varied(DISPATCH_MODEL, description='least-cost dispatch of a generator fleet')
    out = typeset(described, name, **options)
    assert 'least-cost dispatch of a generator fleet' in out
    assert out.index('least-cost dispatch') < out.index(fmt.operators['min']), 'it opens the document'
    assert 'least-cost dispatch' not in typeset(DISPATCH_MODEL, name), 'a model without one prints no empty paragraph'


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


#: Every character the three formats have to escape, in prose a
#: modeller would plausibly write: the underscore in a coordinate's name is
#: what #827 hit, on a description `examples/ports/pypsa_ac_dc.yaml` carried.
SPECIALS = r'flow to link_to, 100% & #1 costs $5 {net} ~ ^ \ *star* @ref <label> a/b [x] `raw`'

ESCAPED = {
    'latex': (
        r'link\_to',
        r'100\% \& \#1',
        r'\$5 \{net\}',
        r'\textasciitilde{} \textasciicircum{} \textbackslash{}',
        r'*star* @ref <label> a/b [x] \texttt{raw}',
    ),
    'typst': (
        r'link\_to',
        r'100% & \#1',
        r'\$5 {net}',
        r'\~ ^ \\',
        r'\*star\* \@ref \<label\> a\/b \[x\] `raw`',
    ),
    'markdown': (
        r'link\_to',
        r'100% & \#1',
        r'\$5 {net}',
        r'\~ ^ \\',
        r'\*star\* @ref \<label\> a/b \[x\] `raw`',
    ),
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


#: A name in backticks, with the special every format escapes inside it, and a
#: lone backtick after it — a character, since nothing closes it.
SPANNED = "PyPSA's `p_nom` column, ` unpaired"

SPANNED_AS = {
    'latex': r"PyPSA's \texttt{p\_nom} column, ` unpaired",
    'typst': r"PyPSA's `p_nom` column, \` unpaired",
    'markdown': r"PyPSA's `p_nom` column, \` unpaired",
}


@pytest.mark.parametrize('notation', sorted(SPANNED_AS), ids=sorted(SPANNED_AS))
def test_a_backticked_name_in_a_description_sets_in_monospace(notation: str):
    """A backtick span is the one notation a description carries, and every format sets it the same way (#401)."""
    out = typeset(varied(DISPATCH_MODEL, **{'parameters.load.description': SPANNED}), notation)
    assert SPANNED_AS[notation] in out, (
        'the span is monospace, its underscore escaped where the format needs it, and the lone backtick a character'
    )


@pytest.mark.parametrize(
    'model',
    [
        pytest.param(golden.MODEL, id='the-golden-model'),
        pytest.param(varied(DISPATCH_MODEL, description=SPECIALS), id='every-special'),
    ],
)
def test_a_description_of_every_special_compiles(typst, tmp_path: Path, model):
    """Escapes that are *present* are not necessarily *right*, and only a compiler says which."""
    source = tmp_path / 'specials.typ'
    source.write_text(to_typst(model, standalone=True))
    typst.compile(str(source), output=str(tmp_path / 'specials.pdf'))


def test_typst_prose_escapes_what_typst_reads_as_markup(typst, tmp_path: Path):
    described = varied(DISPATCH_MODEL, description='- a list? a // comment [a link] and = a heading')
    typ = to_typst(described, standalone=True)
    assert r'\- a list? a \/\/ comment \[a link\] and = a heading' in typ, (
        'a leading list marker, a comment and a link are escaped, and an inline `=` is no heading'
    )
    source = tmp_path / 'prose.typ'
    source.write_text(typ)
    typst.compile(str(source), output=str(tmp_path / 'prose.pdf'))


def test_markdown_glossary_cells_survive_a_pipe_and_a_newline():
    described = varied(DISPATCH_MODEL, **{'parameters.load.description': 'a | b\nc'})
    md = to_markdown(described)
    assert r'| `load` over $`\mathcal{T}`$ — a \| b c |' in md, (
        'the pipe is escaped and the newline folded, so the cell stays one cell'
    )


def test_latex_glossary_item_guards_a_bracket_in_the_symbol():
    tex = to_latex(DISPATCH_MODEL, symbols={'notation': 'latex', 'names': {'load': 'L^{[k]}'}})
    assert r'\item[{$L^{[k]}$}]' in tex, (
        r'the symbol is braced, so \item does not read its bracket as the optional argument'
    )
