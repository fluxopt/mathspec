# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Per-format spelling the golden document does not pin, and what compiles."""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import mathspec.__main__ as front
from mathspec._typesetting import FORMATS, to_latex, to_markdown, to_typst, typeset
from mathspec._typesetting.format import OPERATOR_NAMES
from tests.fixtures import DISPATCH_MODEL, EXAMPLES, varied
from tests.typesetting import golden
from tests.typesetting.fixtures import EVERY_FORMAT, TYPST_SYMBOLS

if TYPE_CHECKING:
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


# ---------------------------------------------------------------------------
# The shell front — `python -m mathspec <command> spec.yaml`.
# ---------------------------------------------------------------------------


#: The golden model, not `examples/dispatch.yaml`: the CLI travels with the
#: renderer and this fixture travels with both.
MODEL = str(golden.MODEL)


def _commands() -> dict[str, argparse.ArgumentParser]:
    """The subcommands the front actually registered, each with its parser."""
    for action in front.parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices
    raise AssertionError('the front registered no subcommands at all')


def test_the_commands_are_the_three_readers_and_the_formats_and_nothing_else():
    """The one claim the module makes about itself, in both directions."""
    assert set(_commands()) == set(FORMATS) | {'check', 'canonical', 'diff'}


UNUSED_DIMENSION = """
dimensions:
  g: {dtype: str}
  spare: {dtype: str}
parameters:
  c: {dims: [g]}
variables:
  p: {dims: [g], bounds: {lower: 0}}
objective: {sense: minimize, expression: "sum(p * c)"}
"""


def test_check_prints_nothing_for_a_clean_file(capsys):
    assert front.main(['check', str(EXAMPLES / 'dispatch.yaml')]) == 0
    assert capsys.readouterr() == ('', ''), 'no advice, no output'


def test_check_accepts_the_model_that_carries_every_construct(capsys):
    """The golden model exercises every operator and every edge policy, so `check` accepting it is the claim that the whole language loads through one door — and that none of it draws advice."""
    assert front.main(['check', str(golden.MODEL)]) == 0, 'the whole language loads'
    assert capsys.readouterr() == ('', ''), 'no advice, no output'


def test_check_reads_a_curve_as_written(capsys):
    """`check` expanded every curve on the user's behalf, then refused a curve without `--expand`; either way it read a file differently from the typeset commands, which print it as written."""
    assert front.main(['check', str(EXAMPLES / 'piecewise.yaml')]) == 0, 'a curve left as written is checked as written'
    assert capsys.readouterr() == ('', ''), 'no advice, no output'
    with pytest.raises(SystemExit) as left:
        front.main(['check', str(EXAMPLES / 'piecewise.yaml'), '--expand'])
    assert left.value.code == 2, 'check has no --expand, since it would change nothing'


def _carries(stream: str, said: str) -> bool:
    """*stream* mentions *said*, or is silent where *said* is empty."""
    return said in stream if said else stream == ''


@pytest.mark.parametrize(
    ('yaml', 'status', 'out', 'err'),
    [
        pytest.param(UNUSED_DIMENSION, 0, "dimension 'spare' is never used", '', id='advice'),
        pytest.param(
            UNUSED_DIMENSION.replace('sum(p * c)', 'sum(p * nope)'), 1, '', "'nope' not found", id='a-refusal'
        ),
    ],
)
def test_check_puts_advice_on_stdout_and_a_refusal_on_stderr(tmp_path, capsys, yaml, status, out, err):
    model = tmp_path / 'm.yaml'
    model.write_text(yaml)
    assert front.main(['check', str(model)]) == status, 'advice is not a refusal, and a refusal is status one'
    captured = capsys.readouterr()
    assert _carries(captured.out, out), 'advice goes to stdout, and nothing else does'
    assert _carries(captured.err, err), 'a refusal goes to stderr, and nothing else does'


def test_the_shell_front_costs_no_dependency():
    """It is stdlib argparse over `typeset`, and that is a decision: an optional extra would stop `python -m mathspec latex` working on a bare install."""
    tree = ast.parse(Path(front.__file__).read_text())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split('.')[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split('.')[0])

    assert roots <= sys.stdlib_module_names | {'mathspec'}, f'the shell front grew a dependency: {roots}'


@pytest.mark.parametrize('fmt', sorted(FORMATS))
def test_every_format_renders_to_stdout_and_to_a_file(fmt, tmp_path, capsys):
    """Both outputs, because `-o` is the one a Makefile actually uses."""
    assert front.main([fmt, MODEL]) == 0
    streamed = capsys.readouterr().out
    assert streamed.strip(), f'{fmt} rendered nothing'

    out = tmp_path / f'model.{fmt}'
    assert front.main([fmt, MODEL, '-o', str(out)]) == 0
    assert out.read_text() == streamed


def test_inline_expressions_substitutes_the_named_expressions_away(capsys):
    """`spend` is the golden model's plain expression: defined once by default, gone once inlined."""
    assert front.main(['latex', MODEL, '--no-legend']) == 0
    defined = capsys.readouterr().out
    assert front.main(['latex', MODEL, '--no-legend', '--inline-expressions']) == 0
    expanded = capsys.readouterr().out
    assert r'\mathit{spend}' in defined and r'\mathit{spend}' not in expanded


def test_expand_prints_the_rows_the_entries_state_rather_than_the_entries(capsys):
    """A shell cannot write `spec.expand()`, so the flag is the composition."""
    assert front.main(['latex', MODEL, '--no-legend']) == 0
    stated = capsys.readouterr().out
    assert front.main(['latex', MODEL, '--no-legend', '--expand']) == 0
    written = capsys.readouterr().out

    assert r'\mathrm{pwl}' in stated and r'\mathrm{pwl}' not in written, 'the curve prints as a curve, once'
    assert r'\mathrm{SOS}' in stated and r'\mathrm{SOS}' not in written, 'and the set as a set, once'
    assert r'\mathit{hull\_curve\_lam}' in written, 'the weights print where the rows do'


def test_a_format_nothing_can_render_is_refused_rather_than_guessed():
    """The failure worth excluding is a front that writes an empty file."""
    with pytest.raises(SystemExit) as raised:
        front.main(['docx', MODEL])
    assert raised.value.code != 0


def test_no_verb_binds_data():
    """The rule the module docstring states, checked rather than asserted."""
    banned = {'--source', '--coords', '--data'}
    for name, command in _commands().items():
        flags = {option for action in command._actions for option in action.option_strings}
        assert not (flags & banned), f'{name} attaches data: {sorted(flags & banned)}'
