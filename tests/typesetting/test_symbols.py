# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""The symbol table."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mathspec._typesetting import to_latex, to_markdown, to_typst, typeset, typeset_symbols
from mathspec._typesetting.format import number
from mathspec._validation import to_spec
from mathspec.errors import SchemaError
from tests.fixtures import DISPATCH_MODEL, varied
from tests.typesetting import golden
from tests.typesetting.fixtures import EVERY_FORMAT, TYPST_SYMBOLS

if TYPE_CHECKING:
    from mathspec._typesetting import FormatName
    from mathspec._typesetting.format import Format


DEFAULTED = varied(
    DISPATCH_MODEL,
    **{
        'dimensions.bus': {'dtype': 'str'},
        'mappings.generator.bus': {'dim': 'bus', 'missing': 'absent'},
        'parameters.p_max.missing': 1000,
        'parameters.cost.missing': 1,
        'parameters.load.missing': 0,
        'parameters.floor': {'dims': [], 'missing': -1},
        'parameters.online': {'dims': ['generator'], 'dtype': 'bool', 'missing': True},
        'parameters.p_set': {'dims': ['generator'], 'missing': 'absent'},
        'parameters.ramp': {'dims': ['generator']},
    },
)


@EVERY_FORMAT
def test_the_legend_prints_what_a_missing_row_means(name: FormatName, fmt: Format):
    """The legend printed a value and left out a reading, so `absent`, `0` and a partial map looked complete."""
    out = typeset(DEFAULTED, name)
    for shown in (
        fmt.math(number(1000, fmt)),
        fmt.math(number(-1, fmt)),
        fmt.math('1'),
        fmt.mono('true'),
        fmt.math(number(0, fmt)),
        fmt.mono('absent'),
    ):
        assert f'{shown} where the data has no row' in out
    absent = f'{fmt.mono("generator[bus]")} is {fmt.mono("absent")} where the data gives no label'
    assert absent in out, 'a mapping that may give no label says so beside its subject'
    assert out.count('where the data has no row') == 6, (
        'six parameters say what a missing row means; `ramp` keeps the default, refused, and says nothing'
    )
    assert out.count('where the data gives no label') == 2, (
        'the mapping says it under its subject and under its dimension'
    )


#: The dispatch model with a masked variable of each reading.
MASKED = varied(
    DISPATCH_MODEL,
    **{
        'parameters.on': {'dims': ['generator'], 'dtype': 'bool', 'missing': False},
        'variables.spill': {'dims': ['snapshot', 'generator'], 'where': 'on', 'missing': 0},
        'variables.store': {'dims': ['snapshot', 'generator'], 'where': 'on'},
    },
)


#: The dispatch model with a curve on it, so one model has two readings and one
#: table has to spell both.
CURVED = varied(
    DISPATCH_MODEL,
    **{
        'dimensions.bp': {'dtype': 'int', 'ordered': True},
        'parameters.bp_x': {'dims': ['generator', 'bp']},
        'parameters.bp_y': {'dims': ['generator', 'bp']},
        'variables.op_cost': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0}},
        'piecewise.curve': {
            'along': 'bp',
            'dims': ['snapshot', 'generator'],
            'links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y']},
        },
    },
)


def test_one_table_spells_the_entries_a_file_states_and_the_rows_they_state():
    """The weights are named after the entry, which no equation can carry, and the table that renames them has to render the file they came from too."""
    spec = to_spec(CURVED)
    table = {'notation': 'latex', 'names': {'curve_lam': r'\lambda'}}

    assert r'\lambda' not in to_latex(spec, symbols=table, legend=False), 'no weight stands where the curve prints'
    assert r'\lambda_{b,g,t}' in to_latex(spec.expand(), symbols=table, legend=False)


def test_a_misspelled_name_is_still_a_typo_where_a_formulation_could_have_emitted_it():
    with pytest.raises(SchemaError, match="Did you mean 'curve_lam'"):
        to_latex(CURVED, symbols={'notation': 'latex', 'names': {'curve_laam': 'x'}})


@pytest.mark.parametrize(
    ('symbols', 'match'),
    [
        pytest.param({'names': {'p_maxx': 'x'}}, "Did you mean 'p_max'", id='a-misspelled-name'),
        pytest.param(
            {'dimensions': {'generatr': {'index': 'g'}}},
            "Did you mean 'generator'",
            id='a-misspelled-dimension',
        ),
        pytest.param({'symbols': {'p': 'x'}}, 'unknown section', id='an-unknown-section'),
        pytest.param(
            {'descriptions': {'p': 'the output'}},
            r"unknown section\(s\) \['descriptions'\]",
            id='a-table-still-carrying-descriptions',
        ),
        pytest.param({'dimensions': {'generator': {'letter': 'g'}}}, 'unknown key', id='an-unknown-key'),
        pytest.param({'dimensions': ['generator']}, 'dimensions: must be a mapping', id='a-section-that-is-a-list'),
        pytest.param({'names': 'p_max'}, 'names: must be a mapping', id='a-section-that-is-a-string'),
    ],
)
def test_an_entry_naming_nothing_is_an_error_with_the_near_miss(symbols, match):
    """A silent typo means a symbol that never applies and a reader who never finds out — so it fails, and says what it probably meant."""
    with pytest.raises(SchemaError, match=match):
        to_latex(DISPATCH_MODEL, symbols={'notation': 'latex', **symbols})


@pytest.mark.parametrize(
    ('render', 'symbols', 'match'),
    [
        pytest.param(
            to_typst,
            {'notation': 'latex', 'names': {'p_max': r'\bar p'}},
            'written in latex, but this render is typst',
            id='a-latex-table-into-typst',
        ),
        pytest.param(to_latex, TYPST_SYMBOLS, 'written in typst, but this render is latex', id='typst-table-latex'),
        pytest.param(
            to_markdown, TYPST_SYMBOLS, 'written in typst, but this render is latex', id='typst-table-markdown'
        ),
        pytest.param(to_latex, {'names': {'p': 'x'}}, "'notation:' is missing", id='a-table-that-does-not-say'),
        pytest.param(
            to_latex,
            {'notation': 'latx', 'names': {'p': 'x'}},
            "unknown notation 'latx'. Valid notations",
            id='a-notation-outside-the-vocabulary',
        ),
    ],
)
def test_a_table_in_the_wrong_notation_refuses(render, symbols, match):
    """#321 was this failing silently — LaTeX passed into a Typst document, breaking three tools later; now it stops at the call, naming both notations."""
    with pytest.raises(SchemaError, match=match):
        render(DISPATCH_MODEL, symbols=symbols)


def test_an_empty_override_is_used_not_fallen_through():
    tex = to_latex(DISPATCH_MODEL, symbols={'notation': 'latex', 'names': {'p_max': ''}})
    assert r'p^{\mathrm{max}}' not in tex, 'an entry in the table is used verbatim, even empty — never re-derived'


@EVERY_FORMAT
def test_typeset_symbols_returns_the_symbols_the_document_prints(name: FormatName, fmt: Format):
    """A tool that lays out its own legend reads each symbol as `typeset` prints it."""
    symbols = typeset_symbols(golden.MODEL, name)
    printed = typeset(golden.MODEL, name)
    returned = [*symbols.name.values(), *symbols.index.values(), *symbols.set.values()]
    assert [s for s in returned if s not in printed] == [], 'every returned symbol appears in the typeset document'
