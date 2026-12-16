# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Properties of the walk, asserted for every format; and the symbol derivation."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest

from mathspec import to_latex, to_spec, typeset, typeset_line
from mathspec._typesetting import FORMATS, SymbolTable, to_markdown, to_typst, typeset_symbols
from mathspec._typesetting.format import OPERATOR_NAMES, number
from mathspec._typesetting.symbols import _derive_name_symbol, chosen_expressions, resolve
from mathspec.errors import LanguageError, SchemaError
from tests.fixtures import (
    DISPATCH_MODEL,
    EXAMPLES,
    OPERATOR_PROBES,
    SPECS,
    entries_reversed,
    raw_of,
    sets_reversed,
    varied,
)
from tests.fixtures import DISPATCH_MODEL as DISPATCH
from tests.typesetting import golden
from tests.typesetting.fixtures import EVERY_FORMAT, LATEX, TYPST_SYMBOLS

if TYPE_CHECKING:
    from mathspec._typesetting import FormatName
    from mathspec._typesetting.format import Format
    from mathspec.spec import Spec


WITH_MARGINAL_COST = varied(
    DISPATCH_MODEL,
    **{'parameters.marginal_cost': {'dims': ['generator']}, 'objective.expression': 'sum(p * marginal_cost)'},
)

DESCRIBED = varied(
    DISPATCH_MODEL,
    **{
        'dimensions.generator.description': 'dispatchable units',
        'parameters.p_max.description': 'installed capacity',
        'variables.p.description': 'output of a generator in a snapshot',
        'expressions.spend': {'expression': 'sum(p * cost, over=generator)', 'description': 'what a snapshot costs'},
        'objective.expression': 'sum(spend)',
    },
)

MIXED = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'generator': {'dtype': 'str', 'ordered': True}},
    'parameters': {'cost': {'dims': ['generator']}, 'capex': {'dims': ['generator']}},
    'variables': {
        'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0}},
        'p_nom': {'dims': ['generator'], 'bounds': {'lower': 0}},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost) + sum(p_nom * capex)'},
}
"""An objective whose two terms carry different dims — dispatch over (t, g)
and a capital cost over (g) alone. No constraints, so every summation in the
rendered document is one the objective asked for."""


def over_generators(fmt: Format) -> str:
    """``sum over g in G``, opened but not filled — what the capital term is under."""
    return fmt.summation(f'g {fmt.operators["in"]} {fmt.script("G")}', '').rstrip()


CONNECTED = {
    'dimensions': {
        'unit': {},
        'port': {},
        't': {},
        'connection': {'over': ['unit', 'port']},
        'link': {'over': ['port', 't']},
        'bus': {},
    },
    'mappings': {'connection': {'bus': {'dim': 'bus', 'missing': 'absent'}}},
    'parameters': {'capacity': {'dims': ['unit']}},
    'variables': {'flow': {'dims': ['unit', 'port', 't'], 'where': 'connection[port, unit]', 'bounds': {'lower': 0}}},
    'objective': {'sense': 'minimize', 'expression': 'sum(flow)'},
}
"""Entries over the members of `connection`, narrowed by naming its members."""


def _connected(fmt: Format) -> str:
    """``(p, u) ∈ C, t ∈ T``: each member index bound once, by the tuple the dimension lists."""
    tuple_ = f'{fmt.parenthesise(fmt.joined(["p", "u"], ""))} {fmt.operators["in"]} {fmt.script("C")}'
    return fmt.joined([tuple_, f't {fmt.operators["in"]} {fmt.script("T")}'], '')


@EVERY_FORMAT
def test_a_format_spells_every_operator_the_walk_can_emit(name: FormatName, fmt: Format):
    assert set(fmt.operators) == OPERATOR_NAMES


def _masked(dtype: str) -> dict[str, object]:
    """One model per mask dtype: a bare parameter atom is the whole `where`."""
    return {
        'dimensions': {'g': {'dtype': 'str', 'ordered': True}},
        'parameters': {'flag': {'dims': ['g'], 'dtype': dtype}},
        'variables': {
            'keep': {'dims': ['g'], 'where': 'flag', 'bounds': {'lower': 0, 'upper': 1}},
            'drop': {'dims': ['g'], 'where': 'NOT flag', 'bounds': {'lower': 0, 'upper': 1}},
        },
        'objective': {'sense': 'minimize', 'expression': 'sum(keep, over=g)'},
    }


@EVERY_FORMAT
@pytest.mark.parametrize(
    ('dtype', 'defined'),
    [
        pytest.param('bool', False, id='a-boolean-is-the-condition'),
        pytest.param('float', True, id='any-other-dtype-is-definedness'),
    ],
)
def test_a_mask_reads_as_definedness_unless_its_parameter_is_boolean(
    name: FormatName, fmt: Format, dtype: str, defined: bool
):
    """`where: flag` on a bool keeps the true rows, not the present ones (#834)."""
    text = typeset(_masked(dtype), name, legend=False)
    negated = f'{fmt.operators["not"]} {fmt.subscript(fmt.upright("flag"), ["g"])}'
    assert (fmt.prose(' is defined') in text) is defined, 'a boolean mask filters on truth, any other on presence'
    assert (negated in text) is not defined, 'the negation sits on the bare condition only where that is the whole mask'
    assert f'{negated} {fmt.prose(" is defined")}' not in text, (
        'the negation must not scope over prose it cannot bracket'
    )


def _storage(shift: str) -> dict[str, object]:
    """A state-of-charge balance, `soc == shift(soc, along=snapshot, <shift>)`: one model per translation policy."""
    return {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}},
        'variables': {'soc': {'dims': ['snapshot'], 'bounds': {'lower': 0, 'upper': 100}}},
        'constraints': {'balance': {'dims': ['snapshot'], 'expression': f'soc == shift(soc, along=snapshot, {shift})'}},
    }


@pytest.mark.parametrize('name', ['latex', 'typst', 'markdown'])
def test_a_translation_by_nothing_takes_no_legend_row(name: FormatName):
    model = {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'season': {'dtype': 'str'}},
        'mappings': {'snapshot': {'season': {'dim': 'season'}}},
        'variables': {'p': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
        'constraints': {
            'held': {
                'dims': ['snapshot'],
                'expression': 'p <= shift(p, along=snapshot, offset=0, edge=0, within=snapshot[season])',
            }
        },
        'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
    }
    text = typeset(model, name)
    assert 'inside the group of' not in text, 'no group row for a translation that moves nothing'
    assert 'past the edge' not in text, 'no fill row for a translation that vacates nothing'


def _selected(mask: str) -> dict[str, Any]:
    """One constraint carrying *mask*, over a dimension a mapping groups."""
    return {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'season': {'dtype': 'str'}},
        'mappings': {'snapshot': {'season': {'dim': 'season'}}},
        'variables': {'soc': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
        'constraints': {'seed': {'dims': ['snapshot'], 'where': mask, 'expression': 'soc == 0'}},
    }


@EVERY_FORMAT
@pytest.mark.parametrize(
    ('row', 'printing', 'silent'),
    [
        pytest.param('cyclic', _storage("offset=1, edge='wrap'"), DISPATCH_MODEL, id='wraparound'),
        pytest.param('counted from', _selected('position(snapshot) == 0'), DISPATCH_MODEL, id='a-position'),
        pytest.param(
            'inside its group',
            _selected('position(snapshot, within=snapshot[season]) == 0'),
            _selected('position(snapshot) == 0'),
            id='a-grouped-position',
        ),
        pytest.param(
            'is the last position',
            _selected('position(snapshot) == -1'),
            _selected('position(snapshot) == 0'),
            id='a-position-from-the-end',
        ),
        pytest.param(
            'coordinates)', _selected('snapshot >= 3'), _selected('position(snapshot) == 0'), id='numeric-coordinates'
        ),
    ],
)
def test_a_legend_row_prints_only_where_its_symbol_does(
    name: FormatName, fmt: Format, row: str, printing: dict, silent: dict
):
    assert row in typeset(printing, name), 'the symbol prints, so the legend explains it'
    assert row not in typeset(silent, name), 'a row explaining a contrast the page does not draw is a dead end'


@EVERY_FORMAT
def test_a_description_is_joined_to_its_name_by_a_dash_the_format_renders(name: FormatName, fmt: Format):
    described = varied(DISPATCH_MODEL, **{'parameters.cost.description': 'marginal cost'})
    text = typeset(described, name)
    assert f'{fmt.dash} marginal cost' in text
    if fmt is FORMATS['markdown']:
        assert '---' not in text.replace('|---|---|', ''), 'markdown renders the ligature literally'


@EVERY_FORMAT
def test_a_model_that_does_not_load_is_refused_before_anything_renders(name: FormatName, fmt: Format):
    broken = varied(DISPATCH_MODEL, **{'objective.expression': 'p * nonexistent'})
    with pytest.raises(LanguageError):
        typeset(broken, name)


@EVERY_FORMAT
def test_a_dual_prints_the_constraint_symbol_not_a_same_named_variable(name: FormatName, fmt: Format):
    """`dual(c)` subscripts λ from a map of its own, so a variable sharing the constraint's name — a legal collision, constraints sit outside the flat namespace (#74) — cannot lend the dual its italic letter."""
    model = varied(
        DISPATCH_MODEL,
        **{'variables.balance': {'dims': ['snapshot'], 'bounds': {'lower': 0}}, 'expressions.mp': 'dual(balance)'},
    )
    text = typeset(model, name, legend=False)
    assert fmt.subscript(fmt.operators['dual'], [fmt.upright('balance'), 't']) in text, (
        'the dual takes the constraint symbol, upright'
    )
    assert fmt.subscript(fmt.operators['dual'], [fmt.italic('balance'), 't']) not in text, (
        'the dual must not borrow the same-named variable italic symbol'
    )


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        pytest.param('p_max', r'p^{\mathrm{max}}', id='single-letter-head-so-the-tail-is-a-qualifier'),
        pytest.param('soc_max', r'\mathit{soc}^{\mathrm{max}}', id='declared-head-so-the-tail-is-a-qualifier'),
        pytest.param('marginal_cost', r'\mathit{marginal\_cost}', id='neither-so-it-stays-one-word'),
        pytest.param('shut_down', r'\mathit{shut\_down}', id='neither-even-when-the-tail-reads-like-a-qualifier'),
        pytest.param('theta', r'\theta', id='a-name-that-is-a-greek-letter-is-the-letter'),
        pytest.param('theta_max', r'\theta^{\mathrm{max}}', id='and-is-a-head-a-qualifier-may-hang-off'),
        pytest.param('thetas', r'\mathit{thetas}', id='but-only-when-the-whole-name-is-the-letter'),
    ],
)
def test_an_underscore_is_only_a_qualifier_when_its_head_is_a_symbol(name: str, expected: str):
    assert _derive_name_symbol(name, frozenset({'p', 'soc'}), LATEX) == expected


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        pytest.param('cost', r'\mathrm{cost}', id='a-word'),
        pytest.param('p', r'\mathrm{p}', id='and-a-single-letter-too'),
        pytest.param('p_max', r'\mathrm{p}^{\mathrm{max}}', id='the-head-of-a-qualifier-with-it'),
        pytest.param('eta', r'\mathrm{eta}', id='and-a-greek-name-the-rule-beating-the-letter'),
    ],
)
def test_a_given_quantity_is_upright(name: str, expected: str):
    assert _derive_name_symbol(name, frozenset({'p', 'soc'}), LATEX, upright=True) == expected


def summations(text: str, fmt: Format) -> int:
    """How many summations *text* opens, derived from the format's own spelling."""
    return text.count(fmt.summation('DOMAIN', 'BODY').split('DOMAIN')[0])


@pytest.mark.parametrize('path', OPERATOR_PROBES, ids=lambda p: p.stem)
@EVERY_FORMAT
def test_every_operator_probe_renders(path, name: FormatName, fmt: Format):
    assert typeset(path, name).strip(), f'{path.name} rendered empty as {name}'


UNREAD = raw_of("""
dimensions:
  snapshot: { dtype: int, ordered: true }
  generator: { dtype: str, ordered: true }
  zone: { dtype: str }
  bus: { dtype: str }
  technology: { dtype: str }
  zoning: { over: [generator, snapshot], missing: refused }
mappings: { zoning: { zone: { dim: zone } }, generator: { bus: { dim: bus }, technology: { dim: technology } } }
parameters: { cap: { dims: [] } }
variables: { p: { dims: [snapshot, generator] }, f: { dims: [generator, bus] }, u: { dims: [generator] } }
""")
"""Two dimension tables a call can leave a column unread. A sum between the two
members of `zoning` reads no mapping at all, and a sum that consumes one
of the two mappings of `generator` leaves the other one."""


def _grouped(dims: list[str], expression: str) -> str:
    """The constraint `c` over *dims*, as the one line of LaTeX it prints."""
    model = varied(UNREAD, **{'constraints.c': {'dims': dims, 'expression': expression}})
    return next(line for line in to_latex(model, legend=False).splitlines() if line.startswith(r'\text{c}'))


def test_a_value_column_the_call_consumes_is_a_condition_like_a_produced_one():
    row = _grouped(['technology'], 'sum(f, over=[generator, bus], by=generator[technology]) <= cap')
    assert (
        r'\sum_{g \in \mathcal{G},\ b \in \mathcal{B} \,:\, '
        r'\mathrm{bus}(g) = b \wedge \mathrm{technology}(g) = e}'
    ) in row, 'both columns the call touches are read, the key column first'


BUSES = raw_of("""
dimensions:
  snapshot: { dtype: int, ordered: true }
  generator: { dtype: str, ordered: true }
  bus: { dtype: str }
mappings: { generator: { bus_of: { dim: bus } } }
parameters: { load: { dims: [snapshot] }, k: { dims: [] }, flag: { dims: [snapshot], dtype: bool } }
variables: { p: { dims: [snapshot, generator] }, q: { dims: [snapshot, generator] } }
""")
"""Two frames over generators, a mapping onto buses and a boolean mask — what the
scope and bracketing cases are written against."""


def _row(expression: str, where: str | None = None, **patch: object) -> str:
    model = varied(
        BUSES,
        **{'constraints.k': {'dims': ['snapshot', 'generator'], 'expression': expression, 'where': where}},
        **patch,
    )
    return next(line for line in to_latex(model, legend=False).splitlines() if line.startswith(r'\text{k}'))


@pytest.mark.parametrize(
    ('expression', 'expected'),
    [
        pytest.param(
            'p == at(sum(q, over=generator, by=generator[bus_of]), by=generator[bus_of])',
            r"\sum_{g' \in \mathcal{G} \,:\, \mathrm{bus\_of}(g') = \mathrm{bus\_of}(g)} q_{g',t}",
            id='grouped-by-a-mapping',
        ),
        pytest.param('p == q - sum(q, over=generator)', r"\sum_{g' \in \mathcal{G}} q_{g',t}", id='over-the-whole-dim'),
    ],
)
def test_a_reduction_under_its_own_dimension_takes_a_new_dummy(expression: str, expected: str):
    assert expected in _row(expression), "the reduction's dummy is primed, so it is not the row's own g"


@pytest.mark.parametrize(
    ('where', 'expected', 'unsaid'),
    [
        pytest.param(
            'not (load >= 3)',
            r'\neg \left( \mathrm{load}_{t} \ge 3 \right)',
            r'\neg \mathrm{load}',
            id='a-negated-comparison-is-bracketed',
        ),
        pytest.param(
            'flag or flag or flag',
            r'\mathrm{flag}_{t} \vee \mathrm{flag}_{t} \vee \mathrm{flag}_{t}',
            r'\left(',
            id='a-chain-of-ors-is-flat',
        ),
        pytest.param(
            'flag and (flag or load > 0)',
            r'\mathrm{flag}_{t} \wedge \left( \mathrm{flag}_{t} \vee \mathrm{load}_{t} > 0 \right)',
            r'\wedge \mathrm{flag}',
            id='an-or-under-an-and-keeps-its-brackets',
        ),
    ],
)
def test_a_condition_is_bracketed_exactly_where_it_could_read_otherwise(where: str, expected: str, unsaid: str):
    tex = _row('p <= q', where=where)
    assert expected in tex, 'the condition is bracketed where its scope could read otherwise'
    assert unsaid not in tex, 'a bracket a reader needs is missing, or one is there for nothing'


@pytest.mark.parametrize(
    ('expression', 'expected', 'unsaid'),
    [
        pytest.param('p == q - -(q + k)', r'q_{g,t} + q_{g,t} + \mathrm{k}', '- -', id='minus-minus-folds-to-plus'),
        pytest.param(
            'p == q - -2 * k', r'q_{g,t} + 2 \cdot \mathrm{k}', '- -', id='a-sign-on-the-first-factor-folds-too'
        ),
        pytest.param('p == q + -k / 2', r'q_{g,t} - \frac{\mathrm{k}}{2}', '+ -', id='a-sign-on-a-dividend-folds-too'),
        pytest.param(
            'p == q * -(q + k)',
            r'q_{g,t} \cdot \left( -\left( q_{g,t} + \mathrm{k} \right) \right)',
            r'\cdot -',
            id='a-negation-as-a-factor',
        ),
        pytest.param(
            'p == 2 * +(q + k)',
            r'2 \cdot \left( q_{g,t} + \mathrm{k} \right)',
            r'\left( \left(',
            id='a-unary-plus-says-nothing',
        ),
        pytest.param('p == -q * 2', r'-q_{g,t} \cdot 2', r'\left(', id='a-negated-first-factor'),
    ],
)
def test_a_sign_beside_an_operator_is_bracketed_or_folded(expression, expected, unsaid):
    tex = _row(expression)
    assert expected in tex, 'the sign folds into the operator or is bracketed beside it'
    assert unsaid not in tex, 'a sign beside an operator is what a reader misparses'


@pytest.mark.parametrize(
    ('literal', 'expected'),
    [
        pytest.param('1e-5', r'10^{-5} \cdot q_{g,t}', id='a-power-of-ten'),
        pytest.param('2.5e-7', r'2.5 \times 10^{-7} \cdot q_{g,t}', id='a-mantissa'),
        pytest.param('1e6', r'1000000 \cdot q_{g,t}', id='a-whole-number-prints-whole'),
        pytest.param('0.5', r'0.5 \cdot q_{g,t}', id='a-plain-decimal'),
    ],
)
def test_a_float_prints_as_a_number_not_as_python(literal, expected):
    assert expected in _row(f'p == {literal} * q')


def test_a_count_along_a_dim_the_frame_carries_takes_a_primed_dummy():
    model = varied(
        DISPATCH_MODEL,
        **{
            'constraints.balance': {
                'dims': ['snapshot', 'generator'],
                'where': 'count(p_max > 0, over=generator) >= 2',
                'expression': 'p <= p_max',
            }
        },
    )
    line = typeset_line(model, 'balance', 'latex')
    assert r"g' \in \mathcal{G}" in line, 'the counted dimension is quantified already, so the set takes a fresh index'


def test_an_assumption_is_an_entry_a_line_may_be_asked_for():
    model = varied(DISPATCH_MODEL, assumptions={'costs_are_positive': 'cost > 0'})
    assert typeset_line(model, 'costs_are_positive', 'latex') == (
        r'\mathrm{cost}_{g} > 0 \qquad \forall\, g \in \mathcal{G}'
    )


_CURVE = raw_of("""
dimensions: { snapshot: { dtype: int, ordered: true }, bp: { dtype: int, ordered: true } }
parameters:
  bp_x: { dims: [bp] }
  bp_y: { dims: [bp] }
  reaches: { dims: [bp], dtype: bool }
  committable: { dims: [snapshot], dtype: bool }
variables:
  p: { dims: [snapshot], bounds: { lower: 0, upper: 100 } }
  op_cost: { dims: [snapshot], bounds: { lower: 0 } }
  on: { dims: [snapshot], domain: binary }
  warm: { dims: [snapshot], domain: binary, where: committable }
piecewise: { curve: { along: bp, dims: [snapshot], links: { p: [p, bp_x], op_cost: [op_cost, bp_y] } } }
objective: { sense: minimize, expression: "sum(op_cost, over=snapshot)" }
""")
"""One curve, varied per case: two links pinned to it, over one breakpoint dim."""


def test_a_gate_that_does_not_exist_everywhere_prints_the_two_arms_the_expansion_writes_two_rows_for():
    spec = to_spec(varied(_CURVE, **{'piecewise.curve.activity': 'warm'}))

    rows = [name for name in spec.expand('piecewise').constraints if name.startswith('curve_convexity')]
    assert rows == ['curve_convexity', 'curve_convexity_ungated'], (
        'one row where the gate exists and one where it does not, because a row with an absent variable is no row'
    )
    assert (
        r'\begin{cases} \mathit{warm}_{t} & \text{if } \mathrm{committable}_{t} \\ 1 '
        r'& \text{otherwise} \end{cases} \cdot \mathrm{pwl}'
    ) in typeset_line(spec, 'curve', 'latex'), 'and the factor on the curve carries the same two arms'


def test_an_integer_gate_that_does_not_exist_everywhere_moves_the_curve_as_1_there():
    gate = {'dims': ['snapshot'], 'domain': 'integer', 'bounds': {'lower': 0}, 'where': 'committable'}
    patch = {'variables.modules': gate, 'piecewise.curve.method': 'incremental', 'piecewise.curve.activity': 'modules'}
    assert (
        r'\min(\begin{cases} \mathit{modules}_{t} & \text{if } \mathrm{committable}_{t} \\ 1 '
        r'& \text{otherwise} \end{cases},\ 1)'
    ) in typeset_line(varied(_CURVE, **patch), 'curve', 'latex')


def test_a_walked_link_prints_as_the_family_of_rows_that_read_one_curve():
    printed = typeset_line(to_spec(EXAMPLES / 'piecewise_coupling.yaml'), 'operating_point', 'latex')

    family = r'_{f \in \mathcal{F} \,:\, \mathrm{converter}(f) = o}'
    assert printed.startswith(rf'\left( \mathit{{rate}}_{{f,t}} \right){family} \in'), 'a converter ties its own flows'
    assert rf'(\left( \mathrm{{bp\_rate}}_{{b,f}} \right){family})' in printed, 'each flow reads its own breakpoints'
    assert printed.endswith(r'\forall\, o \in \mathcal{O},\ t \in \mathcal{T} \,:\, \mathrm{has\_curve}_{o}'), (
        'one curve per converter that has one, not per flow'
    )


@EVERY_FORMAT
def test_a_set_is_labelled_by_the_entry_that_declares_it(name: FormatName, fmt: Format):
    picked = varied(
        DISPATCH_MODEL,
        **{
            'variables.p.bounds': {'lower': 0, 'upper': 10},
            'sos': {'pick': {'variable': 'p', 'along': 'generator', 'type': 1}},
        },
    )
    text = typeset(picked, name)

    assert 'pick' in text, 'the set carries the key it was declared under'
    assert 'p sos' not in text


BY_REGION = {
    'dims': ['snapshot', 'generator'],
    'cases': {'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max'}},
    'otherwise': 0,
}
"""One region and the fallback. `opening` is a column and `otherwise` a scalar,
so the cases alone would not give a quantity its shape — the `dims` does."""

CASED = varied(
    DISPATCH,
    **{
        'expressions.headroom': BY_REGION,
        'constraints.spare': {'dims': ['snapshot', 'generator'], 'expression': 'p <= headroom'},
    },
)
"""The dispatch model, with a quantity defined by region and a constraint using it."""

_NESTED = varied(
    CASED,
    **{
        'expressions.headroom.cases.opening.expression': 'p',
        'expressions.opening_cost.dims': ['snapshot', 'generator'],
        'expressions.opening_cost.cases': {
            'opening': {'when': 'position(snapshot) == 0', 'expression': 'headroom * cost'}
        },
        'expressions.opening_cost.otherwise': 0,
        'constraints.spare.expression': 'p <= opening_cost',
    },
)
"""One cased expression reached only through another's case. `opening_cost` has
no variable of its own — its route to one runs through `headroom`."""


@EVERY_FORMAT
def test_a_cased_expression_is_the_exception_that_keeps_its_name(name: FormatName, fmt: Format):
    rendered = typeset(CASED, name, legend=False)
    indexed = fmt.subscript(fmt.upright('headroom'), ['g', 't'])
    assert rendered.count(indexed) == 2, (
        'one use and one definition, no more — counted indexed, because Typst spells a row label and an upright '
        'symbol the same way and only the symbol carries the dims'
    )
    headings = ('Variable domains', 'Definitions', 'Objective', 'Subject to')
    assert sorted(headings, key=rendered.find) == list(headings), (
        'the definition has a section of its own, after the domains and before the objective'
    )


def test_a_variable_reached_through_another_cased_expression_still_prints_chosen():
    assert chosen_expressions(to_spec(_NESTED).program) == {'headroom', 'opening_cost'}, (
        'the chain is followed to its end, so both are chosen'
    )


def test_the_table_may_rename_a_named_expression_cased_or_plain():
    tex = to_latex(CASED, symbols={'notation': 'latex', 'names': {'headroom': r'\bar h'}}, legend=False)
    assert r'\bar h_{g,t}' in tex

    plain = varied(DISPATCH, **{'expressions.supply': 'sum(p, over=generator)'})
    tex = to_latex(plain, symbols={'notation': 'latex', 'names': {'supply': 's'}}, legend=False)
    assert 's_{t} & =' in tex, 'the definition prints under the spelling the table gave'


PLAIN = varied(
    DISPATCH,
    **{
        'expressions.spend': 'sum(p * cost, over=generator)',
        'expressions.total': 'sum(p)',
        'expressions.priced': 'cost * 2',
        'constraints.budgeted': {'dims': ['snapshot'], 'where': 'load > 0', 'expression': 'spend <= 10'},
    },
)
"""A variable-carrying reduction, a scalar reduction, a data-only body, and a
constraint reading the first — the shapes a line has to read."""


@pytest.mark.parametrize(
    ('model', 'name', 'expected'),
    [
        pytest.param(
            PLAIN,
            'spend',
            r'\mathit{spend}_{t} = \sum_{g \in \mathcal{G}} p_{g,t} \cdot \mathrm{cost}_{g} \qquad \forall\, t \in \mathcal{T}',
            id='a-plain-expression-a-variable-reaches-so-the-symbol-is-italic',
        ),
        pytest.param(
            PLAIN,
            'total',
            r'\mathit{total} = \sum_{g \in \mathcal{G},\ t \in \mathcal{T}} p_{g,t}',
            id='a-scalar-expression-no-subscript-no-quantifier',
        ),
        pytest.param(
            PLAIN,
            'priced',
            r'\mathrm{priced}_{g} = \mathrm{cost}_{g} \cdot 2 \qquad \forall\, g \in \mathcal{G}',
            id='a-data-only-expression-so-the-symbol-is-upright',
        ),
        pytest.param(
            CASED,
            'headroom',
            r'\mathrm{headroom}_{g,t} = \begin{cases} \mathrm{p}^{\mathrm{max}}_{g} & '
            r'\text{if } \mathrm{pos}(t) = 0 \\ 0 & \text{otherwise} \end{cases} \qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}',
            id='a-cased-expression-keeps-its-cases-layout',
        ),
        pytest.param(
            PLAIN,
            'budgeted',
            r'\sum_{g \in \mathcal{G}} p_{g,t} \cdot \mathrm{cost}_{g} \le 10 \qquad '
            r'\forall\, t \in \mathcal{T} \,:\, \mathrm{load}_{t} > 0',
            id='a-constraint-with-its-mask-on-the-quantifier-and-its-expression-inlined',
        ),
        pytest.param(
            PLAIN,
            'p',
            r'0 \le p_{g,t} \le \mathrm{p}^{\mathrm{max}}_{g} \qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}',
            id='a-variable-prints-its-domain',
        ),
    ],
)
def test_an_entry_prints_the_line_the_whole_model_render_prints(model: dict, name: str, expected: str):
    assert typeset_line(model, name, 'latex') == expected


@EVERY_FORMAT
def test_the_line_is_bare_math_with_its_quantifier(name: FormatName, fmt: Format):
    line = typeset_line(PLAIN, 'budgeted', name)
    assert fmt.operators['forall'] in line and fmt.operators['such_that'] in line, 'quantifier and mask'
    assert 'budgeted' not in line, 'the label is the name the caller already holds'
    assert not line.startswith(('$', '\\begin')), 'math only, for a math context the caller controls'


def test_a_line_on_its_own_prints_the_expressions_it_uses_inline_unless_told_otherwise():
    by_symbol = typeset_line(PLAIN, 'budgeted', 'latex', inline_expressions=False)
    by_body = typeset_line(PLAIN, 'budgeted', 'latex')
    assert by_symbol.startswith(r'\mathit{spend}_{t} \le 10')
    assert by_body.startswith(r'\sum_{g \in \mathcal{G}} p_{g,t} \cdot \mathrm{cost}_{g} \le 10')
    assert typeset_line(PLAIN, 'spend', 'latex', inline_expressions=True).startswith(r'\mathit{spend}_{t} ='), (
        'asked for by name, a plain expression prints its definition whether or not its uses inline it'
    )


def test_a_symbol_table_renames_an_expression_either_way():
    table = {'notation': 'latex', 'names': {'headroom': r'\bar h'}}
    assert typeset_line(CASED, 'headroom', 'latex', symbols=table).startswith(r'\bar h_{g,t} =')
    table = {'notation': 'latex', 'names': {'spend': 'S'}}
    assert typeset_line(PLAIN, 'spend', 'latex', symbols=table).startswith('S_{t} =')


def test_a_body_naming_another_expression_prints_it_inline_on_its_own_and_names_it_in_the_document():
    model = varied(PLAIN, **{'expressions.double_spend': 'spend * 2'})
    assert typeset_line(model, 'double_spend', 'latex') == (
        r'\mathit{double\_spend}_{t} = \left( \sum_{g \in \mathcal{G}} p_{g,t} \cdot \mathrm{cost}_{g} \right) '
        r'\cdot 2 \qquad \forall\, t \in \mathcal{T}'
    )
    assert typeset_line(model, 'double_spend', 'latex', inline_expressions=False) == (
        r'\mathit{double\_spend}_{t} = \mathit{spend}_{t} \cdot 2 \qquad \forall\, t \in \mathcal{T}'
    )


NEGATED_TERM = varied(
    PLAIN,
    **{
        'expressions.drawn': '-spend + total',
        'constraints.net': {'dims': ['snapshot'], 'expression': 'spend + drawn == 0'},
    },
)
"""A row that adds a named term that opens with a minus."""


def test_a_substituted_term_that_opens_with_a_minus_prints_as_a_subtraction():
    assert typeset_line(NEGATED_TERM, 'net', 'latex') == (
        r'\sum_{g \in \mathcal{G}} p_{g,t} \cdot \mathrm{cost}_{g} '
        r'- \left( \sum_{g \in \mathcal{G}} p_{g,t} \cdot \mathrm{cost}_{g} \right) '
        r"+ \sum_{g \in \mathcal{G},\ t' \in \mathcal{T}} p_{g,t'} = 0 \qquad \forall\, t \in \mathcal{T}"
    )


def test_a_special_ordered_set_prints_the_line_the_document_prints_for_it():
    """The document printed a set as its own row under Subject to, and asking for it by name was refused (#848)."""
    spec = to_spec(EXAMPLES / 'sos.yaml').expand('piecewise')
    line = typeset_line(spec, 'cost_curve', 'latex')
    assert line == (
        r'\left( \mathit{cost\_curve\_lam}_{b,g,t} \right)_{b \in \mathcal{B}} \in \mathrm{SOS}2 '
        r'\qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}'
    )


GIVEN = varied(
    PLAIN,
    **{
        'given.variables.flow': {'dims': ['snapshot']},
        'given.constraints.clearing': {'dims': ['snapshot']},
        'expressions.price': 'dual(clearing)',
        'expressions.drawn': 'flow * 2',
    },
)
"""A column and a row family this file reads, each named by something that prints."""


@pytest.mark.parametrize(
    ('model', 'name', 'match'),
    [
        pytest.param(
            PLAIN,
            'spent',
            r"'spent' is not a named expression, condition, constraint, special ordered set, curve, assumption or variable.*spend",
            id='a-near-miss',
        ),
        pytest.param(PLAIN, 'objective', r"'objective' is not a named expression", id='the-objective-has-no-name'),
        pytest.param(GIVEN, 'flow', r"'flow' is a given variable.*no line of its own.*legend", id='a-given-variable'),
        pytest.param(
            GIVEN, 'clearing', r"'clearing' is a given constraint.*no line of its own.*legend", id='a-given-constraint'
        ),
    ],
)
def test_a_name_that_prints_no_line_of_its_own_is_refused(model: dict[str, Any], name: str, match: str):
    with pytest.raises(SchemaError, match=match):
        typeset_line(model, name, 'latex')


def test_a_name_shared_by_a_constraint_and_a_variable_is_refused_rather_than_guessed():
    model = varied(PLAIN, **{'constraints.p': {'dims': ['snapshot', 'generator'], 'expression': 'p <= 1'}})
    with pytest.raises(SchemaError, match="'p' is declared twice, as constraint and as variable"):
        typeset_line(model, 'p', 'latex')


def test_an_invalid_model_is_refused_before_anything_renders():
    broken = varied(PLAIN, **{'expressions.spend': 'p * nonexistent'})
    with pytest.raises(LanguageError):
        typeset_line(broken, 'spend', 'latex')


def test_a_format_nobody_spells_is_refused():
    with pytest.raises(ValueError, match="'docx' is not a format this package prints"):
        typeset_line(PLAIN, 'spend', 'docx')  # pyrefly: ignore[bad-argument-type]  # the refusal under test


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


MASKED = varied(
    DISPATCH_MODEL,
    **{
        'parameters.on': {'dims': ['generator'], 'dtype': 'bool', 'missing': False},
        'variables.spill': {'dims': ['snapshot', 'generator'], 'where': 'on', 'missing': 0},
        'variables.store': {'dims': ['snapshot', 'generator'], 'where': 'on'},
    },
)
"""The dispatch model with a masked variable of each reading."""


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
"""The dispatch model with a curve on it, so one model has two readings and one
table has to spell both."""


def test_one_table_spells_the_entries_a_file_states_and_the_rows_they_state():
    spec = to_spec(CURVED)
    table = {'notation': 'latex', 'names': {'curve_lam': r'\lambda'}}

    assert r'\lambda' not in to_latex(spec, symbols=table, legend=False), 'no weight stands where the curve prints'
    assert r'\lambda_{b,g,t}' in to_latex(spec.expand(), symbols=table, legend=False)


def test_a_misspelled_name_is_still_a_typo_where_a_formulation_could_have_emitted_it():
    with pytest.raises(SchemaError, match="Did you mean 'curve_lam'"):
        to_latex(CURVED, symbols={'notation': 'latex', 'names': {'curve_laam': 'x'}})


def _names(spec: Spec) -> set[str]:
    return {*spec.parameters, *spec.variables, *spec.expressions, *spec.constraints}


@pytest.mark.parametrize(
    'patch',
    [
        pytest.param({}, id='adjacency'),
        pytest.param({'piecewise.curve.method': 'sos2'}, id='sos2'),
        pytest.param({'piecewise.curve.method': 'convex'}, id='convex'),
        pytest.param(
            {
                'piecewise.curve.method': 'lp',
                'piecewise.curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=']},
            },
            id='lp',
        ),
        pytest.param(
            {
                'variables.u': {'dims': ['generator'], 'domain': 'binary', 'where': 'p_max'},
                'piecewise.curve.activity': 'u',
            },
            id='a-gate-that-leaves-coordinates-ungated',
        ),
    ],
)
def test_a_table_spells_the_names_the_expansion_declares_and_no_other(patch):
    spec = to_spec(varied(CURVED, **patch))
    written = _names(spec.expand()) - _names(spec)
    reserved = {
        'curve',
        *(f'curve_{s}' for s in ('lam', 'convexity', 'convexity_ungated', 'chord', 'domain_lo', 'domain_hi')),
        *(f'curve_{s}' for s in ('seg', 'pick', 'adjacency', 'adjacency_below', 'p', 'op_cost')),
        *(f'curve_{s}' for s in ('complete', 'increasing')),
    }
    assert written <= reserved, 'the reserved names cover every name the expansion writes'

    def accepted(name: str) -> bool:
        try:
            to_latex(spec, symbols={'notation': 'latex', 'names': {name: 'x'}}, legend=False)
        except SchemaError:
            return False
        return True

    assert {n for n in reserved if accepted(n)} == written


@pytest.mark.parametrize(
    ('symbols', 'match'),
    [
        pytest.param({'names': {'p_maxx': 'x'}}, "Did you mean 'p_max'", id='a-misspelled-name'),
        pytest.param(
            {'dimensions': {'generatr': {'index': 'g'}}}, "Did you mean 'generator'", id='a-misspelled-dimension'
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


def test_an_empty_override_is_used_instead_of_the_default():
    tex = to_latex(DISPATCH_MODEL, symbols={'notation': 'latex', 'names': {'p_max': ''}})
    assert r'p^{\mathrm{max}}' not in tex, 'an entry in the table is used verbatim, even empty — never re-derived'


@EVERY_FORMAT
def test_typeset_symbols_returns_the_symbols_the_document_prints(name: FormatName, fmt: Format):
    symbols = typeset_symbols(golden.MODEL, name)
    printed = typeset(golden.MODEL, name)
    names = [*symbols.name.values(), *symbols.index.values(), *symbols.set.values()]
    assert [s for s in names if s not in printed] == [], 'every returned symbol appears in the typeset document'


@EVERY_FORMAT
def test_the_last_arm_prints_as_the_fallback_rather_than_a_condition(name: FormatName, fmt: Format):
    """It has no `when` to print, and `otherwise` is how a paper writes that."""
    rendered = typeset(CASED, name, legend=False)
    assert fmt.prose('otherwise') in rendered
    assert rendered.count(fmt.prose('if ')) == 1, 'one arm carries a condition, and the fallback carries none'


@EVERY_FORMAT
def test_a_declared_definition_prints_whether_or_not_a_row_names_it(name: FormatName, fmt: Format):
    """The rule a variable's domain follows: the file declared it, so it prints."""
    unused = varied(CASED, **{'constraints.spare.expression': 'p <= p_max'})
    rendered = typeset(unused, name, legend=False)
    assert rendered.count(fmt.subscript(fmt.upright('headroom'), ['g', 't'])) == 1, 'the definition, and no use'
    assert 'Definitions' in rendered


@EVERY_FORMAT
@pytest.mark.parametrize(
    ('patch', 'chosen'),
    [
        pytest.param(
            {'expressions.headroom.cases': {'running': {'when': 'p', 'expression': 'p_max'}}},
            False,
            id='a-when-naming-a-variable-leaves-it-given',
        ),
        pytest.param({'expressions.headroom.cases.opening.expression': 'p'}, True, id='a-case-reaching-a-variable'),
        pytest.param({'expressions.headroom.otherwise': 'p'}, True, id='the-fallback-reaching-a-variable'),
    ],
)
def test_a_cased_expression_is_chosen_when_a_value_reaching_it_is(
    name: FormatName, fmt: Format, patch: dict, chosen: bool
):
    """A `when` mentioning a variable does not make the quantity one: the mask asks whether the variable *exists* at a coordinate, which the model settles when it is built."""
    rendered = typeset(varied(CASED, **patch), name, legend=False)
    italic, upright = (fmt.subscript(face('headroom'), ['g', 't']) for face in (fmt.italic, fmt.upright))
    assert (italic in rendered) is chosen, 'the quantity is chosen exactly when a value reaching it holds a variable'
    assert (upright in rendered) is not chosen, 'and given otherwise, however its regions are chosen'


@EVERY_FORMAT
def test_a_definition_naming_another_one_prints_both(name: FormatName, fmt: Format):
    """The cases are walked too, so the collection runs to a fixpoint."""
    rendered = typeset(_NESTED, name, legend=False)
    assert fmt.italic('headroom') in rendered, 'the inner definition was reached through a case'
    assert rendered.count(fmt.subscript(fmt.italic('opening_cost'), ['g', 't'])) == 2, (
        'the outer definition and its one use'
    )


def test_the_definitions_print_sorted_by_name():
    """Name order, not a set's — six of them, written in reverse, so a shuffle cannot pass by luck."""
    declared = ['foxtrot', 'echo', 'delta', 'charlie', 'bravo', 'alpha']
    tex = to_latex(varied(CASED, **{f'expressions.{n}': BY_REGION for n in declared}), legend=False)
    section = tex[tex.index('Definitions') : tex.index('Objective')]
    labels = re.findall(r'^\\text\{(\w+)\} &&', section, flags=re.MULTILINE)
    assert labels == sorted(['headroom', *declared]), 'sorted by name, not in the order the file writes them'


@pytest.mark.parametrize(
    ('render', 'symbols', 'fragments'),
    [
        pytest.param(
            to_latex,
            {
                'notation': 'latex',
                'dimensions': {'generator': {'index': 'u', 'set': r'\mathcal{U}'}},
                'names': {'p': r'\pi', 'marginal_cost': r'c^{\mathrm{marg}}'},
            },
            (r'\pi_{u,t}', r'c^{\mathrm{marg}}_{u}', r'u \in \mathcal{U}', r'\mathrm{load}_{t}'),
            id='latex',
        ),
        pytest.param(
            to_typst,
            TYPST_SYMBOLS,
            ('pi_(u,t)', 'bar(p)_(u)', 'u in cal(U)', 'upright("load")_(t)'),
            id='typst',
        ),
    ],
)
def test_the_table_prints_verbatim_and_the_rest_is_still_derived(render, symbols, fragments):
    """A symbol the table supplies, with its subscripts, is printed as written; `load` is in no table, so it is still derived."""
    out = render(WITH_MARGINAL_COST, symbols=symbols, legend=False)
    for fragment in fragments:
        assert fragment in out


@EVERY_FORMAT
def test_a_description_reaches_the_legend_without_hiding_the_name(name: FormatName, fmt: Format):
    """The entry's own `description:` is what the legend reads — no sidecar involved, so a model carries its prose wherever it goes."""
    out = typeset(DESCRIBED, name)
    for text in (
        'dispatchable units',
        'installed capacity',
        'output of a generator in a snapshot',
        'what a snapshot costs',
    ):
        assert text in out
    assert 'generator' in out, 'the description sits beside the name, it does not replace it'


@EVERY_FORMAT
def test_a_named_expression_has_a_legend_row_exactly_while_its_symbol_prints(name: FormatName, fmt: Format):
    """The legend explains the symbols the equations print."""
    assert 'what a snapshot costs' in typeset(DESCRIBED, name)
    assert 'what a snapshot costs' not in typeset(DESCRIBED, name, inline_expressions=True)


@EVERY_FORMAT
def test_the_legend_prints_what_a_masked_out_variable_means(name: FormatName, fmt: Format):
    """The legend printed a parameter's reading and not a variable's, so `missing: 0` on a variable was unseen."""
    out = typeset(MASKED, name)
    [row] = [line for line in out.splitlines() if fmt.mono('spill') in line and ' over ' in line]
    assert (
        f'{fmt.mono("spill")} over ' in row and f', {fmt.math(number(0, fmt))} where the mask leaves it out' in row
    ), row
    assert out.count('where the mask leaves it out') == 1, '`store` keeps the default, absent, and says nothing'


def test_notation_is_case_insensitive():
    assert to_latex(DISPATCH_MODEL, symbols={'notation': 'LaTeX', 'names': {'p': r'\pi'}}) == to_latex(
        DISPATCH_MODEL, symbols={'notation': 'latex', 'names': {'p': r'\pi'}}
    ), 'load lower-cases the notation, so casing never changes the render'


def test_a_model_renders_identically_with_an_empty_table():
    assert to_latex(DISPATCH_MODEL) == to_latex(DISPATCH_MODEL, symbols=SymbolTable('latex'))


def test_a_derived_index_letter_leaves_the_letters_the_table_chose():
    """`generation` took `g` before `generator` was read, and the table then gave `generator` the same `g`."""
    spec = to_spec(varied(DISPATCH_MODEL, **{'dimensions.generation': {'over': ['generator', 'snapshot']}}))
    table = {'notation': 'latex', 'dimensions': {'generator': {'index': 'g'}}}
    symbols = typeset_symbols(spec, 'latex', symbols=table)
    assert symbols.index['generator'] == 'g'
    assert symbols.index['generation'] != 'g', 'the derived letter is one the table left free'
    assert symbols.set['generation'] != symbols.set['generator'], 'and so is the derived set'


@EVERY_FORMAT
def test_a_dimension_index_never_steals_a_letter_a_variable_owns(name: FormatName, fmt: Format):
    """With `plant` -> `p` and a variable `p`, the output was `p_{t,p}` and no reader could tell which `p` was which."""
    model = {
        'dimensions': {'plant': {'dtype': 'str'}, 'snapshot': {'dtype': 'int', 'ordered': True}},
        'parameters': {'cost': {'dims': ['plant']}},
        'variables': {'p': {'dims': ['snapshot', 'plant'], 'bounds': {'lower': 0}}},
        'objective': {'expression': 'sum(p * cost)'},
    }
    text = typeset(model, name)
    assert fmt.subscript('p', ['t', 'p']) not in text, 'the dimension index took the letter the variable owns'
    assert fmt.subscript('p', ['l', 't']) in text


@EVERY_FORMAT
def test_a_where_lands_on_the_quantifier_not_in_the_equation(name: FormatName, fmt: Format):
    """A mask is row absence, so it belongs to the ∀ that names the rows."""
    model = varied(DISPATCH_MODEL, **{'variables.p.where': 'p_max > 0'})
    text = typeset(model, name, legend=False)
    forall, such_that = fmt.operators['forall'], fmt.operators['such_that']
    masked = [line for line in text.splitlines() if such_that in line]
    assert len(masked) == 1, 'one entry carries a mask, so exactly one line says so'
    assert masked[0].index(forall) < masked[0].index(such_that), 'the mask follows the quantifier, not the equation'


@EVERY_FORMAT
@pytest.mark.parametrize(
    ('shift', 'present', 'fill', 'absent'),
    [
        pytest.param('offset=1', 'minus', None, ['cyclic_minus', 'edge_minus'], id='bare'),
        pytest.param("offset=1, edge='wrap'", 'cyclic_minus', None, ['edge_minus'], id='wrap'),
        pytest.param('offset=1, edge=0', 'edge_minus', '0', ['cyclic_minus'], id='fill'),
        pytest.param('offset=-1, edge=0', 'edge_plus', '0', ['edge_minus'], id='forwards'),
    ],
)
def test_each_edge_policy_is_its_own_translation_symbol(
    name: FormatName, fmt: Format, shift: str, present: str, fill, absent
):
    """The edge policies are different models, so they are different renderings."""
    text = typeset(_storage(shift), name, legend=False)
    symbol = fmt.operators[present]
    assert (fmt.subscript(symbol, [fill]) if fill else symbol) in text, 'the policy prints as its own symbol'
    for name in absent:
        assert fmt.operators[name] not in text, 'a shift under one edge policy borrowed the spelling of another'


@EVERY_FORMAT
def test_a_fill_and_a_group_take_the_operators_two_slots(name: FormatName, fmt: Format):
    """The fill subscripts the operator; the group superscripts it."""
    model = {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'season': {'dtype': 'str'}},
        'mappings': {'snapshot': {'season': {'dim': 'season'}}},
        'variables': {'p': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
        'constraints': {
            'held': {
                'dims': ['snapshot'],
                'expression': 'p <= shift(p, along=snapshot, offset=1, edge=0, within=snapshot[season])',
            }
        },
        'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
    }
    text = typeset(model, name, legend=False)
    group = fmt.apply(fmt.upright('season'), 't')
    filled = fmt.subscript(fmt.operators['edge_minus'], ['0'])
    assert fmt.superscript(filled, group) in text, 'the fill and the group are not in their own slots'
    assert fmt.subscript(fmt.operators['edge_minus'], ['0', group]) not in text, (
        'the fill and the group are sharing one subscript again'
    )


@EVERY_FORMAT
def test_a_translation_under_a_lookup_survives_it(name: FormatName, fmt: Format):
    """``at`` and ``shift`` both re-index at the leaf, and the leaf has one subscript."""
    model = {
        'dimensions': {
            'snapshot': {'dtype': 'int', 'ordered': True},
            'period': {'dtype': 'int', 'ordered': True},
        },
        'mappings': {'snapshot': {'period': {'dim': 'period'}}},
        'parameters': {'cap': {'dims': ['period']}},
        'variables': {'p': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
        'constraints': {
            'within': {
                'dims': ['snapshot'],
                'expression': 'p <= at(shift(cap, along=period, offset=1, edge=0), by=snapshot[period])',
            }
        },
    }
    text = typeset(model, name, legend=False)
    assert fmt.operators['edge_minus'] in text, 'the shift under the at was dropped from the subscript'
    assert fmt.apply(fmt.upright('period'), 't') in text, 'the lookup itself was dropped'


@EVERY_FORMAT
def test_translations_that_disagree_at_the_edge_do_not_merge(name: FormatName, fmt: Format):
    """Two shifts on one dim collapse to one offset only when they are the same shift."""
    model = {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}},
        'variables': {'soc': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
        'constraints': {
            'b': {
                'dims': ['snapshot'],
                'expression': "soc <= shift(shift(soc, along=snapshot, offset=1, edge='wrap'), along=snapshot, offset=1)",
            }
        },
    }
    text = typeset(model, name, legend=False)
    assert f'{fmt.operators["cyclic_minus"]} 2' not in text, 'an acyclic step was absorbed into a cyclic offset'
    assert fmt.operators['cyclic_minus'] in text, 'the inner wrap keeps its own symbol'
    assert fmt.operators['minus'] in text, 'the outer acyclic step keeps its own symbol'


@EVERY_FORMAT
def test_a_negation_under_a_plus_is_the_subtraction_it_means(name: FormatName, fmt: Format):
    """`a + -b` is a spelling nobody uses, and the walk was printing it."""
    model = varied(DISPATCH_MODEL, **{'objective.expression': 'sum(p) + -sum(p)'})
    text = typeset(model, name)
    assert f'{fmt.operators["plus"]} {fmt.operators["minus"]}' not in text, 'a plus over a negation is a subtraction'
    assert fmt.operators['minus'] in text, 'the subtraction it folded into should still print'


@EVERY_FORMAT
def test_a_sum_over_a_list_prints_as_the_bare_sum_over_the_same_dims(name: FormatName, fmt: Format):
    """One sum over both sets, in the operand's index order, whatever order the list names them in."""

    def printed(expression: str) -> str:
        return typeset(varied(DISPATCH_MODEL, **{'objective.expression': expression}), name, legend=False)

    assert printed('sum(p, over=[generator, snapshot])') == printed('sum(p)'), 'the list reorders or splits the sum'


@EVERY_FORMAT
def test_a_base_that_adds_is_bracketed_and_a_divisor_that_adds_is_not(name: FormatName, fmt: Format):
    """A superscript binds tighter than a plus, and a fraction's bar already groups its denominator."""
    model = varied(DISPATCH_MODEL, **{'objective.expression': 'sum(p * (1 + cost) ** 2 + p / (cost + p_max))'})
    text = typeset(model, name, legend=False)
    opener = fmt.parenthesise(f'1 {fmt.operators["plus"]} BASE').split('BASE')[0]
    closer = fmt.superscript(fmt.parenthesise('BASE'), '2').split('BASE')[1]
    assert opener in text, 'the base opens its bracket before the sum'
    assert closer in text, 'the bracket closes before the exponent'
    bar = fmt.fraction('TOP', 'BOTTOM').split('TOP')[1].split('BOTTOM')[0]
    assert bar in text, 'the quotient prints as a fraction'
    assert bar + fmt.parenthesise('BOTTOM').split('BOTTOM')[0] not in text, 'the denominator needs no bracket'


@EVERY_FORMAT
def test_a_mask_that_is_only_true_prints_no_condition(name: FormatName, fmt: Format):
    """The language says `True` is the same as no `where`, so a `\\top` on the quantifier would put a condition on the page that reads as one and is not."""
    always = varied(DISPATCH_MODEL, **{'constraints.balance.where': 'True'})
    assert typeset(always, name) == typeset(DISPATCH_MODEL, name), 'a mask every row passes is no mask at all'
    nested = varied(DISPATCH_MODEL, **{'constraints.balance.where': 'True AND load > 0'})
    plain = varied(DISPATCH_MODEL, **{'constraints.balance.where': 'load > 0'})
    assert typeset(nested, name) == typeset(plain, name), 'a literal under a connective is folded before it prints'


@EVERY_FORMAT
def test_a_negative_fill_prints(name: FormatName, fmt: Format):
    """`edge=-1` lowered to `fill=-1.0` and typeset as an AssertionError."""
    model = {
        'dimensions': {'g': {'ordered': True}},
        'parameters': {'cap': {'dims': ['g']}},
        'variables': {'p': {'dims': ['g']}},
        'constraints': {'k': {'dims': ['g'], 'expression': 'p <= shift(cap, along=g, offset=1, edge=-1)'}},
    }
    assert fmt.operators['edge_minus'] in typeset(model, name, legend=False)


@EVERY_FORMAT
def test_a_position_from_the_end_prints_against_the_size(name: FormatName, fmt: Format):
    """``-1`` is not a position, and the page has already said so."""
    text = typeset(_selected('position(snapshot) == -1'), name)
    assert f'{fmt.cardinality(fmt.script("T"))} {fmt.operators["minus"]} 1' in text
    assert f'{fmt.operators["equal"]} -1' not in text, 'a position from the end is not printed as index sugar'


@EVERY_FORMAT
def test_a_grouped_position_rides_a_subscript_rather_than_a_second_argument(name: FormatName, fmt: Format):
    """The group is a modifier — which order is counted — not another position."""
    text = typeset(_selected('position(snapshot, within=snapshot[season]) == 0'), name)
    applied = fmt.apply(fmt.upright('season'), 't')
    assert fmt.apply(fmt.subscript(fmt.operators['position'], [applied]), 't') in text


@EVERY_FORMAT
def test_a_dimension_compared_against_a_number_says_what_its_coordinates_are(name: FormatName, fmt: Format):
    """``t >= 3`` is the line the convention this notation inverts reads wrong."""
    text = typeset(_selected('snapshot >= 3'), name)
    assert f'({fmt.mono("int")} coordinates)' in text
    assert f'({fmt.mono("str")} coordinates)' not in text, 'season is compared against nothing'


@EVERY_FORMAT
def test_a_named_expression_prints_once_as_a_definition_and_by_symbol_where_used(name: FormatName, fmt: Format):
    """The file names the quantity, so the page does: a use prints the symbol and the body prints once under Definitions."""
    model = varied(
        DISPATCH_MODEL,
        **{'expressions.supply': 'sum(p, over=generator)', 'constraints.balance.expression': 'supply == load'},
    )
    symbol = fmt.subscript(fmt.italic('supply'), ['t'])
    text = typeset(model, name, legend=False)
    assert text.count(symbol) == 2, 'once where the constraint uses it, once defining it'


@EVERY_FORMAT
def test_inlining_substitutes_a_named_expression_where_it_is_used(name: FormatName, fmt: Format):
    """What prints then is the math a backend builds, not the name it was spelled with."""
    model = varied(
        DISPATCH_MODEL,
        **{'expressions.supply': 'sum(p, over=generator)', 'constraints.balance.expression': 'supply == load'},
    )
    assert 'supply' not in typeset(model, name, legend=False, inline_expressions=True), (
        'inlined, so its name never prints'
    )


@EVERY_FORMAT
def test_inlining_keeps_the_definition_of_an_entry_the_math_never_reads(name: FormatName, fmt: Format):
    """Substitution has nowhere to put it: nothing in the objective or a constraint names it, so dropping its definition would drop the quantity from the page entirely."""
    model = varied(
        DISPATCH_MODEL,
        **{
            'expressions.supply': 'sum(p, over=generator)',
            'expressions.lcoe': 'sum(p * cost) / sum(p)',
            'constraints.balance.expression': 'supply == load',
        },
    )
    inlined = typeset(model, name, legend=False, inline_expressions=True)
    assert fmt.italic('lcoe') in inlined, 'an entry the math never reads still prints under its own name'
    assert 'supply' not in inlined, 'while one the math reads is substituted where it is read'


@EVERY_FORMAT
def test_an_entry_reading_a_dual_prints_italic(name: FormatName, fmt: Format):
    """Upright is what the model is given, and a shadow price is not: no data hands it over, the solve settles it — the same reason a variable is italic, though a dual carries no variable for `carries_variable` to find."""
    model = varied(DISPATCH_MODEL, **{'expressions.mp': 'dual(balance)'})
    assert fmt.subscript(fmt.italic('mp'), ['t']) in typeset(model, name, legend=False), (
        'the entry is read off the solution, so its own symbol is italic'
    )


@EVERY_FORMAT
def test_a_name_that_is_a_greek_letter_prints_as_the_letter(name: FormatName, fmt: Format):
    """A variable called `theta` set as the italic word *theta* is the one derived symbol no paper would accept."""
    model = varied(DISPATCH_MODEL, **{'variables.theta': {'dims': ['snapshot']}})
    assert fmt.greek('theta') in typeset(model, name)


@EVERY_FORMAT
def test_a_parameter_is_upright_and_a_variable_is_italic(name: FormatName, fmt: Format):
    """The one distinction a reader of a linear model cannot afford to guess."""
    text = typeset(DISPATCH_MODEL, name, legend=False)
    assert fmt.subscript(fmt.upright('load'), ['t']) in text
    assert fmt.subscript(fmt.italic('load'), ['t']) not in text, 'a parameter never prints italic'
    assert fmt.subscript('p', ['g', 't']) in text, 'a variable is chosen, so it stays italic'


def test_nothing_the_model_is_given_prints_italic():
    """The convention as a property of the whole document, not of a fragment: a rendering path added later reaches the page through its own call."""
    spec = to_spec(golden.MODEL)
    computed = set(spec.variables) | chosen_expressions(spec.program)
    italic = {m.replace(r'\_', '_') for m in re.findall(r'\\mathit\{([^}]*)\}', to_latex(golden.MODEL))}
    assert italic <= computed, (
        f'{sorted(italic - computed)} print italic and are neither chosen by the solver nor read off its '
        f'solution — upright is what the model is given, italic what it computes'
    )

    symbols = resolve(spec.program, LATEX, SymbolTable('latex'))
    given = {name: symbols.name[name] for name in spec.parameters}
    assert all(symbol.startswith(r'\mathrm{') for symbol in given.values()), (
        f'derived upright for every parameter, but got {sorted(s for s in given.values() if "mathrm" not in s)}'
    )


@EVERY_FORMAT
def test_a_dimension_is_not_a_head_a_qualifier_hangs_off(name: FormatName, fmt: Format):
    """`zone_cap` is a capacity *indexed by* zone, not a zone qualified by cap."""
    model = varied(
        DISPATCH_MODEL,
        **{'dimensions.zone': {'dtype': 'str'}, 'parameters.zone_cap': {'dims': ['zone']}},
    )
    text = typeset(model, name)
    assert fmt.upright('zone_cap') in text
    assert fmt.superscript(fmt.upright('zone'), fmt.upright('cap')) not in text, (
        'a dimension is not a head a qualifier hangs off'
    )


@EVERY_FORMAT
def test_the_objective_shows_the_summations_the_file_wrote(name: FormatName, fmt: Format):
    """One summation per ``sum`` in the expression, over the dims it took."""
    text = typeset(MIXED, name, legend=False)
    assert summations(text, fmt) == 2, 'each written sum is one summation'
    assert over_generators(fmt) in text, 'the capital term is summed over generators alone'


@EVERY_FORMAT
def test_two_sums_of_the_same_dims_stay_two_summations(name: FormatName, fmt: Format):
    """The file's structure survives to the page, even where it repeats itself."""
    text = typeset(varied(MIXED, **{'objective.expression': 'sum(p * cost) + sum(p * cost)'}), name, legend=False)
    assert summations(text, fmt) == 2, 'two written sums are two summations'


@EVERY_FORMAT
def test_a_subtracted_summation_keeps_the_sign_outside_it(name: FormatName, fmt: Format):
    """The sign is applied to the whole reduction, and the bracket says so."""
    text = typeset(varied(MIXED, **{'objective.expression': 'sum(p * cost) - sum(p_nom * capex)'}), name, legend=False)
    opener = fmt.parenthesise('BODY').split('BODY')[0] + over_generators(fmt)
    assert f'{fmt.operators["minus"]} {opener}' in text


def test_a_sum_that_reads_no_value_column_asks_only_that_the_key_has_a_row():
    """`sum(u, over=generator, by=zoning[snapshot])` died with `KeyError: 'zone'`."""
    row = _grouped(['snapshot'], 'sum(u, over=generator, by=zoning[snapshot]) <= cap')
    assert r'\sum_{g \in \mathcal{G} \,:\, \left( g,\ t \right) \in \mathcal{O}}' in row, (
        'the condition is that the dimension lists the pair, and the unread mapping is written nowhere'
    )


@pytest.mark.parametrize(
    ('where', 'quantifier'),
    [
        pytest.param(
            'connection[port, unit]', lambda fmt: f'{fmt.operators["forall"]} {_connected(fmt)}', id='the-members-named'
        ),
        pytest.param(
            'connection[port, unit] AND capacity > 0',
            lambda fmt: f'{fmt.operators["forall"]} {_connected(fmt)} {fmt.operators["such_that"]} ',
            id='further-condition-after-the-colon',
        ),
        pytest.param(
            'connection[port, unit] AND link[port, t]',
            lambda fmt: (
                f'{fmt.operators["forall"]} {_connected(fmt)} {fmt.operators["such_that"]} '
                f'{fmt.parenthesise(fmt.joined(["p", "t"], ""))} {fmt.operators["in"]} {fmt.script("L")}'
            ),
            id='second-dimension-sharing-a-member-is-a-condition',
        ),
        pytest.param(
            'connection[bus]',
            lambda fmt: (
                f'{fmt.operators["forall"]} '
                f'{fmt.joined([f"{i} {fmt.operators['in']} {fmt.script(i.upper())}" for i in "ptu"], "")} '
                f'{fmt.operators["such_that"]} '
            ),
            id='a-mapping-defined-is-a-condition',
        ),
        pytest.param(
            'connection[port, unit] OR capacity > 0',
            lambda fmt: (
                f'{fmt.operators["forall"]} '
                f'{fmt.joined([f"{i} {fmt.operators['in']} {fmt.script(i.upper())}" for i in "ptu"], "")} '
                f'{fmt.operators["such_that"]} {fmt.parenthesise(fmt.joined(["p", "u"], ""))}'
            ),
            id='under-or-a-condition',
        ),
    ],
)
@EVERY_FORMAT
def test_a_dimension_with_members_ranges_over_its_tuples(name: FormatName, fmt: Format, where: str, quantifier):
    """`where: connection[port, unit]` over `unit`, `port` and `t` printed `∀ p ∈ P, t ∈ T, u ∈ U : (p, u) ∈ C`."""
    model = varied(
        CONNECTED,
        **{'constraints.limit': {'dims': ['unit', 'port', 't'], 'where': where, 'expression': 'flow <= capacity'}},
    )
    assert quantifier(fmt) in typeset_line(model, 'limit', name), f'the quantifier of `where: {where}`'


@EVERY_FORMAT
def test_a_variable_narrowed_by_a_dimension_with_members_is_over_it(name: FormatName, fmt: Format):
    """`flow` was listed and summed over the product of its members, though it exists only where `(p, u) ∈ C`."""
    text = typeset(CONNECTED, name)
    product = fmt.joined([fmt.script('C'), fmt.script('T')], fmt.operators['times'])
    assert f'{fmt.operators["forall"]} {_connected(fmt)}' in typeset_line(CONNECTED, 'flow', name)
    assert fmt.summation(_connected(fmt), '').rstrip() in text, 'the sum of the variable ranges over its tuples'
    assert f'over {fmt.math(product)}' in text, 'the legend lists the variable over the dimension, not its members'


@EVERY_FORMAT
def test_a_sum_over_one_member_keeps_its_own_range(name: FormatName, fmt: Format):
    """Summing `flow` over `port` alone leaves `u` bound outside the sum, so `connection` binds no index of it."""
    model = varied(CONNECTED, **{'objective.expression': 'sum(sum(flow, over=port))'})
    assert fmt.summation(f'p {fmt.operators["in"]} {fmt.script("P")}', '').rstrip() in typeset(model, name)


@EVERY_FORMAT
def test_a_string_value_in_a_where_prints_as_a_quoted_label(name: FormatName, fmt: Format):
    """`fuel == 'gas_ccgt'` rendered the label in text mode, where MathJax prints the underscore's escape as a literal backslash — and an operator-valued label such as `'>='` read as `= >=`, an equals against a bare glyph."""
    model = {
        'dimensions': {'plant': {'dtype': 'str'}},
        'parameters': {'fuel': {'dims': ['plant'], 'dtype': 'str'}, 'cost': {'dims': ['plant']}},
        'variables': {'p': {'dims': ['plant'], 'where': "fuel == 'gas_ccgt'"}},
        'objective': {'expression': 'sum(p * cost)'},
    }
    text = typeset(model, name, legend=False)
    assert fmt.quoted('gas_ccgt') in text
    unquoted = text.replace(fmt.quoted('gas_ccgt'), '')
    assert fmt.prose('gas_ccgt') not in unquoted, 'a string value is data, never words inside math'


@EVERY_FORMAT
def test_a_comparison_of_expressions_prints_as_the_arithmetic_it_is(name: FormatName, fmt: Format):
    """`cost <= p_max / 2` on a quantifier renders each side as an expression, around the relation."""
    model = varied(DISPATCH_MODEL, **{'variables.p.where': 'cost <= p_max / 2'})
    text = typeset(model, name, legend=False)
    p_max = fmt.subscript(fmt.superscript(fmt.upright('p'), fmt.upright('max')), ['g'])
    cost = fmt.subscript(fmt.upright('cost'), ['g'])
    assert f'{cost} {fmt.operators["le"]} {fmt.fraction(p_max, "2")}' in text


@EVERY_FORMAT
def test_a_count_prints_as_the_size_of_the_set_the_condition_admits(name: FormatName, fmt: Format):
    """A count is a cardinality over a set by comprehension, which is how a paper writes one."""
    model = varied(DISPATCH_MODEL, **{'constraints.balance.where': 'count(p_max > 0, over=generator) >= 2'})
    text = typeset(model, name, legend=False)
    p_max = fmt.subscript(fmt.superscript(fmt.upright('p'), fmt.upright('max')), ['g'])
    counted = fmt.set_of(
        f'g {fmt.operators["in"]} {"\\mathcal{G}" if name == "latex" or name == "markdown" else "cal(G)"}',
        f'{p_max} {fmt.operators["gt"]} 0',
    )
    assert f'{fmt.cardinality(counted)} {fmt.operators["ge"]} 2' in text


@EVERY_FORMAT
def test_a_translated_condition_prints_at_the_index_it_reads(name: FormatName, fmt: Format):
    """The translation shows at the leaf, as it does for arithmetic — it emits no operator of its own."""
    model = varied(
        DISPATCH_MODEL, **{'constraints.balance.where': 'load AND NOT shift(load, along=snapshot, offset=1)'}
    )
    text = typeset(model, name, legend=False)
    assert f'{fmt.subscript(fmt.upright("load"), ["t"])} {fmt.prose(" is defined")}' in text
    moved = fmt.subscript(fmt.upright('load'), [f't {fmt.operators["minus"]} 1'])
    assert f'{moved} {fmt.prose(" is defined")}' in text, 'the translated half reads one coordinate back'


@EVERY_FORMAT
def test_an_assumption_prints_under_its_own_heading(name: FormatName, fmt: Format):
    """What the data is held to prints with the math, because a reader checking it reads the same document."""
    model = varied(DISPATCH_MODEL, assumptions={'costs_are_positive': 'cost > 0'})
    text = typeset(model, name, legend=False)
    section = text[text.index('Assumptions') :]
    assert fmt.subscript(fmt.upright('cost'), ['g']) in section
    assert f'{fmt.operators["gt"]} 0' in section, 'the line aligns on the relation, which leads the right side'
    assert 'Assumptions' not in typeset(DISPATCH_MODEL, name, legend=False), (
        'a model that assumes nothing of its data prints no heading for it'
    )


@EVERY_FORMAT
def test_a_curve_prints_what_its_method_assumes_of_the_breakpoints(name: FormatName, fmt: Format):
    """The conditions a method implies are the data's too, so they print where the written ones do."""
    text = typeset(EXAMPLES / 'piecewise.yaml', name, legend=False)
    section = text[text.index('Assumptions') :]
    assert 'cost_curve_increasing' in section.replace(r'\_', '_'), (
        'a condition is named after the entry whose method implies it'
    )
    assert fmt.operators['lt'] in section, 'the x-axis is strictly increasing between neighbours'
    assert fmt.operators['or'] in section, 'the either-way bend is two counts joined by or, one per direction'


def test_a_condition_a_method_states_is_a_line_that_may_be_asked_for_before_it_is_written_out():
    """The document prints a curve's conditions from an unexpanded model, so the reader may ask for one by name."""
    curve = to_spec(EXAMPLES / 'piecewise_lp.yaml')
    line = typeset_line(curve, 'cost_curve_increasing', 'latex')

    assert 'is defined' not in line, 'the increasing condition is a comparison, not a definedness test'
    assert line == typeset_line(curve.expand('piecewise'), 'cost_curve_increasing', 'latex'), (
        'and it prints the same line whether or not the curve has been written out'
    )


def test_a_curve_prints_over_the_frame_its_expansion_builds_one_per_coordinate_of():
    """The quantifier is the block's `dims:`, as the rows the expansion emits are."""
    model = varied(
        _CURVE,
        **{
            'dimensions.generator': {'dtype': 'str'},
            'piecewise.curve.dims': ['snapshot', 'generator'],
            'parameters.bp_x.dims': ['generator', 'bp'],
            'parameters.bp_y.dims': ['generator', 'bp'],
            'variables.p.dims': ['snapshot', 'generator'],
            'variables.op_cost.dims': ['snapshot', 'generator'],
            'objective.expression': 'sum(op_cost)',
        },
    )
    spec = to_spec(model)
    emitted = spec.expand('piecewise').constraints['curve_p'].dims

    printed = typeset_line(spec, 'curve', 'latex')
    assert printed.endswith(r'\forall\, g \in \mathcal{G},\ t \in \mathcal{T}')
    assert emitted == ('generator', 'snapshot'), 'the quantifier above is that frame, sorted by name'


def test_the_expansion_prints_the_rows_the_entry_states():
    """Which is the whole reason the entry prints as one line: the two readings are one call apart."""
    spec = to_spec(_CURVE)

    assert 'curve_lam' not in to_markdown(spec), 'nothing a curve emits is named where the curve itself prints'
    assert 'curve_convexity' in to_markdown(spec.expand()), 'and every row of it is named where the expansion prints'


@pytest.mark.parametrize('fmt', sorted(FORMATS))
@pytest.mark.parametrize('path', SPECS, ids=lambda path: str(path.relative_to(EXAMPLES)))
def test_the_order_a_file_lists_its_entries_in_prints_nowhere(path, fmt):
    """The document printed each section's entries, and the legend its dimensions, in the order the file listed them, so two files that state one model printed two documents."""
    spec = to_spec(path)
    assert typeset(to_spec(entries_reversed(spec.to_dict())), fmt) == typeset(spec, fmt), (
        'every section prints its entries sorted by name, whatever order the file lists them in'
    )


@pytest.mark.parametrize('fmt', sorted(FORMATS))
@pytest.mark.parametrize('path', SPECS, ids=lambda path: str(path.relative_to(EXAMPLES)))
def test_the_order_a_dims_list_is_written_in_prints_nowhere(path, fmt):
    """An entry printed its indices in the order its `dims:` wrote them, so two files that state one model printed two documents."""
    spec = to_spec(path)
    assert typeset(to_spec(sets_reversed(spec.to_dict())), fmt) == typeset(spec, fmt), (
        'every index prints sorted by name, whatever order a dims: list is written in'
    )
