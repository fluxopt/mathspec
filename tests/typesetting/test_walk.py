# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Properties of the walk, asserted for every format; and the symbol derivation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from mathspec import to_latex, to_spec, typeset, typeset_line
from mathspec._typesetting import FORMATS, to_markdown, to_typst, typeset_symbols
from mathspec._typesetting.format import OPERATOR_NAMES, number
from mathspec._typesetting.symbols import _derive_name_symbol, chosen_expressions
from mathspec.errors import LanguageError, SchemaError
from tests.fixtures import DISPATCH_MODEL, EXAMPLES, OPERATOR_PROBES, varied
from tests.fixtures import DISPATCH_MODEL as DISPATCH
from tests.typesetting import golden
from tests.typesetting.fixtures import EVERY_FORMAT, LATEX, TYPST_SYMBOLS

if TYPE_CHECKING:
    from mathspec._typesetting import FormatName
    from mathspec._typesetting.format import Format
    from mathspec.spec import Spec


@EVERY_FORMAT
def test_a_format_spells_every_operator_the_walk_can_emit(name: FormatName, fmt: Format):
    """A missing spelling is a KeyError deep in a walk, on whichever model first happens to use that operator."""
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
    """A shift by 0 prints no operator, but the legend read every partitioned translation as printed and explained a grouped operator the page never shows."""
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
    """Each row is introduced where its symbol is used, and nowhere else."""
    assert row in typeset(printing, name), 'the symbol prints, so the legend explains it'
    assert row not in typeset(silent, name), 'a row explaining a contrast the page does not draw is a dead end'


@EVERY_FORMAT
def test_a_description_is_joined_to_its_name_by_a_dash_the_format_renders(name: FormatName, fmt: Format):
    """``---`` is TeX's em-dash ligature and Typst's, and nothing in Markdown."""
    described = varied(DISPATCH_MODEL, **{'parameters.cost.description': 'marginal cost'})
    text = typeset(described, name)
    assert f'{fmt.dash} marginal cost' in text
    if fmt is FORMATS['markdown']:
        assert '---' not in text.replace('|---|---|', ''), 'markdown renders the ligature literally'


@EVERY_FORMAT
def test_an_invalid_model_is_refused_before_anything_renders(name: FormatName, fmt: Format):
    broken = varied(DISPATCH_MODEL, **{'objective.expression': 'p * nonexistent'})
    with pytest.raises(LanguageError):
        typeset(broken, name)


@EVERY_FORMAT
def test_a_dual_prints_the_constraint_symbol_not_a_same_named_variable(name: FormatName, fmt: Format):
    """`dual(c)` subscripts λ from a map of its own, so a variable sharing the constraint's name — a legal collision, constraints sit outside the flat namespace (#74) — cannot lend the dual its italic letter."""
    model = varied(
        DISPATCH_MODEL,
        **{
            'variables.balance': {'dims': ['snapshot'], 'bounds': {'lower': 0}},
            'expressions.mp': 'dual(balance)',
        },
    )
    text = typeset(model, name, legend=False)
    assert fmt.subscript(fmt.operators['dual'], [fmt.upright('balance'), 't']) in text, (
        'the dual takes the constraint symbol, upright'
    )
    assert fmt.subscript(fmt.operators['dual'], [fmt.italic('balance'), 't']) not in text, (
        'the dual must not borrow the same-named variable italic symbol'
    )


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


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
    """`marginal_cost` is not *marginal* raised to *cost*."""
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
    r"""Upright is what the data supplies, and it admits no exception — not for a single letter, and not for a Greek name, where an italic `\eta` that might be either is worse than an upright `\mathrm{eta}` that is one."""
    assert _derive_name_symbol(name, frozenset({'p', 'soc'}), LATEX, upright=True) == expected


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def summations(text: str, fmt: Format) -> int:
    """How many summations *text* opens, derived from the format's own spelling."""
    return text.count(fmt.summation('DOMAIN', 'BODY').split('DOMAIN')[0])


@pytest.mark.parametrize('path', OPERATOR_PROBES, ids=lambda p: p.stem)
@EVERY_FORMAT
def test_every_operator_probe_renders(path, name: FormatName, fmt: Format):
    """The walk consumes the same AST the language produces, so anything `to_spec` accepts it must print — a node it forgot is an exception, not a blank."""
    assert typeset(path, name).strip(), f'{path.name} rendered empty as {name}'


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


#: Two dimension tables a call can leave a column unread. A sum between the two
#: members of `zoning` reads no mapping at all, and a sum that consumes one
#: of the two mappings of `generator` leaves the other one.
UNREAD = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'generator': {'dtype': 'str', 'ordered': True},
        'zone': {'dtype': 'str'},
        'bus': {'dtype': 'str'},
        'technology': {'dtype': 'str'},
        'zoning': {'over': ['generator', 'snapshot'], 'missing': 'refused'},
    },
    'mappings': {
        'zoning': {'zone': {'dim': 'zone'}},
        'generator': {'bus': {'dim': 'bus'}, 'technology': {'dim': 'technology'}},
    },
    'parameters': {'cap': {'dims': []}},
    'variables': {
        'p': {'dims': ['snapshot', 'generator']},
        'f': {'dims': ['generator', 'bus']},
        'u': {'dims': ['generator']},
    },
}


def _grouped(dims: list[str], expression: str) -> str:
    """The constraint `c` over *dims*, as the one line of LaTeX it prints."""
    model = varied(UNREAD, **{'constraints.c': {'dims': dims, 'expression': expression}})
    return next(line for line in to_latex(model, legend=False).splitlines() if line.startswith(r'\text{c}'))


def test_a_value_column_the_call_consumes_is_a_condition_like_a_produced_one():
    """`sum(f, over=[generator, bus], by=generator[technology])` bound `b` and then said nothing about it, so the sum ran over every bus rather than over the one the dimension table puts each generator on."""
    row = _grouped(['technology'], 'sum(f, over=[generator, bus], by=generator[technology]) <= cap')
    assert (
        r'\sum_{g \in \mathcal{G},\ b \in \mathcal{B} \,:\, '
        r'\mathrm{bus}(g) = b \wedge \mathrm{technology}(g) = e}'
    ) in row, 'both columns the call touches are read, the key column first'


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


#: Two frames over generators, a mapping onto buses and a boolean mask — what the
#: scope and bracketing cases are written against.
BUSES = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'generator': {'dtype': 'str', 'ordered': True},
        'bus': {'dtype': 'str'},
    },
    'mappings': {'generator': {'bus_of': {'dim': 'bus'}}},
    'parameters': {'load': {'dims': ['snapshot']}, 'k': {'dims': []}, 'flag': {'dims': ['snapshot'], 'dtype': 'bool'}},
    'variables': {'p': {'dims': ['snapshot', 'generator']}, 'q': {'dims': ['snapshot', 'generator']}},
}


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
def test_a_reduction_under_its_own_dimension_takes_a_fresh_dummy(expression: str, expected: str):
    """Reusing `g` makes `bus_of(g) = bus_of(g)` a tautology — the sum of everything."""
    assert expected in _row(expression), "the reduction's dummy is primed, so it is not the row's own g"


@pytest.mark.parametrize(
    ('where', 'expected', 'forbidden'),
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
def test_a_condition_is_bracketed_exactly_where_it_could_read_otherwise(where: str, expected: str, forbidden: str):
    tex = _row('p <= q', where=where)
    assert expected in tex, 'the condition is bracketed where its scope could read otherwise'
    assert forbidden not in tex, 'a bracket a reader needs is missing, or one is there for nothing'


@pytest.mark.parametrize(
    ('expression', 'expected', 'forbidden'),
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
def test_a_sign_beside_an_operator_is_bracketed_or_folded(expression, expected, forbidden):
    tex = _row(expression)
    assert expected in tex, 'the sign folds into the operator or is bracketed beside it'
    assert forbidden not in tex, 'a sign beside an operator is what a reader misparses'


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
    """The set's index would otherwise shadow the frame's, and the two stand for different coordinates."""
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
    """`typeset_line` prints one line for a name; an assumption is now one of the names it takes."""
    model = varied(DISPATCH_MODEL, assumptions={'costs_are_positive': 'cost > 0'})
    assert typeset_line(model, 'costs_are_positive', 'latex') == (
        r'\mathrm{cost}_{g} > 0 \qquad \forall\, g \in \mathcal{G}'
    )


#: One curve, varied per case: two links pinned to it, over one breakpoint dim.
_CURVE = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'bp': {'dtype': 'int', 'ordered': True}},
    'parameters': {
        'bp_x': {'dims': ['bp']},
        'bp_y': {'dims': ['bp']},
        'reaches': {'dims': ['bp'], 'dtype': 'bool'},
        'committable': {'dims': ['snapshot'], 'dtype': 'bool'},
    },
    'variables': {
        'p': {'dims': ['snapshot'], 'bounds': {'lower': 0, 'upper': 100}},
        'op_cost': {'dims': ['snapshot'], 'bounds': {'lower': 0}},
        'on': {'dims': ['snapshot'], 'domain': 'binary'},
        'warm': {'dims': ['snapshot'], 'domain': 'binary', 'where': 'committable'},
    },
    'piecewise': {
        'curve': {'along': 'bp', 'dims': ['snapshot'], 'links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y']}}
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(op_cost, over=snapshot)'},
}


@pytest.mark.parametrize(
    ('patch', 'expected'),
    [
        pytest.param(
            {},
            r'\left( p_{t},\ \mathit{op\_cost}_{t} \right) \in \mathrm{pwl}_{b \in \mathcal{B}}'
            r'(\mathrm{bp\_x}_{b},\ \mathrm{bp\_y}_{b})',
            id='the-links-are-a-point-on-the-curve',
        ),
        pytest.param(
            {'piecewise.curve.method': 'convex'},
            r'\in \mathrm{conv}_{b \in \mathcal{B}}',
            id='the-convex-method-relaxes-it-onto-the-hull',
        ),
        pytest.param(
            {
                'piecewise.curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=']},
                'piecewise.curve.method': 'lp',
            },
            r'\mathit{op\_cost}_{t} \ge \mathrm{pwl}_{b \in \mathcal{B}}'
            r'(\mathrm{bp\_x}_{b},\ \mathrm{bp\_y}_{b})(p_{t})',
            id='a-bounded-link-states-one-side-of-the-curve',
        ),
        pytest.param(
            {
                'piecewise.curve.links': {
                    'p': ['p', 'bp_x'],
                    'op_cost': ['op_cost', 'bp_y', '>='],
                    'twice': ['p * 2', 'bp_x', '<='],
                },
            },
            r'\left( p_{t},\ \mathit{op\_cost}_{t},\ p_{t} \cdot 2 \right) \in \mathrm{pwl}_{b \in \mathcal{B}}'
            r'(\mathrm{bp\_x}_{b},\ \mathrm{bp\_y}_{b},\ \mathrm{bp\_x}_{b}) + \{0\} \times \mathbb{R}_{\ge 0} '
            r'\times \mathbb{R}_{\le 0}',
            id='bounded-links-beside-more-than-one-other-add-the-cone-their-signs-span',
        ),
        pytest.param(
            {'piecewise.curve.where': 'reaches', 'parameters.bp_x.missing': 0, 'parameters.bp_y.missing': 0},
            r'\mathrm{pwl}_{b \in \mathcal{B} \,:\, \mathrm{reaches}_{b}}',
            id='a-ragged-where-narrows-the-breakpoints-to-the-ones-it-admits',
        ),
        pytest.param(
            {'piecewise.curve.activity': 'on'},
            r'\in \mathit{on}_{t} \cdot \mathrm{pwl}',
            id='a-gate-multiplies-the-curve',
        ),
    ],
)
def test_a_curve_prints_as_the_curve_it_states(patch: dict[str, Any], expected: str):
    """The entry, not the rows it stands for: `typeset(spec.expand())` prints those."""
    assert expected in typeset_line(varied(_CURVE, **patch), 'curve', 'latex')


def test_a_gate_that_does_not_exist_everywhere_prints_the_two_arms_the_expansion_writes_two_rows_for():
    """The one place the walk decides what the weights sum to, which the expansion decides again."""
    spec = to_spec(varied(_CURVE, **{'piecewise.curve.activity': 'warm'}))

    rows = [name for name in spec.expand('piecewise').constraints if name.startswith('curve_convexity')]
    assert rows == ['curve_convexity', 'curve_convexity_ungated'], (
        'one row where the gate exists and one where it does not, because a row with an absent variable is no row'
    )
    assert (
        r'\begin{cases} \mathit{warm}_{t} & \text{if } \mathrm{committable}_{t} \\ 1 '
        r'& \text{otherwise} \end{cases} \cdot \mathrm{pwl}'
    ) in typeset_line(spec, 'curve', 'latex'), 'and the factor on the curve carries the same two arms'


#: The curve stated incrementally, switched by how many of its modules run.
_MODULAR = varied(
    _CURVE,
    **{
        'variables.modules': {'dims': ['snapshot'], 'domain': 'integer', 'bounds': {'lower': 0}},
        'piecewise.curve.method': 'incremental',
        'piecewise.curve.activity': 'modules',
    },
)
#: Where the integer-gated curve starts in LaTeX, which Markdown sets its math in too.
_START = r'\left( \mathrm{bp\_x}_{\min \mathcal{B}},\ \mathrm{bp\_y}_{\min \mathcal{B}} \right)'


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        *(
            pytest.param(
                name,
                rf'\left( p_{{t}},\ \mathit{{op\_cost}}_{{t}} \right) \in \mathit{{modules}}_{{t}} \cdot {_START} + '
                rf'\min(\mathit{{modules}}_{{t}},\ 1) \cdot \left( \mathrm{{pwl}}_{{b \in \mathcal{{B}}}}'
                rf'(\mathrm{{bp\_x}}_{{b}},\ \mathrm{{bp\_y}}_{{b}}) - {_START} \right) \qquad \forall\, t \in '
                r'\mathcal{T}',
                id=name,
            )
            for name in ('latex', 'markdown')
        ),
        pytest.param(
            'typst',
            '(p_(t), italic("op_cost")_(t)) in italic("modules")_(t) dot (upright("bp_x")_(min cal(B)), '
            'upright("bp_y")_(min cal(B))) + min(italic("modules")_(t), 1) dot (upright("pwl")_(b in cal(B))'
            '(upright("bp_x")_(b), upright("bp_y")_(b)) - (upright("bp_x")_(min cal(B)), '
            'upright("bp_y")_(min cal(B)))) quad forall t in cal(T)',
            id='typst',
        ),
    ],
)
def test_an_integer_gate_prints_the_curve_it_moves_off_its_first_breakpoint(name: FormatName, expected: str):
    """The gate printed as a factor on the curve, which is exact only for a binary."""
    assert typeset_line(_MODULAR, 'curve', name) == expected


@pytest.mark.parametrize(
    ('patch', 'expected'),
    [
        pytest.param(
            {'piecewise.curve.where': 'reaches', 'parameters.bp_x.missing': 0, 'parameters.bp_y.missing': 0},
            r'\mathrm{bp\_x}_{\min \{ b \in \mathcal{B} \,:\, \mathrm{reaches}_{b} \}}',
            id='a-ragged-curve-starts-at-the-first-breakpoint-it-runs-through',
        ),
        pytest.param(
            {'piecewise.curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=']}},
            r'\mathit{op\_cost}_{t} \ge \left( \mathit{modules}_{t} \cdot ' + _START,
            id='a-bounded-link-reads-the-whole-moved-curve-as-a-function',
        ),
        pytest.param(
            {
                'piecewise.curve.links': {
                    'p': ['p', 'bp_x'],
                    'op_cost': ['op_cost', 'bp_y', '>='],
                    'twice': ['p * 2', 'bp_x', '<='],
                },
            },
            r' \right) + \{0\} \times \mathbb{R}_{\ge 0} \times \mathbb{R}_{\le 0}',
            id='bounded-links-add-their-cone-to-the-moved-curve',
        ),
        pytest.param(
            {
                'parameters.committable': {'dims': ['snapshot'], 'dtype': 'bool'},
                'variables.modules.where': 'committable',
            },
            r'\min(\begin{cases} \mathit{modules}_{t} & \text{if } \mathrm{committable}_{t} \\ 1 '
            r'& \text{otherwise} \end{cases},\ 1)',
            id='a-masked-gate-is-1-where-it-does-not-exist',
        ),
    ],
)
def test_an_integer_gate_moves_the_curve_in_every_form_a_curve_prints_in(patch: dict[str, Any], expected: str):
    """A ragged curve, a bounded link, a cone and a gate that leaves some curves ungated each print the moved curve."""
    assert expected in typeset_line(varied(_MODULAR, **patch), 'curve', 'latex')


def test_a_walked_link_prints_as_the_family_of_rows_that_read_one_curve():
    """Printed off the union of the links' dims, every flow sat on every converter's curve and no mapping showed."""
    printed = typeset_line(to_spec(EXAMPLES / 'piecewise_coupling.yaml'), 'operating_point', 'latex')

    family = r'_{f \in \mathcal{F} \,:\, \mathrm{converter}(f) = o}'
    assert printed.startswith(rf'\left( \mathit{{rate}}_{{f,t}} \right){family} \in'), 'a converter ties its own flows'
    assert rf'(\left( \mathrm{{bp\_rate}}_{{b,f}} \right){family})' in printed, 'each flow reads its own breakpoints'
    assert printed.endswith(r'\forall\, o \in \mathcal{O},\ t \in \mathcal{T} \,:\, \mathrm{has\_curve}_{o}'), (
        'one curve per converter that has one, not per flow'
    )


@EVERY_FORMAT
def test_a_set_is_labelled_by_the_entry_that_declares_it(name: FormatName, fmt: Format):
    """The line was labelled ``<variable> sos``, a name the file never wrote, while every other line carries its key."""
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


# ---------------------------------------------------------------------------
# A cased expression is the one named expression that prints: once, as a definition, and its uses name it.
# ---------------------------------------------------------------------------


#: One region and the fallback. `opening` is a column and `otherwise` a scalar,
#: so the cases alone would not give a quantity its shape — the `dims` does.
BY_REGION = {
    'dims': ['snapshot', 'generator'],
    'cases': {'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max'}},
    'otherwise': 0,
}

#: The dispatch model, with a quantity defined by region and a constraint using it.
CASED = varied(
    DISPATCH,
    **{
        'expressions.headroom': BY_REGION,
        'constraints.spare': {'dims': ['snapshot', 'generator'], 'expression': 'p <= headroom'},
    },
)

#: One cased expression reached only through another's case. `opening_cost` has
#: no variable of its own — its route to one runs through `headroom`.
_NESTED = varied(
    CASED,
    **{
        'expressions.headroom.cases.opening.expression': 'p',
        'expressions.opening_cost.dims': ['snapshot', 'generator'],
        'expressions.opening_cost.cases': {
            'opening': {'when': 'position(snapshot) == 0', 'expression': 'headroom * cost'},
        },
        'expressions.opening_cost.otherwise': 0,
        'constraints.spare.expression': 'p <= opening_cost',
    },
)


@EVERY_FORMAT
def test_a_cased_expression_is_the_exception_that_keeps_its_name(name: FormatName, fmt: Format):
    """The other way round — the block inlined at each use — is what the AST does and the wrong thing to print: a block three arms tall puts whatever follows it beside its middle row."""
    rendered = typeset(CASED, name, legend=False)
    indexed = fmt.subscript(fmt.upright('headroom'), ['g', 't'])
    assert rendered.count(indexed) == 2, (
        'one use and one definition, no more — counted indexed, because Typst spells a row label and an upright '
        'symbol the same way and only the symbol carries the dims'
    )
    titles = ('Variable domains', 'Definitions', 'Objective', 'Subject to')
    assert sorted(titles, key=rendered.find) == list(titles), (
        'the definition has a section of its own, after the domains and before the objective'
    )


def test_a_variable_reached_through_another_cased_expression_still_prints_chosen():
    """The given/chosen cut follows the whole chain, not one link of it."""
    assert chosen_expressions(to_spec(_NESTED).program) == {'headroom', 'opening_cost'}, (
        'the chain is followed to its end, so both are chosen'
    )


def test_the_table_may_rename_a_named_expression_cased_or_plain():
    """Both print under their own name, so both are the table's to spell."""
    tex = to_latex(CASED, symbols={'notation': 'latex', 'names': {'headroom': r'\bar h'}}, legend=False)
    assert r'\bar h_{g,t}' in tex

    plain = varied(DISPATCH, **{'expressions.supply': 'sum(p, over=generator)'})
    tex = to_latex(plain, symbols={'notation': 'latex', 'names': {'supply': 's'}}, legend=False)
    assert 's_{t} & =' in tex, 'the definition prints under the spelling the table gave'


# ---------------------------------------------------------------------------
# One entry typesets to the bare line the whole-model render prints for it.
# ---------------------------------------------------------------------------


#: A variable-carrying reduction, a scalar reduction, a data-only body, and a
#: constraint reading the first — the shapes a line has to read.
PLAIN = varied(
    DISPATCH,
    **{
        'expressions.spend': 'sum(p * cost, over=generator)',
        'expressions.total': 'sum(p)',
        'expressions.priced': 'cost * 2',
        'constraints.budgeted': {'dims': ['snapshot'], 'where': 'load > 0', 'expression': 'spend <= 10'},
    },
)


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
    """The frame comes from the declared `dims` of a cased expression, a constraint or a variable, and from the body's own dims of a plain expression; the given/chosen cut a variable inside it decides."""
    assert typeset_line(model, name, 'latex') == expected


@EVERY_FORMAT
def test_the_line_is_bare_math_with_its_quantifier(name: FormatName, fmt: Format):
    """No label, no delimiters, no number: the caller lays it out."""
    line = typeset_line(PLAIN, 'budgeted', name)
    assert fmt.operators['forall'] in line and fmt.operators['such_that'] in line, 'quantifier and mask'
    assert 'budgeted' not in line, 'the label is the name the caller already holds'
    assert not line.startswith(('$', '\\begin')), 'math only, for a math context the caller controls'


def test_a_line_on_its_own_inlines_the_expressions_it_uses_unless_told_otherwise():
    """No Definitions section stands beside one line, so `budgeted` reads `spend` by body by default and by symbol on request."""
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


def test_a_body_naming_another_expression_inlines_it_on_its_own_and_names_it_in_the_document():
    """On its own, `double_spend` is complete only with `spend` substituted; in the document both are defined, each once, so a use prints the symbol."""
    model = varied(PLAIN, **{'expressions.double_spend': 'spend * 2'})
    assert typeset_line(model, 'double_spend', 'latex') == (
        r'\mathit{double\_spend}_{t} = \left( \sum_{g \in \mathcal{G}} p_{g,t} \cdot \mathrm{cost}_{g} \right) '
        r'\cdot 2 \qquad \forall\, t \in \mathcal{T}'
    )
    assert typeset_line(model, 'double_spend', 'latex', inline_expressions=False) == (
        r'\mathit{double\_spend}_{t} = \mathit{spend}_{t} \cdot 2 \qquad \forall\, t \in \mathcal{T}'
    )


#: A row that adds a named term that opens with a minus.
NEGATED_TERM = varied(
    PLAIN,
    **{
        'expressions.drawn': '-spend + total',
        'constraints.net': {'dims': ['snapshot'], 'expression': 'spend + drawn == 0'},
    },
)


def test_a_substituted_term_that_opens_with_a_minus_prints_as_a_subtraction():
    """`spend + drawn`, with `drawn: -spend + total`, printed `spend + -spend + total` once substituted."""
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


#: A column and a row family this file reads, each named by something that prints.
GIVEN = varied(
    PLAIN,
    **{
        'given.variables.flow': {'dims': ['snapshot']},
        'given.constraints.clearing': {'dims': ['snapshot']},
        'expressions.price': 'dual(clearing)',
        'expressions.drawn': 'flow * 2',
    },
)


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
    """Constraints sit outside the flat namespace, so the model admits the pair; one line prints one of them."""
    model = varied(PLAIN, **{'constraints.p': {'dims': ['snapshot', 'generator'], 'expression': 'p <= 1'}})
    with pytest.raises(SchemaError, match="'p' is declared twice, as constraint and as variable"):
        typeset_line(model, 'p', 'latex')


def test_a_format_nobody_spells_is_refused():
    with pytest.raises(ValueError, match="'docx' is not a format this package prints"):
        typeset_line(PLAIN, 'spend', 'docx')  # pyrefly: ignore[bad-argument-type]  # the refusal under test


# ---------------------------------------------------------------------------
# The symbol table.
# ---------------------------------------------------------------------------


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
    """A name any method could write counted as declared, so a table naming the
    chord of a curve that has none, or the curve's own set, was ignored rather
    than refused."""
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
