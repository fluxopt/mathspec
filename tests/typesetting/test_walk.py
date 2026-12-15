# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Properties of the walk, asserted for every format; and the symbol derivation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from mathspec._typesetting import FORMATS, to_latex, typeset, typeset_line
from mathspec._typesetting.format import OPERATOR_NAMES
from mathspec._typesetting.symbols import _derive_name_symbol
from mathspec._validation import to_spec
from mathspec.errors import LanguageError
from tests.fixtures import DISPATCH_MODEL, EXAMPLES, OPERATOR_PROBES, varied
from tests.typesetting.fixtures import EVERY_FORMAT, LATEX

if TYPE_CHECKING:
    from mathspec._typesetting import FormatName
    from mathspec._typesetting.format import Format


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
