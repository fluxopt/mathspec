# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""What `to_spec` refuses with no data attached, and how it says so."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, get_args

import pytest

from mathspec import advice, to_spec
from mathspec._boundedness import unbounded_notes
from mathspec._degree import check_binary, check_expression
from mathspec._operators import BUILTIN_NAMES
from mathspec._resolution import Namespace
from mathspec._spelling import spelled
from mathspec.errors import DimensionError, LanguageError, SchemaError
from mathspec.program import AdviceKind, Reach
from tests.fixtures import (
    DISPATCH_MODEL,
    EXAMPLES,
    SMALL_MODEL,
    TWO_SETS,
    cased,
    raw_of,
    refusal_of,
    small_expression,
    small_spec,
    spec_of,
    varied,
    where_of,
)

#: `position(dim)` needs a mapping over *that* dimension, so one over it and one into it.
POSITION_SPEC = to_spec(
    {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'period': {'dtype': 'int'}},
        'mappings': {'snapshot': {'period': {'dim': 'period'}}, 'period': {'snapshot': {'dim': 'snapshot'}}},
        'parameters': {'load': {'dims': ['snapshot']}},
        'variables': {'p': {'dims': ['snapshot']}},
    }
)


@pytest.mark.parametrize(
    ('mask', 'fragments'),
    [
        ('position(load) == 0', ["counts along a dimension's coordinates", "'load' is a parameter"]),
        ('position(nope) == 0', ["'nope' is not declared"]),
        (
            'position(snapshot, within=load[snapshot]) == 0',
            ['position(within=load[...]) does not name a dimension', "Declare the mapping under 'mappings:'"],
        ),
        (
            'position(snapshot, within=period[snapshot]) == 0',
            ["no key column over 'snapshot'", "Its key is ['period']"],
        ),
    ],
    ids=['a parameter', 'undeclared', 'within= is not a mapping', 'within= is over another dim'],
)
def test_a_position_the_language_cannot_resolve_is_refused(mask: str, fragments: list[str]):
    """`position(dim)` — the conversion #32 put on the left-hand side."""
    with pytest.raises(LanguageError) as caught:
        where_of(mask, Namespace(POSITION_SPEC), 'the mask')
    for fragment in fragments:
        assert fragment in str(caught.value)


def test_a_signed_literal_is_a_number_on_a_side():
    spec = small_spec(**{'variables.p.where': 'c > -1 AND c < 10'})
    assert spec.variables['p'].where == 'c > -1 AND c < 10'


@pytest.mark.parametrize(
    ('patch', 'where'),
    [
        pytest.param({}, 'c <= 0.5 * k', id='arithmetic-on-a-side'),
        pytest.param({}, 'c / (k + 1) > 0', id='a-divisor-that-adds'),
        pytest.param({}, '(1 + k) ** c > 1', id='a-base-that-adds'),
        pytest.param({}, 'c > k', id='two-parameters'),
        pytest.param({}, '2 < c', id='a-literal-on-the-left'),
        pytest.param({'macros.half': {'args': ['x'], 'template': 'x / 2'}}, 'c <= half(k)', id='a-macro'),
        pytest.param({'expressions.e': 'c * 2'}, 'e > 0', id='a-named-expression-on-the-left'),
        pytest.param({'expressions.e': 'c * 2'}, 'k < e', id='a-named-expression-on-the-right'),
        pytest.param({'parameters.d': {'dims': ['h']}}, 'c <= at(d, by=g[h])', id='a-lookup-through-a-mapping'),
        pytest.param(
            {}, 'c - shift(c, along=g, offset=1, edge=0) <= k AND position(g) > 0', id='a-translation-with-its-edge'
        ),
    ],
)
def test_a_where_comparing_expressions_loads(patch, where):
    spec = small_spec(**patch, **{'variables.p.where': where})
    assert spec.variables['p'].where == where


def test_a_count_over_a_list_reduces_every_dim_in_it_away():
    mask = where_of('count(q, over=[h, g]) >= 1', Namespace(small_spec()), 'probe')
    assert mask is not None
    assert mask.dims == (), "'q' is read over g and h, and both are counted away"
    assert mask.root.over == ('g', 'h'), 'the dims of the count are sorted, whatever the order written'


@pytest.mark.parametrize(
    ('operand', 'call', 'patch'),
    [
        pytest.param('q', 'sum(q, over=h, by=g[g])', {}, id='over-names-only-columns'),
        pytest.param(
            'qt',
            'sum(qt, over=[h, t], by=g[g])',
            {'dimensions.t': {}, 'variables.qt': {'dims': ['g', 'h', 't']}},
            id='over-names-a-dimension-beside-the-columns',
        ),
    ],
)
def test_the_rewrite_a_sum_grouped_by_the_whole_key_names_is_one_the_language_takes(operand, call, patch):
    message = refusal_of(**{'constraints.k': {'dims': ['g'], 'expression': f'{call} >= 0'}}, **patch)
    named = re.search(r'Write (.*?), or group', message)
    assert named is not None, f'the refusal holds out no call to write instead: {message}'
    rewrite = named.group(1).replace('...', operand)
    small_spec(**{'constraints.k': {'dims': ['g'], 'expression': f'{rewrite} >= 0'}}, **patch)


def test_a_list_of_models_is_not_a_model():
    """Composition is Python's, not the file's (#30) — and the refusal is the package's own, so the CLI's one except catches it."""
    with pytest.raises(SchemaError, match='to_spec takes one file, one dict or one Spec, not a list'):
        to_spec([DISPATCH_MODEL, DISPATCH_MODEL])


def test_a_text_whose_last_line_ends_like_a_file_name_is_still_text():
    model = to_spec(DISPATCH_MODEL)
    assert to_spec(model.to_yaml().rstrip('\n') + '\ndescription: see notes.yaml') != model


def test_the_frame_must_name_declared_dimensions():
    with pytest.raises(SchemaError, match="references undeclared dimension 'region'"):
        to_spec(cased(dims=['snapshot', 'region']))


def test_a_fault_in_an_arm_names_the_entry_and_is_reported_once():
    model = cased({'opening': {'when': 'position(snapshot) == 0', 'expression': 'nope'}})
    model['constraints'] = {
        name: {'dims': ['snapshot', 'generator'], 'expression': f'p <= headroom + {n}'}
        for n, name in enumerate(('cap', 'floor'))
    }
    message = refusal_of(model)
    assert message.count("'nope' not found") == 1, 'two constraints read it; the fault is reported once'
    assert "Named expression 'headroom', case 'opening'" in message
    for name in ('cap', 'floor'):
        assert f"Constraint '{name}': named expression 'headroom' does not load" in message, (
            'a use site names the entry it could not read, and does not repeat its fault'
        )


@pytest.mark.parametrize(
    'patch',
    [
        pytest.param({'constraints.balance.expression': ' + '.join(['p'] * 400) + ' >= load'}, id='a-constraint'),
        pytest.param({'objective.expression': ' + '.join(['sum(p)'] * 400)}, id='the-objective'),
        pytest.param({'variables.p.where': ' AND '.join(['p_max > 0'] * 400)}, id='a-where-string'),
    ],
)
def test_an_expression_too_deep_to_walk_fails_as_a_language_error(patch):
    with pytest.raises(LanguageError, match='past the 100 levels'):
        to_spec(varied(DISPATCH_MODEL, **patch))


@pytest.mark.parametrize(
    'constraints',
    [
        pytest.param({}, id='an-entry-nothing-reads'),
        pytest.param({'c': {'dims': ['g'], 'expression': 'p <= bad'}}, id='an-entry-a-constraint-reads'),
    ],
)
def test_a_plain_entry_that_breaks_a_dim_rule_is_refused_at_load_under_its_own_name(constraints):
    model = varied(SMALL_MODEL, expressions={'bad': {'expression': 'sum(k, over=g)'}}, constraints=constraints)
    with pytest.raises(DimensionError, match=r"(?m)^Named expression 'bad': sum\(over=g\)"):
        to_spec(model)


def test_a_parameter_named_inf_is_a_bound():
    """`inf` is an ordinary name, so a declared parameter `inf` bounds a variable (#863)."""
    spec = to_spec(varied(SMALL_MODEL, **{'parameters.inf': {'dims': ['g']}, 'variables.p.bounds': {'upper': 'inf'}}))
    assert spec.program.variables['p'].upper is not None, 'the bound reads the parameter'


@pytest.mark.parametrize(
    ('declared', 'read'),
    [
        pytest.param({'over': ['g', 'h']}, 'absent', id='left-out-is-absent'),
        pytest.param({'over': ['g', 'h'], 'missing': 'absent'}, 'absent', id='absent'),
        pytest.param({'over': ['g', 'h'], 'missing': 'refused'}, 'refused', id='refused'),
    ],
)
def test_a_dimension_with_members_says_whether_every_combination_is_listed(declared, read):
    table = to_spec(varied(SMALL_MODEL, **{'dimensions.pair': declared})).program.dimension_tables['pair']
    assert table.flat is not None and table.flat.missing == read
    assert table.missing == 'refused', 'a label of the dimension is a row of its own table'


#: One dimension every construct below reads the order of, and a breakpoint
#: dimension for the two formulations; neither declares its order.
UNORDERED = raw_of("""
dimensions: { t: { dtype: int }, bp: { dtype: int } }
parameters: { on: { dims: [t], dtype: bool }, bp_x: { dims: [bp] }, bp_y: { dims: [bp] } }
variables:
  x: { dims: [t], bounds: { lower: 0, upper: 1 } }
  y: { dims: [t], bounds: { lower: 0, upper: 1 } }
  z: { dims: [bp], bounds: { lower: 0, upper: 1 } }
""")

_READS_ORDER = [
    pytest.param(
        {'constraints.c': {'dims': ['t'], 'expression': 'x <= shift(x, along=t, offset=1, edge=0)'}}, 't', id='shift'
    ),
    pytest.param(
        {'constraints.c': {'dims': ['t'], 'expression': 'x <= sum_back(y, along=t, window=2)'}}, 't', id='sum_back'
    ),
    pytest.param(
        {'constraints.c': {'dims': ['t'], 'where': 'shift(on, along=t, offset=1)', 'expression': 'x <= 0'}},
        't',
        id='a-where-shift',
    ),
    pytest.param(
        {'constraints.c': {'dims': ['t'], 'where': 'position(t) == 0', 'expression': 'x <= 0'}}, 't', id='position'
    ),
    pytest.param({'conditions.first': 'position(t) == 0'}, 't', id='a-mask-condition'),
    pytest.param(
        {
            'conditions.lit': 'on',
            'constraints.c': {'dims': ['t'], 'where': 'shift(lit, along=t, offset=1)', 'expression': 'x <= 0'},
        },
        't',
        id='a-shifted-mask',
    ),
    pytest.param(
        {'piecewise.curve': {'along': 'bp', 'dims': ['t'], 'links': {'x': ['x', 'bp_x'], 'y': ['y', 'bp_y']}}},
        'bp',
        id='a-piecewise-curve',
    ),
    pytest.param({'sos.s': {'variable': 'z', 'along': 'bp', 'type': 2}}, 'bp', id='a-type-2-set'),
]


#: `t` and `bp` as aliases, so their order is that of the dimension each aliases.
_ALIASED_ORDER = {'t': 'time', 'bp': 'point'}


@pytest.mark.parametrize('aliased', [pytest.param(False, id='declared'), pytest.param(True, id='an-alias')])
@pytest.mark.parametrize(('patch', 'dimension'), _READS_ORDER)
def test_a_construct_that_reads_order_along_an_unordered_dimension_is_refused(patch, dimension, aliased):
    aliases = {alias: {'alias': target} for alias, target in _ALIASED_ORDER.items()}
    targets = {target: {'dtype': 'int'} for target in _ALIASED_ORDER.values()}
    model = varied(UNORDERED, dimensions={**aliases, **targets}) if aliased else UNORDERED
    owner = _ALIASED_ORDER[dimension] if aliased else dimension
    named = f"'{dimension}', an alias of '{owner}'" if aliased else f"'{dimension}'"
    message = refusal_of(model, **patch)
    assert f'reads the order of {named}, which is not declared ordered' in message, message
    assert f"'{owner}: {{ordered: true}}' under dimensions:" in message, 'the refusal names the rewrite'


def _exclusive(where: str, expression: str) -> dict[str, Any]:
    return varied(
        TWO_SETS,
        **{'constraints.exclusive': {'dims': ['unit', 'port', 'period'], 'where': where, 'expression': expression}},
    )


def test_a_spread_in_a_divisor_is_told_to_test_its_set_not_to_fill():
    with pytest.raises(LanguageError) as caught:
        to_spec(
            _exclusive(
                'connection[port, unit] OR assignment[period, unit]', 'z / at(cost, by=connection[port, unit]) <= 1'
            )
        )
    message = str(caught.value)
    assert "Test 'connection[port, unit]' in every branch." in message, message
    assert 'missing=0' not in message, 'a divisor filled with 0 is refused'


@pytest.mark.parametrize(
    'text',
    [
        pytest.param('p * c', id='a-parameter-coefficient'),
        pytest.param('c * k * p', id='two-coefficients'),
        pytest.param('p / c', id='a-parameter-divisor'),
        pytest.param('c ** 2', id='a-power-over-parameters'),
        pytest.param('k ** c', id='a-parameter-exponent'),
        pytest.param('sum(p * c, over=g)', id='a-reduction-of-affine-terms'),
        pytest.param('p + q', id='a-sum-of-variables'),
        pytest.param('p * (c + 1) ** 2', id='a-sum-as-a-base'),
        pytest.param('p * k ** (c + 1)', id='a-sum-as-an-exponent'),
        pytest.param('p / (c + 1)', id='a-divisor-that-adds'),
        pytest.param('p / sum(c + k, over=g)', id='an-addition-under-a-reduction-divisor'),
    ],
)
def test_an_affine_expression_passes_everywhere(text):
    check_expression(small_expression(text), 'test', ceiling=1)


@pytest.mark.parametrize(
    ('text', 'fragment'),
    [
        pytest.param('p * q', 'which is degree 2', id='a-product-of-two-variables'),
        pytest.param('p * (c * q)', 'which is degree 2', id='a-variable-under-each-factor'),
        pytest.param('p ** 2', '`**` has a variable in its base or exponent', id='a-variable-base'),
        pytest.param('k ** p', '`**` has a variable in its base or exponent', id='a-variable-exponent'),
        pytest.param('p / q', 'the divisor contains variables', id='a-variable-divisor'),
    ],
)
def test_the_affine_ceiling_refuses_and_names_the_rewrite(text, fragment):
    with pytest.raises(LanguageError, match=r'^test: ') as exc:
        check_expression(small_expression(text), 'test', ceiling=1)
    assert fragment in str(exc.value)


@pytest.mark.parametrize(
    ('text', 'fragment'),
    [
        pytest.param('p * q * p', 'this product is degree 3', id='a-cubic'),
        pytest.param('(p * q) * (p * q)', 'this product is degree 4', id='a-quartic'),
        pytest.param('sum(p, over=g) * sum(q, over=g)', 'outer product', id='two-reductions'),
        pytest.param('sum(p, over=g, by=g[h]) * sum(q, over=g)', 'outer product', id='a-grouped-sum-is-a-reduction'),
        pytest.param('(p + q) * (p + q)', 'outer product', id='two-sums-of-variables'),
        pytest.param('sum_back(p, along=g, window=1) * (p - q)', 'outer product', id='a-window-against-a-difference'),
    ],
)
def test_degree_two_is_one_term_against_one_term_and_no_more(text, fragment):
    with pytest.raises(LanguageError) as exc:
        check_expression(small_expression(text), 'test', ceiling=2)
    assert fragment in str(exc.value)


@pytest.mark.parametrize(
    ('context', 'opening'),
    [
        pytest.param("Constraint 'k'", r"^Constraint 'k': both factors", id='a-context-prefixes-the-sentence'),
        pytest.param('', r'^both factors', id='an-empty-one-leaves-it-bare'),
    ],
)
def test_the_context_starts_the_sentence_and_an_empty_one_leaves_it_bare(context, opening):
    with pytest.raises(LanguageError, match=opening):
        check_binary(small_expression('p * q'), context, ceiling=1)


@pytest.mark.parametrize(
    ('expression', 'text'),
    [
        pytest.param('p - c * p', 'p - (c * p)', id='a-difference'),
        pytest.param('-p / 2', '(-p) / 2', id='a-sign'),
        pytest.param('sum(p, over=g, by=g[h])', 'sum(p, over=[g], by=g[h])', id='a-sum-through-a-mapping'),
        pytest.param('at(r, by=g[h])', 'at(r, by=g[h])', id='a-lookup'),
        pytest.param('at(r, by=g[h], missing=0)', 'at(r, by=g[h], missing=0)', id='a-filled-lookup'),
        pytest.param(
            "shift(p, along=g, offset=1, edge='wrap', within=g[h])",
            "shift(p, along=g, offset=1, edge='wrap', within=g[h])",
            id='a-shift-within-a-group',
        ),
        pytest.param('shift(p, along=g, offset=2, edge=0)', 'shift(p, along=g, offset=2, edge=0)', id='a-filled-edge'),
        pytest.param('sum_back(p, along=g, window=3)', 'sum_back(p, along=g, window=3)', id='a-window'),
    ],
)
def test_an_operand_is_spelled_as_a_file_writes_it(expression: str, text: str):
    model: dict[str, Any] = varied(SMALL_MODEL, **{'expressions.e': expression})
    assert spelled(to_spec(model).program.expressions['e'].expression) == text


#: ``h`` is the target of ``lk`` and nothing else reaches it; ``g`` is an axis.
TARGET_ONLY = varied(
    SMALL_MODEL, variables={'p': {'dims': ['g']}}, objective={'sense': 'minimize', 'expression': 'sum(p * c)'}
)

#: The same with the mapping gone, so nothing reaches ``h`` at all.
UNREACHED = varied(TARGET_ONLY, mappings={})


def test_a_dimension_nothing_reaches_is_named():
    (note,) = advice(UNREACHED)
    assert (note.kind, note.subject) == ('never-an-axis', 'h')
    assert str(note) == (
        "dimension 'h' is never used: nothing is indexed by it, nothing sums into it, and no mapping is declared "
        'under it or names it as its dim:. Remove it, or keep it if the entries that use it are still to be written.'
    )


#: A model with one note of each kind: nothing reaches `h`, and `p` is driven
#: down by the objective with an open lower bound and no constraint on it.
BOTH_KINDS = varied(UNREACHED, **{'objective.expression': 'sum(p)', 'variables.p.bounds': {'lower': None}})


#: A spec whose only note is the third kind: `flow` is a column this file
#: reads and whatever it is layered onto builds. `p` is bounded on both sides
#: and every dimension is indexed, so neither other pass has anything to say.
READS_A_COLUMN = {
    'dimensions': {'g': {'dtype': 'str'}},
    'given': {'variables': {'flow': {'dims': ['g']}}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}}},
    'constraints': {'tie': {'dims': ['g'], 'expression': 'p == flow'}},
}


def test_a_column_read_and_not_built_is_in_the_advice():
    (note,) = advice(READS_A_COLUMN)
    assert (note.kind, note.subject) == ('given', 'flow')
    assert 'layered onto provides it' in str(note), 'the note says whose job the column is'
    assert 'merge()' in str(note), 'and names the verb that folds the reading away where a sibling builds it'


def test_every_kind_a_consumer_can_pin_against_is_produced_here():
    kinds = {note.kind for note in (*advice(BOTH_KINDS), *advice(READS_A_COLUMN))}
    assert kinds == set(get_args(AdviceKind)), 'every kind a consumer can pin against is one these fixtures produce'


def _written(model: dict, tmp_path: Path) -> Path:
    """The model as a file on disk — JSON is YAML."""
    path = tmp_path / 'model.yaml'
    path.write_text(json.dumps(model))
    return path


@pytest.mark.parametrize(
    'form',
    [
        pytest.param(_written, id='a-path'),
        pytest.param(lambda model, _: model, id='a-mapping'),
        pytest.param(lambda model, _: to_spec(model), id='a-spec'),
        pytest.param(lambda model, _: to_spec(model).program, id='a-program'),
    ],
)
def test_the_answer_does_not_turn_on_which_state_it_is_asked_of(form, tmp_path):
    """A `Program` was advised of one kind and every other input of two (#210), with no signal that a rule had been skipped."""
    assert [(n.kind, n.subject) for n in advice(form(BOTH_KINDS, tmp_path))] == [
        ('never-an-axis', 'h'),
        ('unbounded', 'p'),
    ], 'one model, one answer, whichever of the four the caller happens to hold'


@pytest.mark.parametrize('example', ['piecewise', 'piecewise_lp', 'piecewise_ragged', 'sos'])
def test_every_formulation_gets_the_answer_its_expansion_gets(example):
    raw = varied(raw_of(EXAMPLES / f'{example}.yaml'), constraints={}, **{'objective.sense': 'maximize'})
    assert [(n.kind, n.subject) for n in advice(varied(raw, piecewise={}))] == [('unbounded', 'op_cost')], (
        'without its curve nothing holds op_cost, so the answer below turns on reading the curve'
    )
    spec = to_spec(raw)
    as_written = [(n.kind, n.subject) for n in advice(spec)]
    assert as_written == [(n.kind, n.subject) for n in advice(spec.expand())] == [], (
        'one model, one answer, entry or rows'
    )


MINIMIZED = varied(
    SMALL_MODEL,
    variables={'v': {'dims': ['g']}, 'w': {'dims': ['g']}},
    objective={'sense': 'minimize', 'expression': 'sum(v, over=g)'},
)


def _advice(**patch):
    return unbounded_notes(spec_of(MINIMIZED, **patch).program)


def _notes(**patch) -> list[str]:
    return [str(a) for a in _advice(**patch)]


@pytest.mark.parametrize(
    ('objective', 'side'),
    [
        pytest.param('sum(two * v, over=g)', 'lower', id='a-named-positive-coefficient-keeps-the-sign'),
        pytest.param('sum(neg * v, over=g)', 'upper', id='a-named-negative-coefficient-flips-it'),
        pytest.param('sum(v / two, over=g)', 'lower', id='a-named-divisor-keeps-it'),
    ],
)
def test_a_named_constant_coefficient_carries_its_sign(objective, side):
    notes = _notes(
        **{
            'objective.expression': objective,
            'expressions.two': {'expression': '2'},
            'expressions.neg': {'expression': '-3'},
        }
    )
    assert len(notes) == 1, 'one variable is unbounded, so one note'
    assert f'bounds.{side}' in notes[0], 'the note names the side the objective improves toward'


#: One objective per built-in, each driving a free variable through that
#: operator and nothing else. Keyed by name rather than listed, so a fifth
#: built-in arrives with a case of its own.
THROUGH_EACH_OPERATOR = {
    'sum': {'objective.expression': 'sum(v, over=g)'},
    'shift': {'objective.expression': 'sum(shift(v, along=g, offset=1), over=g)'},
    'sum_back': {'objective.expression': 'sum(sum_back(v, along=g, window=2), over=g)'},
    'at': {'variables.u': {'dims': ['h']}, 'objective.expression': 'sum(at(u, by=g[h]), over=g)'},
}

#: `dual` is refused in any objective, and boundedness walks the objective —
#: so its `Dual` leaf never reaches `_walk`, and carries no variable to hand a
#: sign to in any case. Exempt, not a missing case.
REPORTED_ONLY = {'dual'}


@pytest.mark.parametrize('builtin', sorted(BUILTIN_NAMES - REPORTED_ONLY))
def test_every_operator_hands_its_sign_to_its_operand(builtin):
    assert builtin in THROUGH_EACH_OPERATOR, (
        f"the built-in '{builtin}' has no case here. Add the objective that drives a free variable "
        f'through it — or, if it does not hand its sign to its operand, split the shape-node arm of `_record_signs`.'
    )
    notes = _notes(**THROUGH_EACH_OPERATOR[builtin])
    assert len(notes) == 1, 'one variable is driven and unopposed, so one note'
    assert 'bounds.lower' in notes[0], 'a minimize objective over a +v term runs down, through the operator too'


def test_every_unopposed_variable_is_named():
    advice = _advice(**{'objective.expression': 'sum(v + w, over=g)'})
    assert [(a.kind, a.subject) for a in advice] == [('unbounded', 'v'), ('unbounded', 'w')], (
        'one piece of advice per variable, in objective order'
    )


def test_the_note_names_the_rewrite():
    (note,) = _notes()
    assert 'Give it a finite bounds.lower, or the constraint that was meant to define it.' in note


FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'every_program_node.yaml'

BASE = raw_of("""
dimensions:
  h: { dtype: int, ordered: true }
  u: { dtype: str, ordered: true }
  zone: { dtype: str }
  day: { dtype: int }
mappings: { u: { zone: { dim: zone } }, h: { day: { dim: day } } }
parameters: { cost: { dims: [u] }, budget: { dims: [] }, width: { dims: [u], dtype: int }, cap: { dims: [zone] } }
variables: { p: { dims: [h, u], bounds: { lower: 0 } } }
objective: { sense: minimize, expression: sum(p * cost) }
""")


def _verdict(dimension: str = 'h', **patch: Any):
    return to_spec({**BASE, **patch}).program.separability[dimension]


def _rows(expression: str, *, dims: list[str] | None = None, **fields: Any) -> dict[str, Any]:
    return {'constraints': {'k': {'dims': dims or ['h', 'u'], 'expression': expression, **fields}}}


@pytest.mark.parametrize(
    ('patch', 'fragment'),
    [
        pytest.param(_rows('sum(p, over=h) <= budget', dims=['u']), 'sums over h', id='a-budget-over-the-horizon'),
        pytest.param(_rows("p >= shift(p, along=h, offset=1, edge='wrap')"), 'wraps around h', id='a-cyclic-shift'),
    ],
)
def test_a_model_the_axis_ties_together_names_what_ties_it(patch, fragment):
    verdict = _verdict(**patch)
    assert not verdict.windowable, 'this shape does not survive being cut into windows'
    assert fragment in verdict.coupled["constraint 'k'"], 'the report names the construct, not just the entry'
    assert not verdict.undecided and not verdict.restarts, 'a coupling is not something data or a driver resolves'


def test_resolving_keeps_the_static_reach_and_what_a_mapping_decides():
    verdict = _verdict(
        constraints={
            'fixed': {'dims': ['h', 'u'], 'expression': 'p >= shift(p, along=h, offset=-2, edge=0)'},
            'named': {'dims': ['h', 'u'], 'expression': 'p >= shift(p, along=h, offset=width, edge=0)'},
            'grouped': {'dims': ['h', 'u'], 'expression': 'p >= shift(p, along=h, offset=1, within=h[day], edge=0)'},
        }
    ).resolved({'width': -1})
    assert verdict.ahead == 2, 'a folded value never narrows what the model reads on its own'
    assert verdict.undecided == (Reach("constraint 'grouped'", 'h[day]', 'partition'),), (
        'a reach a mapping decides is not a value and stays undecided'
    )
    assert not verdict.windowable, 'so the axis is still not windowable'


def test_resolving_a_name_nothing_waits_on_is_refused():
    with pytest.raises(KeyError, match="'depth' is not a parameter that an undecided reach along 'h' waits on"):
        _verdict(**_rows('p >= shift(p, along=h, offset=width, edge=0)')).resolved({'depth': 0})


def test_a_sum_over_a_lookup_is_a_sum_and_a_lookup_not_a_grouping():
    variables = {**BASE['variables'], 'q': {'dims': ['h', 'zone'], 'bounds': {'lower': 0}}}
    rows = _rows('sum(at(q, by=u[zone]), over=u) <= budget', dims=['h'])
    program = to_spec({**BASE, 'variables': variables, **rows}).program
    assert list(program.separability['u'].coupled.values()) == [
        'sums over u (use sum_back(window=n) for a rolling sum)'
    ], 'the sum over u is a plain sum, reported as one'
    assert program.separability['zone'].undecided == (Reach("constraint 'k'", 'u[zone]', 'coordinate'),), (
        'the lookup under it still reads zone at a coordinate the mapping chooses'
    )


def test_a_coupling_names_the_change_that_would_lift_it():
    coupled = _verdict(**_rows('sum(p, over=h) <= budget', dims=['u'])).coupled["constraint 'k'"]
    assert 'sum_back(window=n)' in coupled, 'a horizon total becomes a rolling one'
    wrapped = _verdict(**_rows("p >= shift(p, along=h, offset=1, edge='wrap')")).coupled["constraint 'k'"]
    assert 'position(h) == 0' in wrapped, 'a wrap becomes an opening-state seed'


def test_a_mask_counting_a_position_is_reported_and_not_refused():
    verdict = _verdict(**_rows('p >= 0', where='position(h) == 0'))
    assert verdict.windowable, 'a seed is a modelling intent, not a coupling'
    assert verdict.restarts == {"constraint 'k'": 'counts a position along h'}, 'the report names the entry'


def test_a_grouping_that_sums_the_axis_away_couples_it():
    program = to_spec(
        {**BASE, 'constraints': {'z': {'dims': ['h', 'zone'], 'expression': 'sum(p, over=u, by=u[zone]) <= cap'}}}
    ).program
    verdict = program.separability['u']
    assert not verdict.windowable, 'the grouping sums u away, so a window of u is a different sum'
    assert verdict.coupled == {
        "constraint 'z'": 'groups u into zone (window that dimension instead, or cut only at the group edges)'
    }, 'the sum over the join is the grouping, reported once'
    assert not verdict.undecided, 'the join under the sum is not also a lookup waiting on the mapping'


def test_every_declared_axis_has_a_verdict_and_nothing_else_does():
    program = to_spec({**BASE, **_rows('p >= 0')}).program
    assert sorted(program.separability) == sorted(program.dimensions), 'every declared axis is answered for'
    assert program.separability['zone'].windowable, 'an axis no construct mentions is trivially windowable'
    with pytest.raises(KeyError):
        program.separability['hh']


@pytest.mark.parametrize('dimension', ['t', 'g', 'zone'])
def test_every_node_a_program_can_carry_gets_a_verdict_without_raising(dimension):
    verdict = to_spec(FIXTURE).program.separability[dimension]
    assert isinstance(verdict.ahead, int), 'a verdict comes back for every axis of the widest model there is'


def test_a_reduction_over_several_axes_couples_every_one_of_them():
    program = to_spec({**BASE, 'constraints': {'all': {'dims': [], 'expression': 'sum(p) <= budget'}}}).program
    assert not program.separability['h'].windowable, 'the reduction sums h away'
    assert not program.separability['u'].windowable, 'and u, in the same node'


#: A model with a border along `h`, and none along `u`. `built` is a column
#: every window of `h` reads, `cap` is a row one coordinate of `h` holds on its
#: own, `budget` is a row the horizon ties together, and `peak` is a row the
#: horizon does not index at all.
BORDER = raw_of("""
variables: { p: { dims: [h, u], bounds: { lower: 0 } }, built: { dims: [u], bounds: { lower: 0 } } }
constraints:
  cap: { dims: [h, u], expression: p <= built }
  budget: { dims: [u], expression: "sum(p, over=h) <= built" }
  peak: { dims: [u], expression: built <= budget }
""")


def test_the_border_of_a_block_form_is_what_no_one_block_holds():
    verdict = _verdict(**BORDER)
    assert verdict.linking_rows == ('budget', 'peak'), (
        'a row the axis ties together and a row it does not index, in file order, and no third'
    )
    assert verdict.linking_columns == ('built',), 'the one column every block reads, p being a column per block'
    along_u = _verdict('u', **BORDER)
    assert along_u.linking_rows == (), "cut along u instead, every row is one block's own"
    assert along_u.linking_columns == (), 'and every column is, so that cut needs no border at all'


@pytest.mark.parametrize(
    ('patch', 'label'),
    [
        pytest.param(
            {
                'objective': {'sense': 'minimize', 'expression': "sum(shift(p, along=h, offset=1, edge='wrap'))"},
                **_rows('p >= 0'),
            },
            'the objective',
            id='an-objective-that-wraps-around-the-axis',
        ),
        pytest.param(
            {
                'sos': {'s': {'variable': 'p', 'along': 'h', 'type': 1}},
                'variables': {'p': {'dims': ['h', 'u'], 'bounds': {'lower': 0, 'upper': 10}}},
                **_rows('p >= 0'),
            },
            "set 's'",
            id='a-set-the-axis-runs-through',
        ),
    ],
)
def test_a_coupling_carried_by_an_entry_that_builds_no_row_stays_off_the_border(patch, label):
    verdict = _verdict(**patch)
    assert label in verdict.coupled, 'the coupling is reported against the entry that carries it'
    assert verdict.linking_rows == (), 'and the one constraint here is pointwise, so the border holds no row'
