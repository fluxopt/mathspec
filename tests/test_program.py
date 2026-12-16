# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""The program a spec lowers to, as `docs/reference/reading.md` reads it."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, get_args

import pytest

from mathspec import to_spec
from mathspec._exclusivity import overlapping
from mathspec._grammar import parse
from mathspec._resolution import Namespace
from mathspec.errors import LanguageError
from mathspec.program import (
    Add,
    And,
    Assumption,
    Axis,
    BooleanLiteral,
    Cases,
    Column,
    Constant,
    CountComparison,
    Dimension,
    DimensionComparison,
    DimensionTable,
    Divide,
    Dual,
    Expression,
    ExpressionComparison,
    Footprint,
    Join,
    JoinColumns,
    JoinedCondition,
    Mask,
    Multiply,
    Not,
    Or,
    ParameterComparison,
    ParameterDefined,
    ParameterReference,
    Partition,
    Power,
    Program,
    QuadraticPosition,
    Reach,
    Region,
    Sum,
    Translate,
    VariableReference,
    WindowSum,
    assumption_message,
    children,
    condition_children,
    parameters_of,
    walk,
    walk_regions,
)
from mathspec.spec import Spec
from tests.fixtures import (
    DISPATCH_MODEL,
    EXAMPLES,
    SMALL_MODEL,
    expanded,
    expression_of,
    raw_of,
    spec_of,
    varied,
    where_of,
)

DISPATCH_YAML = EXAMPLES / 'dispatch.yaml'


CAPACITY_POSITIVE = ParameterComparison('capacity', '>', 0.0, ('generator',))
"""The mask `examples/dispatch.yaml` puts on `dispatch`, as the plan carries it."""


TINY = {
    'dimensions': {'g': {'ordered': True}},
    'parameters': {'cost': {'dims': ['g']}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}}},
    'constraints': {'c': {'dims': [], 'expression': 'sum(p, over=g) >= 1'}},
}
"""One dimension, one parameter, one bounded variable and a scalar constraint:
the smallest model that loads, for a claim about the plan's record rather
than about the math in it. A test adds what it judges with :func:`varied`."""


SHAPES_MODEL = varied(
    SMALL_MODEL,
    **{'dimensions.z': {'dtype': 'str'}, 'mappings.g.z': {'dim': 'z'}, 'parameters.lead': {'dims': [], 'dtype': 'int'}},
)
"""`fixtures.SMALL_MODEL` plus a second mapping and an integer
offset. Which node a construct becomes is mostly a claim about the dim it
joins on and the dim it groups by, and stating that needs a third dimension
and two mappings of one of them."""


def resolved(text: str, spec: Spec) -> Expression:
    """Parse, expand and resolve — the program tree an entry holds."""
    return expression_of(text, Namespace(spec), 't')


@pytest.fixture
def dispatch_spec() -> Spec:
    return spec_of(DISPATCH_YAML)


@pytest.fixture
def dispatch_program(dispatch_spec) -> Program:
    return dispatch_spec.program


FLAG = ParameterDefined('flag', ('generator',))


def _partition_of(row):
    """The one partition a constraint row's expression carries."""
    nodes = [*walk(row.lhs), *walk(row.rhs)]
    [partition] = [node.partition for node in nodes if isinstance(node, Translate | WindowSum)]
    return partition


OUTER = Mask(ParameterDefined('committable', ('g',)))


INNER = Mask(ParameterDefined('flag', ('g',)))


X, P, ZERO, Q = (
    VariableReference('x', dims=('g',)),
    VariableReference('p', dims=('g',)),
    Constant(0.0, dims=()),
    ParameterReference('q', dims=('g',)),
)


NESTED = Add(
    X,
    Cases(
        (Region(OUTER, Cases((Region(INNER, P), Region(~INNER, ZERO)), dims=('g',))), Region(~OUTER, Q)), dims=('g',)
    ),
    dims=('g',),
)


def _footprint_of(constraint: str, objective: str) -> Footprint:
    return to_spec(
        varied(
            TINY,
            constraints={'k': {'dims': ['g'], 'expression': constraint}},
            objective={'sense': 'minimize', 'expression': objective},
        )
    ).program.footprint


CASED = raw_of("""
dimensions: { t: { dtype: int, ordered: true }, g: { dtype: str, ordered: true } }
parameters: { committable: { dims: [g], dtype: bool }, initial: { dims: [g] } }
variables: { status: { dims: [t, g], domain: binary } }
expressions:
  previous:
    dims: [t, g]
    cases:
      always_on: { when: not committable, expression: 1 }
      boundary: { when: committable and position(t) == 0, expression: initial }
    otherwise: "shift(status, along=t, offset=1)"
constraints: { no_restart: { dims: [t, g], expression: status - previous <= 1 } }
""")


def _cases_in(program: Program) -> Cases:
    """The one cased node the fixture's constraint carries."""
    sides = [side for c in program.constraints.values() for side in (c.lhs, c.rhs)]
    found = [n for n in walk(*sides) if isinstance(n, Cases)]
    assert len(found) == 1, 'the fixture has exactly one cased expression, inlined where it is named'
    return found[0]


FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'every_program_node.yaml'


def _expressions(program: Program) -> list[Expression]:
    """Every tree a program hangs on to, wherever it hangs it."""
    trees = [side for c in program.constraints.values() for side in (c.lhs, c.rhs)]
    trees += [bound for v in program.variables.values() for bound in (v.lower, v.upper)]
    trees += [e.expression for e in program.expressions.values()]
    if program.objective is not None:
        trees.append(program.objective.expression)
    return trees


@pytest.fixture(scope='module')
def kinds() -> tuple[set[str], set[str]]:
    """The node classes the fixture lowers to, and the ones `Expression` declares."""
    program = to_spec(FIXTURE).program
    reached = {type(node).__name__ for node in walk(*_expressions(program))}
    declared = {node.__name__ for node in get_args(Expression)}
    return reached, declared


UNIT_HOURS = raw_of("""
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
    return to_spec({**UNIT_HOURS, **patch}).program.separability[dimension]


def _rows(expression: str, *, dims: list[str] | None = None, **fields: Any) -> dict[str, Any]:
    return {'constraints': {'k': {'dims': dims or ['h', 'u'], 'expression': expression, **fields}}}


BORDER = raw_of("""
variables: { p: { dims: [h, u], bounds: { lower: 0 } }, built: { dims: [u], bounds: { lower: 0 } } }
constraints:
  cap: { dims: [h, u], expression: p <= built }
  budget: { dims: [u], expression: "sum(p, over=h) <= built" }
  peak: { dims: [u], expression: built <= budget }
""")
"""A model with a border along `h`, and none along `u`. `built` is a column
every window of `h` reads, `cap` is a row one coordinate of `h` holds on its
own, `budget` is a row the horizon ties together, and `peak` is a row the
horizon does not index at all."""


G = DimensionTable((('g', 'g'), ('h', 'h'), ('z', 'z')), ('g',))
"""The dimension table of `g` in `SHAPES_MODEL`, and `g[h]` as `sum` joins it: joined on the key, grouped by the mapping."""

G_JOIN = JoinColumns('g', G, ('g',), ('h',))


@pytest.fixture
def shapes_spec() -> Spec:
    return spec_of(SHAPES_MODEL)


def test_program_structure(dispatch_program):
    assert list(dispatch_program.parameters) == ['capacity', 'cost', 'load'], 'keyed by name, sorted by name'
    ((vname, v),) = dispatch_program.variables.items()
    assert vname == 'dispatch'
    assert v.dims == ('generator', 'snapshot'), 'the frame is the dims, sorted by name'
    assert v.where == Mask(CAPACITY_POSITIVE)
    assert v.upper == ParameterReference('capacity', dims=('generator',))

    ((cname, c),) = dispatch_program.constraints.items()
    assert cname == 'power_balance'
    assert c.dims == ('snapshot',), 'the frame is the dims, in the order the file wrote it'
    assert c.lhs == Sum(
        VariableReference('dispatch', dims=('generator', 'snapshot')), (Axis('generator'),), dims=('snapshot',)
    )
    assert c.sense == '==', "the comparison crosses as the file's own operator, untranslated"
    assert c.rhs == ParameterReference('load', dims=('snapshot',))

    assert dispatch_program.objective.sense == 'minimize', "the program carries the language's spelling, untranslated"
    assert dispatch_program.objective.expression == Sum(
        Multiply(
            VariableReference('dispatch', dims=('generator', 'snapshot')),
            ParameterReference('cost', dims=('generator',)),
            dims=('generator', 'snapshot'),
        ),
        (Axis('generator'), Axis('snapshot')),
        dims=(),
    ), 'the objective carries the sum the file wrote, over the dims it named none of'


@pytest.mark.parametrize(
    ('where', 'expected'),
    [
        pytest.param(None, None, id='no-where-at-all'),
        pytest.param('True', None, id='True-is-no-mask'),
        pytest.param('capacity', ParameterDefined('capacity', ('generator',)), id='a-bare-parameter-name'),
        pytest.param(
            'snapshot > 5',
            DimensionComparison('snapshot', '>', 5),
            id='a-dimension-coordinate-compares-like-a-parameter',
        ),
        pytest.param(
            'capacity > 0 AND NOT load == 0',
            And(CAPACITY_POSITIVE, Not(ParameterComparison('load', '==', 0.0, ('snapshot',)))),
            id='a-compound-where-keeps-its-connectives',
        ),
        pytest.param('False', BooleanLiteral(False), id='the-empty-entry-keeps-its-own-spelling'),
        pytest.param('capacity > 0 AND True', CAPACITY_POSITIVE, id='and-true-is-the-other-side'),
        pytest.param('capacity > 0 OR False', CAPACITY_POSITIVE, id='or-false-is-the-other-side'),
        pytest.param('capacity > 0 OR True', None, id='or-true-is-no-mask-at-all'),
        pytest.param('capacity > 0 AND False', BooleanLiteral(False), id='and-false-is-the-empty-entry'),
        pytest.param('NOT True', BooleanLiteral(False), id='not-true-is-false'),
        pytest.param('NOT False', None, id='not-false-is-no-mask'),
        pytest.param('NOT (capacity > 0 AND False)', None, id='a-branch-folded-away-folds-the-one-above-it'),
        pytest.param(
            'NOT (NOT capacity)',
            ParameterDefined('capacity', ('generator',)),
            id='a-double-negation-cancels-on-the-load-path',
        ),
        pytest.param(
            '(capacity > 0 OR True) AND load',
            ParameterDefined('load', ('snapshot',)),
            id='an-absorbed-side-takes-its-own-branch-with-it',
        ),
    ],
)
def test_a_where_is_one_resolved_condition_with_every_literal_folded(dispatch_spec, where, expected):
    mask = where_of(where, Namespace(dispatch_spec), 't')
    assert (mask.root if mask is not None else None) == expected, (
        'the Mask carries exactly the resolved condition, folded at resolution however the file spelled it'
    )


def test_an_unknown_where_name_is_an_error_at_lowering_too(dispatch_spec):
    with pytest.raises(LanguageError, match="'no_such_param' not found"):
        where_of('no_such_param', Namespace(dispatch_spec), 't')


@pytest.mark.parametrize(
    ('variable', 'where', 'dims', 'conjuncts', 'atoms'),
    [
        pytest.param(
            'q',
            "g[h] == 'east' and position(h) == 0",
            {'g', 'h'},
            2,
            2,
            id='a-mapping-is-read-at-its-subject-and-a-position-at-its-own-dim',
        ),
        pytest.param('p', 'k > 0', set(), 1, 1, id='a-scalar-parameter-is-read-at-no-coordinate'),
        pytest.param('p', 'flag and (c > 0 or k > 0)', {'g'}, 2, 3, id='atoms-cross-the-or-that-conjuncts-stop-at'),
    ],
)
def test_a_lowered_mask_answers_its_dims_conjuncts_and_atoms(variable, where, dims, conjuncts, atoms):
    mask = to_spec(varied(SMALL_MODEL, **{f'variables.{variable}.where': where})).program.variables[variable].where

    assert mask.dims == tuple(sorted(dims))
    assert len(mask.conjuncts) == conjuncts, 'an OR is one conjunct, a leaf is one conjunct'
    assert len(mask.atoms) == atoms, 'the leaves of every arm, connectives removed'


@pytest.mark.parametrize(
    ('where', 'under'),
    [
        pytest.param(Not(CAPACITY_POSITIVE), (CAPACITY_POSITIVE,), id='a-not-carries-its-operand'),
        pytest.param(And(CAPACITY_POSITIVE, FLAG), (CAPACITY_POSITIVE, FLAG), id='an-and-carries-both-sides'),
        pytest.param(Or(CAPACITY_POSITIVE, FLAG), (CAPACITY_POSITIVE, FLAG), id='an-or-carries-both-sides'),
        pytest.param(CAPACITY_POSITIVE, (), id='a-leaf-carries-nothing'),
        pytest.param(BooleanLiteral(False), (), id='a-literal-carries-nothing'),
    ],
)
def test_condition_children_is_the_one_walk_under_a_condition(where, under):
    """`condition_children` is to a condition what `children` is to an expression (#401)."""
    assert condition_children(where) == under, (
        'a connective carries its operands, left before right; a leaf carries nothing'
    )


def test_mask_construction_folds_so_a_literal_stands_at_the_root_or_nowhere():
    x = ParameterDefined('committable', ('g',))
    empty, every = Mask(BooleanLiteral(False)), Mask(BooleanLiteral(True))

    assert Mask(Or(BooleanLiteral(True), x)) == every, 'a True side absorbs the OR at the door'
    assert Mask(And(BooleanLiteral(False), x)) == empty, 'a False side dominates the AND at the door'
    assert Mask(Not(BooleanLiteral(True))) == empty, 'NOT over a literal flips at the door'
    assert Mask(Not(Not(x))) == Mask(x), 'a double negation cancels at the door'

    assert ~Mask(x) == Mask(Not(x)), 'a plain condition negated gains one NOT'
    assert ~Mask(Not(x)) == Mask(x), '`not (not x)` cancels rather than stacking, so no consumer evaluates it twice'
    assert ~empty == every, 'the empty mask negated admits every row, with no NOT stacked'
    assert ~every == empty, 'and back again'
    assert empty & Mask(x) == empty, 'a False root dominates the conjunction'
    assert Mask(x) & empty == empty, 'from either side'
    assert every & Mask(x) == Mask(x), 'a True root is the other side'
    assert Mask(x) | empty == Mask(x), 'a False root is the other side of an OR'
    assert Mask(x) | every == every, 'a True root dominates the OR'


def test_a_mask_over_an_unresolved_tree_is_refused_at_construction():
    with pytest.raises(AssertionError, match='reached a condition walk unresolved'):
        Mask(parse('a AND b'))


def test_a_comparison_of_expressions_lowers_to_program_expressions_on_both_sides():
    program = to_spec(
        varied(
            SHAPES_MODEL,
            **{
                'parameters.zc': {'dims': ['z']},
                'variables.p.where': 'c <= 0.5 * k',
                'constraints.w': {
                    'dims': ['g'],
                    'where': 'c <= at(zc, by=g[z]) + sum_back(c, along=g, window=2, within=g[z])',
                    'expression': 'p <= c',
                },
            },
        )
    ).program
    where = program.variables['p'].where
    assert where is not None
    assert where.root == ExpressionComparison(
        ParameterReference('c', dims=('g',)),
        '<=',
        Multiply(Constant(0.5, dims=()), ParameterReference('k', dims=()), dims=()),
        ('g',),
    ), 'the sides are lowered as a constraint side is, and the dims are what either side carries'
    mask = program.constraints['w'].where
    assert mask is not None and isinstance(mask.root, ExpressionComparison)
    assert isinstance(mask.root.right, Add) and isinstance(mask.root.right.left, Join)
    assert mask.names_read == frozenset({'c', 'zc', 'g'}), (
        'the dimension table a lookup and a partition read through is data a tool attaches too'
    )


def test_a_condition_read_through_a_mapping_is_lowered_and_keeps_the_table_in_reach():
    program = to_spec(
        varied(
            SHAPES_MODEL,
            **{
                'parameters.zcap': {'dims': ['z']},
                'constraints.w': {'dims': ['g'], 'where': 'at(zcap <= 0.5 * k, by=g[z])', 'expression': 'p <= c'},
            },
        )
    ).program
    mask = program.constraints['w'].where
    assert mask is not None and isinstance(mask.root, JoinedCondition)
    assert mask.root.operand.root == ExpressionComparison(
        ParameterReference('zcap', dims=('z',)),
        '<=',
        Multiply(Constant(0.5, dims=()), ParameterReference('k', dims=()), dims=()),
        ('z',),
    ), 'the read condition is rebuilt, not handed through with the resolved comparison still in it'
    assert mask.names_read == frozenset({'zcap', 'k', 'g'})
    assert sorted(mask.dims) == ['g'], 'z is read at g[z](g), so the mask is over g alone'


def test_assumptions_carry_the_file_s_entries_and_the_curves_behind_them():
    program = expanded(EXAMPLES / 'piecewise_lp.yaml', 'piecewise').program
    derived = [name for name in program.assumptions if name.startswith('cost_curve_')]

    assert all(isinstance(a, Assumption) for a in program.assumptions.values()), (
        'a method states its conditions in the language the file writes, so one kind stands in the mapping'
    )
    assert derived == [
        'cost_curve_breakpoints',
        'cost_curve_complete',
        'cost_curve_curvature',
        'cost_curve_increasing',
    ], 'an lp curve over a whole axis assumes four things of its breakpoints, sorted by name'


def test_an_assumption_refuses_in_the_words_the_file_wrote():
    reason = 'a shape with no room between its bounds cannot be cut'
    program = to_spec(varied(SHAPES_MODEL, assumptions={'sound': {'holds': 'c <= k', 'description': reason}})).program
    assumption = program.assumptions['sound']

    assert assumption.description == reason, 'the program carries it, so a consumer needs no second read of the file'
    assert assumption_message('sound', assumption) == (
        f"assumption 'sound' does not hold for the data attached to 'c', 'k': {reason}"
    ), 'the sentence trails what the author wrote'


def test_a_cased_side_reads_the_data_its_regions_are_decided_by():
    program = to_spec(
        varied(
            SHAPES_MODEL,
            **{
                'expressions.e': {
                    'dims': ['g'],
                    'cases': {'linked': {'when': "flag AND g[z] == 'north'", 'expression': 'c'}},
                    'otherwise': 'k',
                },
                'variables.p.where': 'e > 0',
            },
        )
    ).program
    where = program.variables['p'].where
    assert where is not None
    assert where.names_read == frozenset({'c', 'k', 'flag', 'g'}), (
        'the flag and the dimension table decide which region applies, so a tool attaches them too'
    )


def test_a_power_resolves_to_a_node_of_its_own(dispatch_spec):
    assert isinstance(resolved('cost ** cost', dispatch_spec), Power), 'a variable-free power has a node of its own'


def test_a_partition_keeps_its_group_when_the_dimension_gains_a_mapping():
    """`within=` is what the call groups by, so an hour that gains a `week` mapping regroups no `shift` through it (#538)."""
    grouping = {}
    for values in (['day'], ['day', 'week']):
        program = to_spec(
            {
                'dimensions': {'hour': {'dtype': 'int', 'ordered': True}, 'day': {}, 'week': {}},
                'mappings': {'hour': {name: {'dim': name} for name in values}},
                'variables': {'p': {'dims': ['hour']}},
                'constraints': {
                    'k': {
                        'dims': ['hour'],
                        'expression': 'p >= shift(p, along=hour, offset=1, edge=0, within=hour[day])',
                    }
                },
            }
        ).program
        grouping[str(values)] = _partition_of(program.constraints['k']).grouped
    assert grouping == {"['day']": ('day',), "['day', 'week']": ('day',)}, (
        'the group is the columns the call named, on both calendars'
    )


def test_a_divisor_under_a_power_is_still_named():
    """`children` had no branch for `Power`, so every walk stopped at it and a divisor written `d ** 2` was reported with no parameter at all (#403)."""
    d, two = ParameterReference('d', dims=()), Constant(2.0, dims=())
    quotient = Divide(VariableReference('x', dims=()), Power(d, two, dims=()), dims=())

    assert children(quotient.divisor) == (d, two), 'the base first, then the exponent'
    assert parameters_of(quotient) == frozenset({'d'}), 'the walk descends through `Power`'


def test_walk_regions_carries_the_regions_a_node_stands_under():
    """Which regions stand above a node decides which rows a piece owes data at, and every consumer recursed for it on its own (#473)."""
    assert list(walk_regions(NESTED)) == [
        (NESTED, ()),
        (X, ()),
        (NESTED.right, ()),
        (NESTED.right.regions[0].value, (OUTER,)),
        (P, (OUTER, INNER)),
        (ZERO, (OUTER, ~INNER)),
        (Q, (~OUTER,)),
    ], (
        'parents first; a node outside any `cases:` carries nothing; a `Cases` carries only the regions '
        'above it; a value under two `cases:` carries both, the outer one first'
    )


def test_the_mappings_of_a_dimension_are_one_table():
    program = to_spec(
        varied(
            TINY,
            dimensions={'g': {}, 'bus': {}, 'season': {}},
            mappings={'g': {'season': {'dim': 'season'}, 'bus': {'dim': 'bus'}}},
        )
    ).program

    assert program.dimension_tables == {
        'g': DimensionTable((('g', 'g'), ('bus', 'bus'), ('season', 'season')), ('g',))
    }, 'one dimension table under the name of the subject, its key column first, the mappings sorted'
    assert program.dimension_tables['g'].values == ('bus', 'season'), 'and it says what its key determines'
    assert program.dimensions['g'] == Dimension(dtype='str'), 'a dimension carries its dtype and no mapping'


def test_the_footprint_says_which_position_a_quadratic_stands_in():
    assert _footprint_of('p <= 1', 'sum(p * p, over=g)').quadratic == {'objective'}, 'a quadratic objective alone'
    assert _footprint_of('p * p <= 1', 'sum(p, over=g)').quadratic == {'constraint'}, 'a quadratic constraint alone'
    assert _footprint_of('p * p <= 1', 'sum(p * p, over=g)').quadratic == {'objective', 'constraint'}, (
        'both positions, each named'
    )
    assert _footprint_of('p <= 1', 'sum(p, over=g)').quadratic == frozenset(), 'affine throughout is the empty set'


def test_a_cased_expression_lowers_to_one_region_per_case():
    cases = _cases_in(to_spec(CASED).program)

    assert len(cases.regions) == 3, 'one region per case, the `otherwise` among them'
    assert [type(r.value).__name__ for r in cases.regions] == ['Constant', 'ParameterReference', 'Translate'], (
        'each region carries its own value, lowered — a number, a parameter and a shift'
    )


def test_a_lowered_spec_still_pickles_and_lowers_to_the_same_program():
    import pickle

    spec = Spec.model_validate(
        {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {'dtype': 'str', 'ordered': True}},
            'parameters': {'load': {'dims': ['t']}, 'cost': {'dims': ['g']}},
            'variables': {'p': {'dims': ['t', 'g'], 'bounds': {'lower': 0}}},
            'constraints': {'balance': {'dims': ['t'], 'expression': 'sum(p, over=g) >= load'}},
            'expressions': {'spend': 'sum(p * cost, over=g)'},
            'objective': {'sense': 'minimize', 'expression': 'sum(spend)'},
        }
    )
    program = spec.program

    copy = pickle.loads(pickle.dumps(spec))
    assert copy.model_dump() == spec.model_dump()
    assert to_spec(copy).program == program, 'the copy lowers to the program the original did'


def test_a_lowered_program_pickles_and_is_the_same_program():
    import pickle

    program = to_spec(
        {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {'dtype': 'str', 'ordered': True}},
            'parameters': {'load': {'dims': ['t']}, 'cost': {'dims': ['g']}},
            'variables': {'p': {'dims': ['t', 'g'], 'bounds': {'lower': 0}}},
            'constraints': {'balance': {'dims': ['t'], 'expression': 'sum(p, over=g) >= load'}},
            'expressions': {'spend': 'sum(p * cost, over=g)'},
            'objective': {'sense': 'minimize', 'expression': 'sum(spend)'},
        }
    ).program
    assert program.separability['t'].ahead == 0 and program.footprint is not None, 'the caches are filled first'

    copy = pickle.loads(pickle.dumps(program))
    assert copy == program
    assert copy.separability == program.separability
    with pytest.raises(TypeError, match='does not support item assignment'):
        copy.variables['q'] = copy.variables['p']


def test_two_groups_of_a_program_merge_with_or_as_they_did_behind_the_proxy():
    program = to_spec(
        {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
            'parameters': {'load': {'dims': ['t']}},
            'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0}}},
            'constraints': {'meet': {'dims': ['t'], 'expression': 'p >= load'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
        }
    ).program
    merged = program.constraints | program.variables
    assert isinstance(merged, dict), 'a merge is a plain dict, as the proxy gave'
    assert list(merged) == ['meet', 'p'], 'both groups, the left one first'
    assert list({'q': None} | program.variables) == ['q', 'p'], 'and a dict on the left merges too'


def test_every_program_node_is_one_some_file_lowers_to(kinds):
    reached, declared = kinds
    assert declared <= reached, (
        f'{FIXTURE.name} lowers to none of {sorted(declared - reached)}. A node no file reaches is '
        f'one whose lowering nobody has run — add an entry using the construct it stands for.'
    )


def test_the_fixture_carries_nothing_the_program_has_no_node_for(kinds):
    reached, declared = kinds
    assert reached <= declared, f'{FIXTURE.name} lowers to {sorted(reached - declared)}, which is not a program node'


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
    variables = {**UNIT_HOURS['variables'], 'q': {'dims': ['h', 'zone'], 'bounds': {'lower': 0}}}
    rows = _rows('sum(at(q, by=u[zone]), over=u) <= budget', dims=['h'])
    program = to_spec({**UNIT_HOURS, 'variables': variables, **rows}).program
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
        {**UNIT_HOURS, 'constraints': {'z': {'dims': ['h', 'zone'], 'expression': 'sum(p, over=u, by=u[zone]) <= cap'}}}
    ).program
    verdict = program.separability['u']
    assert not verdict.windowable, 'the grouping sums u away, so a window of u is a different sum'
    assert verdict.coupled == {
        "constraint 'z'": 'groups u into zone (window that dimension instead, or cut only at the group edges)'
    }, 'the sum over the join is the grouping, reported once'
    assert not verdict.undecided, 'the join under the sum is not also a lookup waiting on the mapping'


def test_every_declared_axis_has_a_verdict_and_nothing_else_does():
    program = to_spec({**UNIT_HOURS, **_rows('p >= 0')}).program
    assert sorted(program.separability) == sorted(program.dimensions), 'every declared axis is answered for'
    assert program.separability['zone'].windowable, 'an axis no construct mentions is trivially windowable'
    with pytest.raises(KeyError):
        program.separability['hh']


@pytest.mark.parametrize('dimension', ['t', 'g', 'zone'])
def test_every_node_a_program_can_carry_gets_a_verdict_without_raising(dimension):
    verdict = to_spec(FIXTURE).program.separability[dimension]
    assert isinstance(verdict.ahead, int), 'a verdict comes back for every axis of the widest model there is'


def test_a_reduction_over_several_axes_couples_every_one_of_them():
    program = to_spec({**UNIT_HOURS, 'constraints': {'all': {'dims': [], 'expression': 'sum(p) <= budget'}}}).program
    assert not program.separability['h'].windowable, 'the reduction sums h away'
    assert not program.separability['u'].windowable, 'and u, in the same node'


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


@pytest.mark.parametrize('sense', [pytest.param('minimize', id='minimize'), pytest.param('maximize', id='maximize')])
def test_the_objective_sense_crosses_untranslated(sense: str):
    """One spelling from the file to the program, in both directions — each sink translates at its own edge."""
    program = to_spec(varied(TINY, objective={'sense': sense, 'expression': 'sum(p * cost, over=g)'})).program
    assert program.objective is not None
    assert program.objective.sense == sense, "the file's own word for the direction, unchanged"


def test_a_file_with_no_objective_lowers_to_no_sense():
    """A feasibility problem has no direction, and nothing downstream invents one."""
    program = to_spec(TINY).program
    assert program.objective is None, 'no objective declared is no objective, not a minimisation of nothing'


def test_a_literal_amount_resolves_to_one_signed_number():
    """`offset=-1` parses as a unary minus over `1`; after resolution it is `-1`, for every reader alike."""
    ns = Namespace(spec_of(DISPATCH_YAML, **{'dimensions.snapshot': {'dtype': 'int', 'ordered': True}}))
    node = expression_of('shift(dispatch, along=snapshot, offset=-1, edge=+0)', ns, 't')
    assert isinstance(node, Translate)
    assert (node.offset, node.fill) == (-1, 0.0)


def test_a_folded_mask_reaches_the_entry_the_shorter_spelling_would_have():
    """The fold is the program's, not a helper's: two files, one entry."""
    written_out = spec_of(DISPATCH_MODEL, **{'variables.p.where': 'p_max > 0 AND True'}).program
    plain = spec_of(DISPATCH_MODEL, **{'variables.p.where': 'p_max > 0'}).program
    assert written_out.variables['p'] == plain.variables['p'], 'the same mask, so the same entry'


def test_a_lowered_mask_cannot_be_rewritten_in_place(dispatch_program):
    """A consumer handed a program could invert the mask another one reads."""
    (v,) = dispatch_program.variables.values()
    assert v.where == Mask(CAPACITY_POSITIVE)

    with pytest.raises(FrozenInstanceError):
        v.where.root.op = '!='
    assert v.where == Mask(CAPACITY_POSITIVE), 'the mask the file wrote, unchanged'
    assert isinstance(hash(v), int), 'a masked entry hashes like an unmasked one'


def test_a_lowered_where_is_a_mask_that_answers_from_its_root(dispatch_program):
    """The `where` a lowering carries is a `Mask`, and its questions are its root's."""
    (v,) = dispatch_program.variables.values()

    assert v.where == Mask(CAPACITY_POSITIVE)
    assert v.where.names_read == {'capacity'}, 'the entries the mask names'
    assert v.where.conjuncts == (CAPACITY_POSITIVE,), 'a mask that is not an AND is its own only conjunct'
    assert v.where.atoms == (CAPACITY_POSITIVE,), 'a single leaf, connectives removed'


def test_a_synthetic_condition_answers_its_own_dims():
    """A tree built from resolved pieces answers like an entry's own mask."""
    b = ParameterDefined('load', ('snapshot',))

    assert Mask(Not(CAPACITY_POSITIVE)).dims == ('generator',), 'negation keeps the dims it negates'
    assert (Mask(CAPACITY_POSITIVE) & Mask(b)).dims == ('generator', 'snapshot'), 'conjunction unions both sides'
    assert (Mask(CAPACITY_POSITIVE) & Mask(b)).root == And(CAPACITY_POSITIVE, b), (
        'the conjunction joins the roots under one AND'
    )


def test_a_held_leaf_walk_is_taken_after_the_fold_absorbed_a_branch():
    """`atoms` is held from construction, and construction folds first — so the fold's losses are not in it."""
    absorbed = Mask(And(BooleanLiteral(False), ParameterDefined('committable', ('g',))))

    assert absorbed.root == BooleanLiteral(False)
    assert absorbed.atoms == (), 'the absorbed leaf is not among them'
    assert absorbed.names_read == frozenset(), 'nor named'
    assert absorbed.dims == (), 'nor read at any dim'


def test_an_unwritten_where_lowers_to_none_not_an_empty_mask():
    lowered = to_spec(DISPATCH_MODEL).program
    (v,) = lowered.variables.values()
    (c,) = lowered.constraints.values()

    assert v.where is None, 'no `where:` in the file means no mask, not a mask over nothing'
    assert c.where is None, 'the constraint arm makes the same fold'


def test_a_constraint_where_is_a_mask_like_a_variable_s():
    lowered = to_spec(varied(DISPATCH_MODEL, **{'constraints.balance.where': 'load > 0'})).program
    (c,) = lowered.constraints.values()

    assert c.where == Mask(ParameterComparison('load', '>', 0.0, ('snapshot',)))


def test_a_condition_a_leaf_carries_is_lowered_like_any_other_mask():
    """A comparison of expressions inside a count is rebuilt too, so a program mask is program vocabulary throughout."""
    program = to_spec(
        varied(
            SHAPES_MODEL,
            **{'constraints.w': {'dims': ['g'], 'where': 'count(c <= 0.5 * k, over=g) >= 2', 'expression': 'p <= c'}},
        )
    ).program
    mask = program.constraints['w'].where
    assert mask is not None and isinstance(mask.root, CountComparison)
    assert mask.root.condition.root == ExpressionComparison(
        ParameterReference('c', dims=('g',)),
        '<=',
        Multiply(Constant(0.5, dims=()), ParameterReference('k', dims=()), dims=()),
        ('g',),
    ), 'the counted condition is rebuilt, not handed through with the resolved comparison still in it'
    assert mask.names_read == frozenset({'c', 'k'}), 'what the counted condition reads is data the consumer attaches'


def test_a_translated_condition_keeps_what_it_reads_in_reach():
    """A walk that asks a mask what it names has to see through the translation, or the column is silently dropped."""
    program = to_spec(
        varied(
            SHAPES_MODEL,
            **{
                'constraints.w': {
                    'dims': ['g'],
                    'where': 'flag AND NOT shift(flag, along=g, offset=1)',
                    'expression': 'p <= c',
                }
            },
        )
    ).program
    mask = program.constraints['w'].where
    assert mask is not None
    assert mask.names_read == frozenset({'flag'}), 'the translated half reads the same column as the plain one'
    assert sorted(mask.dims) == ['g']


def test_an_assumption_lowers_both_of_its_masks():
    """The ``holds`` and the ``where`` are rebuilt on program expressions, as every other mask is."""
    program = to_spec(varied(SHAPES_MODEL, assumptions={'sound': {'holds': 'c <= 0.5 * k', 'where': 'flag'}})).program
    assumption = program.assumptions['sound']

    assert assumption == Assumption(
        Mask(
            ExpressionComparison(
                ParameterReference('c', dims=('g',)),
                '<=',
                Multiply(Constant(0.5, dims=()), ParameterReference('k', dims=()), dims=()),
                ('g',),
            )
        ),
        Mask(ParameterDefined('flag', ('g',))),
    ), 'the arithmetic side is a program expression, and the where is the mask the file wrote'
    assert assumption_message('sound', assumption) == (
        "assumption 'sound' does not hold for the data attached to 'c', 'k'"
    ), 'the refusal names what the consumer bound, so it can say which column is wrong'


def test_a_mask_with_no_arithmetic_is_the_same_mask_after_lowering(dispatch_program):
    """Every other condition node is already the program's own, so lowering hands it through unchanged."""
    assert dispatch_program.variables['dispatch'].where == Mask(CAPACITY_POSITIVE)


@pytest.mark.parametrize(
    ('expression', 'expected'),
    [
        pytest.param(
            'sum(q)',
            Sum(VariableReference('q', dims=('g', 'h')), (Axis('g'), Axis('h')), dims=()),
            id='a-bare-sum-sums-away-every-dim-the-operand-carries',
        ),
        pytest.param(
            'sum(q, over=h)',
            Sum(VariableReference('q', dims=('g', 'h')), (Axis('h'),), dims=('g',)),
            id='an-over-sums-away-the-dim-it-names',
        ),
        pytest.param(
            'sum(p, over=g, by=g[h])',
            Sum(
                Join(VariableReference('p', dims=('g',)), G_JOIN, dims=('h',)),
                (Axis('g', Column('g', 'g')),),
                dims=('h',),
            ),
            id='a-grouped-sum-is-a-sum-over-the-axis-its-join-opens',
        ),
        pytest.param(
            'at(r, by=g[h])',
            Join(VariableReference('r', dims=('h',)), JoinColumns('g', G, ('h',), ('g',)), dims=('g',)),
            id='an-at-is-the-same-join-the-other-way-with-no-sum-over-it',
        ),
        pytest.param(
            "shift(p, along=g, offset=1, edge='wrap')",
            Translate(VariableReference('p', dims=('g',)), 'g', offset=1, wrap=True, fill=None, dims=('g',)),
            id='a-wrapping-translation-fills-nothing',
        ),
        pytest.param(
            'shift(p, along=g, offset=-2, edge=0)',
            Translate(VariableReference('p', dims=('g',)), 'g', offset=-2, wrap=False, fill=0.0, dims=('g',)),
            id='a-lead-is-a-negative-offset-and-the-edge-is-what-it-fills-with',
        ),
        pytest.param(
            'shift(p, along=g, offset=lead, edge=0)',
            Translate(VariableReference('p', dims=('g',)), 'g', offset='lead', wrap=False, fill=0.0, dims=('g',)),
            id='a-named-offset-crosses-as-the-parameter-name',
        ),
        pytest.param(
            "shift(p, along=g, offset=+lead, edge='wrap')",
            Translate(VariableReference('p', dims=('g',)), 'g', offset='lead', wrap=True, fill=None, dims=('g',)),
            id='a-named-offset-written-with-a-plus-is-the-parameter',
        ),
        pytest.param(
            'shift(p, along=g, offset=1, within=g[h], edge=0)',
            Translate(
                VariableReference('p', dims=('g',)),
                'g',
                offset=1,
                wrap=False,
                fill=0.0,
                partition=Partition('g', G, 'g', ('h',), ()),
                dims=('g',),
            ),
            id='a-translation-stops-at-the-edges-of-the-mapping-it-names',
        ),
        pytest.param(
            'sum_back(p, along=g, window=3)',
            WindowSum(VariableReference('p', dims=('g',)), 'g', width=3, wrap=False, dims=('g',)),
            id='a-window-is-one-node-rather-than-a-fold-of-translations',
        ),
        pytest.param(
            'sum_back(p, along=g, window=lead)',
            WindowSum(VariableReference('p', dims=('g',)), 'g', width='lead', wrap=False, dims=('g',)),
            id='a-named-width-crosses-as-the-parameter-name',
        ),
        pytest.param(
            'sum_back(p, along=g, window=2, within=g[h])',
            WindowSum(
                VariableReference('p', dims=('g',)),
                'g',
                width=2,
                wrap=False,
                partition=Partition('g', G, 'g', ('h',), ()),
                dims=('g',),
            ),
            id='a-window-stops-at-the-edges-of-the-mapping-it-names',
        ),
    ],
)
def test_a_construct_resolves_to_its_node(shapes_spec, expression, expected):
    """Which node each surface construct becomes, and every field it arrives with."""
    assert resolved(expression, shapes_spec) == expected, 'the whole frozen node, so no field is asserted by omission'


def test_a_table_lowers_with_the_join_each_call_names():
    """Every node reading a dimension table carries its columns, its key and the join, so a tool joins on the right columns."""
    program = to_spec(
        {
            'dimensions': {
                'snapshot': {'dtype': 'int', 'ordered': True},
                'generator': {'ordered': True},
                'zone': {},
                'zone_of': {'over': ['generator', 'snapshot'], 'missing': 'refused'},
            },
            'mappings': {'zone_of': {'zone': {'dim': 'zone'}}},
            'parameters': {'price': {'dims': ['snapshot', 'zone']}},
            'variables': {
                'p': {'dims': ['snapshot', 'generator'], 'where': "zone_of[zone] == 'A'"},
                'first': {
                    'dims': ['snapshot', 'generator'],
                    'where': 'position(generator, within=zone_of[zone]) == 0',
                },
            },
            'constraints': {
                'zonal': {
                    'dims': ['snapshot', 'zone'],
                    'expression': 'sum(p, over=generator, by=zone_of[zone]) <= 1',
                },
                'priced': {
                    'dims': ['snapshot', 'generator'],
                    'expression': 'p <= at(price, by=zone_of[zone])',
                },
                'history': {
                    'dims': ['generator', 'zone'],
                    'expression': 'sum(p, over=snapshot, by=zone_of[zone]) <= 1',
                },
            },
        }
    ).program

    members = (('generator', 'generator'), ('snapshot', 'snapshot'), ('zone', 'zone'))
    flat = DimensionTable(members, ('generator', 'snapshot'))
    keyed = DimensionTable((('zone_of', 'zone_of'), *members), ('zone_of',), flat=flat)
    assert program.dimension_tables == {'zone_of': keyed}, (
        'the dimension table sits once in the program, keyed by its dimension'
    )
    zonal = program.constraints['zonal'].lhs
    columns = JoinColumns('zone_of', flat, ('generator', 'snapshot'), ('snapshot', 'zone'))
    assert zonal == Sum(
        Join(VariableReference('p', dims=('generator', 'snapshot')), columns, dims=('snapshot', 'zone')),
        (Axis('generator', Column('zone_of', 'generator')),),
        dims=('snapshot', 'zone'),
    ), (
        'an operand over the members joins the flat view: the join names the column over the over= dim and the '
        'unnamed member as joined on, the by= column and that member as grouped by, and the sum stands over the '
        'axis the join opens for the column it drops'
    )
    assert isinstance(zonal, Sum) and isinstance(zonal.operand, Join)
    assert (zonal.operand.columns.dropped_dims, zonal.operand.columns.added_dims, zonal.operand.columns.kept) == (
        ('generator',),
        ('zone',),
        ('snapshot',),
    ), 'the dims a tool reads are read off the join: dropped, added, and the key columns kept'
    assert zonal.operand.columns.table is program.dimension_tables['zone_of'].flat, (
        'the join holds the one flat view the program holds, not an equal copy built again'
    )
    assert program.constraints['history'].lhs == Sum(
        Join(
            VariableReference('p', dims=('generator', 'snapshot')),
            JoinColumns('zone_of', flat, ('generator', 'snapshot'), ('generator', 'zone')),
            dims=('generator', 'zone'),
        ),
        (Axis('snapshot', Column('zone_of', 'snapshot')),),
        dims=('generator', 'zone'),
    ), 'the same view joined on its other member'
    priced = program.constraints['priced'].rhs
    assert priced == Join(
        ParameterReference('price', dims=('snapshot', 'zone')),
        JoinColumns('zone_of', flat, ('snapshot', 'zone'), ('generator', 'snapshot')),
        dims=('generator', 'snapshot'),
    ), 'an at of an operand over a member is the bare join of the flat view, grouped by the members'
    assert isinstance(priced, Join)
    assert (priced.columns.dropped_dims, priced.columns.added_dims, priced.columns.kept) == (
        ('zone',),
        ('generator',),
        ('snapshot',),
    ), 'the at joins on the mapping and the member the operand carries, and the other member arrives'
    p_where = program.variables['p'].where
    assert p_where is not None
    assert [(type(a).__name__, a.dims) for a in p_where.atoms] == [
        ('DimensionTableComparison', ('generator', 'snapshot')),
    ], 'in an entry over the members, a comparison is read at the key of the flat view'
    first_where = program.variables['first'].where
    assert first_where is not None
    assert first_where.dims == ('generator', 'snapshot'), 'a position within a group is read at every key column'


def test_a_binary_variable_lowers_to_a_binary_domain():
    program = spec_of(DISPATCH_YAML, **{'variables.dispatch.domain': 'binary', 'variables.dispatch.bounds': {}}).program
    assert program.variables['dispatch'].domain == 'binary'


def test_a_divisor_under_a_join_is_still_named():
    """`children` has to descend through every node, or a refusal loses its name."""
    quotient = Divide(
        VariableReference('x', dims=('component',)),
        ParameterReference('rate', dims=('component',)),
        dims=('component',),
    )
    component_of = DimensionTable((('flow', 'flow'), ('component', 'component')), ('flow',))
    looked_up = Join(quotient, JoinColumns('component_of', component_of, ('component',), ('flow',)), dims=('flow',))

    assert parameters_of(looked_up) == frozenset({'rate'}), 'the walk descends through `Join`'
    assert parameters_of(Sum(looked_up, (Axis('flow'),), dims=())) == frozenset({'rate'}), 'and through a `Sum` over it'


def test_walk_is_the_node_column_of_walk_regions():
    """One recursion, so a node kind that learns to descend reaches both walks at once."""
    assert list(walk(NESTED)) == [node for node, _ in walk_regions(NESTED)]


@pytest.mark.parametrize('ordered', [pytest.param(True, id='ordered'), pytest.param(False, id='unordered')])
def test_a_program_reports_whether_a_dimension_is_ordered(ordered: bool):
    """The program dropped ``ordered``, so a consumer of it read every dimension as unordered."""
    program = to_spec(varied(TINY, dimensions={'g': {'ordered': ordered}})).program

    assert program.dimensions['g'].ordered is ordered


def test_a_program_is_built_by_keyword_so_a_field_added_later_cannot_reorder_an_old_call():
    """Positional construction made every field's *position* part of the contract."""
    with pytest.raises(TypeError, match='positional'):
        Program({}, {}, {}, None)  # pyrefly: ignore[bad-argument-count]  the point of the test


@pytest.mark.parametrize('group', ['parameters', 'variables', 'constraints', 'dimensions', 'dimension_tables', 'sos'])
def test_a_program_freezes_its_entry_groups(dispatch_program, group):
    """`frozen=True` froze the fields and said nothing about what was behind them."""
    with pytest.raises(TypeError):
        getattr(dispatch_program, group)['sneak'] = None  # pyrefly: ignore[unsupported-operation]  the point of the test


def test_roots_are_the_trees_a_row_is_built_from():
    """`expressions` is the file's own section, which builds no row at all; the row-building trees are `roots`."""
    program = to_spec(
        varied(
            TINY,
            expressions={'spend': 'sum(cost, over=g)'},
            objective={'sense': 'minimize', 'expression': 'sum(p * cost, over=g)'},
        )
    ).program

    assert list(program.expressions) == ['spend'], 'the declared ones keep their own name'
    assert program.roots == (
        program.objective.expression,
        program.constraints['c'].lhs,
        program.constraints['c'].rhs,
    ), 'the objective first, then both sides of each constraint, in file order'
    assert program.expressions['spend'].expression not in program.roots, (
        'a named expression builds no row, so it is not one of the trees a row is built from'
    )
    assert len(program.roots) == 3, 'and nothing else is counted'


def test_a_construct_the_file_does_not_use_is_an_empty_set_rather_than_none():
    """Absence is the empty collection, so `if footprint.sos_types` is the whole test."""
    footprint = _footprint_of('p <= 1', 'sum(p, over=g)')

    assert footprint.sos_types == frozenset(), 'a file declaring no sos'
    assert footprint.quadratic == frozenset(), 'a file with no quadratic anywhere'
    assert footprint.spreads == frozenset(), 'a file with no dimension that lists members'
    assert footprint.domains == {'continuous'}, 'never empty — a program has variables'
    assert {type(f) for f in (footprint.sos_types, footprint.quadratic, footprint.kinds, footprint.spreads)} == {
        frozenset
    }, 'every field is a set, so one rule reads all of them'
    assert footprint.quadratic <= set(get_args(QuadraticPosition)), (
        'and the vocabulary a consumer pins its table against'
    )
    assert {'objective', 'constraint'} == set(get_args(QuadraticPosition)), (
        'a position admitted later widens this, which is what a consumer pins against to hear about it'
    )


def test_the_footprint_is_walked_once_and_held(dispatch_program):
    """Safe to hold only because the program cannot change under it."""
    assert dispatch_program.footprint is dispatch_program.footprint


def test_a_named_expression_is_not_in_the_footprint():
    """It builds no row, so counting it would answer wrongly about what is solved."""
    program = to_spec(varied(TINY, expressions={'spend': 'sum(p * cost, over=g)'})).program

    assert ParameterReference not in program.footprint.kinds, "the named expression's parameter reaches no row"
    assert ParameterReference in {type(n) for n in walk(program.expressions['spend'].expression)}, (
        'though it is in the expression'
    )


def test_a_lookup_in_a_bound_alone_is_in_the_footprint():
    """An engine decides from `kinds` whether it takes a program, and a `Join` only in a bound was not in it."""
    model = varied(
        SMALL_MODEL,
        **{
            'parameters.ch': {'dims': ['h']},
            'variables.p.bounds.upper': 'at(ch, by=g[h])',
            'constraints': {'k': {'dims': ['g'], 'expression': 'p <= c'}},
        },
    )

    assert Join in to_spec(model).program.footprint.kinds, 'the lookup reaches the solver as a bound'


def test_a_dimension_carries_the_dtype_its_labels_are_checked_against():
    """The declared type travels with the dimension, as a parameter's does."""
    program = to_spec(varied(TINY, **{'dimensions.t': {'dtype': 'int'}})).program

    assert program.dimensions['t'].dtype == 'int', 'a declared dtype reaches the plan'
    assert program.dimensions['g'].dtype == 'str', "and the schema's default does too, rather than nothing"


def test_the_fallback_region_carries_the_mask_the_file_left_unwritten():
    """`otherwise:` writes no `when:`; it arrives with the negation of the rest."""
    remainder = _cases_in(to_spec(CASED).program).regions[-1]

    assert isinstance(remainder.when.root, And), 'two stated cases, so the remainder is a conjunction of two negations'
    assert remainder.when.root.left == ParameterDefined('committable', ('g',)), (
        'the negation of `not committable` is the term itself, not a second `not` around it'
    )


def test_a_region_s_when_is_a_mask_with_its_own_dims():
    """`Region.when` arrives in the same carrier as an entry's `where`."""
    always_on, boundary, remainder = _cases_in(to_spec(CASED).program).regions

    assert all(isinstance(r.when, Mask) for r in (always_on, boundary, remainder)), (
        'every region, the synthesized remainder included, carries its condition as a Mask'
    )
    assert always_on.when.dims == ('g',), "`not committable` reads the parameter's dims"
    assert boundary.when.dims == ('g', 't'), 'the position comparison adds its dimension'
    assert remainder.when.dims == ('g', 't'), 'the remainder reads every dim the stated cases do'


def test_the_lowered_regions_are_still_proved_apart():
    """The remainder does not collide with the cases it was built from."""
    spec = spec_of(CASED)
    regions = _cases_in(spec.program).regions
    named = {f'region{i}': r.when.root for i, r in enumerate(regions)}

    namespace = Namespace(spec)
    assert list(overlapping(named, namespace.dtypes, namespace.defaults)) == [], (
        'no two lowered regions can claim one coordinate'
    )


def test_a_cased_expression_is_readable_by_the_name_the_file_wrote():
    """`Program.expressions` carries it under its name, so a consumer reads it back whole."""
    program = to_spec(CASED).program

    assert isinstance(program.expressions['previous'].expression, Cases), (
        'a cased expression reaches the program as the node, not as its fallback arm alone'
    )


@pytest.mark.parametrize(
    ('patch', 'in_math'),
    [
        pytest.param({'constraints.c.expression': 'spend >= 1'}, True, id='a-constraint-inlines-it'),
        pytest.param({'objective': {'sense': 'minimize', 'expression': 'spend'}}, True, id='the-objective-inlines-it'),
        pytest.param(
            {'expressions.twice': 'spend * 2', 'constraints.c.expression': 'twice >= 1'},
            True,
            id='inlined-through-another-entry',
        ),
        pytest.param(
            {
                'macros': {'scaled': {'args': ['x'], 'template': 'x * 2'}},
                'constraints.c.expression': 'scaled(spend) >= 1',
            },
            True,
            id='inlined-through-a-macro',
        ),
        pytest.param({}, False, id='nothing-reads-it'),
        pytest.param(
            {'expressions.ratio': 'spend / sum(p, over=g)'},
            False,
            id='only-an-entry-the-math-never-reads-inlines-it',
        ),
    ],
)
def test_an_entry_is_in_the_math_where_the_objective_or_a_constraint_inlines_it(patch, in_math):
    """`in_math` is usage, not shape: one affine body is in the math when a row inlines it, however indirectly, and a reported quantity when none does."""
    program = to_spec(varied(TINY, expressions={'spend': 'sum(p * cost, over=g)'}, **patch)).program
    assert program.expressions['spend'].in_math is in_math


def test_an_entry_reached_only_through_another_is_in_the_math_with_it():
    """The whole chain is in the math, not only the entry a row names: the constraint inlines `twice`, and `twice` inlines `spend`."""
    program = to_spec(
        varied(
            TINY,
            expressions={'spend': 'sum(p * cost, over=g)', 'twice': 'spend * 2'},
            **{'constraints.c.expression': 'twice >= 1'},
        )
    ).program
    reads = {name: program.expressions[name].in_math for name in ('twice', 'spend')}
    assert reads == {'twice': True, 'spend': True}, (
        'the entry the row names and the one it reaches through are both in the math'
    )


def test_a_macro_formal_named_like_an_entry_keeps_the_entry_out_of_the_math():
    """A formal shadows the entry inside the template, so the row inlines the argument, not the same-named entry."""
    program = to_spec(
        varied(
            TINY,
            expressions={'spend': 'sum(p * cost, over=g)'},
            macros={'scaled': {'args': ['spend'], 'template': 'spend * 2'}},
            **{'constraints.c.expression': 'scaled(sum(p, over=g)) >= 1'},
        )
    ).program
    assert program.expressions['spend'].in_math is False, (
        'the formal shadows the entry, so the constraint inlines the argument and the math never reads spend'
    )


def test_an_entry_that_reads_a_dual_is_a_reported_quantity():
    """A dual is read after the solve, so an entry calling one is never in the math: it lowers to a Dual leaf and stays reported."""
    program = to_spec(varied(TINY, expressions={'shadow_price': 'dual(c)'})).program
    entry = program.expressions['shadow_price']
    assert entry.in_math is False, 'the entry reading a dual is reported, never in the math'
    assert isinstance(entry.expression, Dual), 'and it lowers to a Dual leaf'


def test_a_spec_answers_with_one_program_however_often_it_is_asked():
    """The public-API page promises one object, so a cache a reader may key on it holds."""
    spec = to_spec(DISPATCH_MODEL)
    assert spec.program is spec.program


@pytest.mark.parametrize(
    ('patch', 'ahead'),
    [
        pytest.param(_rows('p >= 0'), 0, id='pointwise-needs-no-overlap'),
        pytest.param(
            _rows('p >= shift(p, along=h, offset=1, edge=0)'), 0, id='a-shift-behind-is-the-edge-and-asks-nothing'
        ),
        pytest.param(_rows('p >= shift(p, along=h, offset=-2, edge=0)'), 2, id='a-negative-shift-reads-ahead'),
        pytest.param(_rows('sum_back(p, along=h, window=4) >= 0'), 0, id='a-trailing-window-reads-behind-only'),
        pytest.param(_rows('sum_back(p, along=h, window=width) >= 0'), 0, id='and-so-does-one-of-a-width-from-data'),
        pytest.param(_rows('p >= shift(p, along=u, offset=-1, edge=0)'), 0, id='a-shift-along-another-axis-is-nothing'),
    ],
)
def test_a_separable_model_reports_the_lookahead_a_window_needs(patch, ahead):
    verdict = _verdict(**patch)
    assert verdict.windowable, 'nothing here ties the axis together'
    assert verdict.ahead == ahead, 'a window must see past its last row what the widest translation reads ahead'


@pytest.mark.parametrize(
    ('patch', 'reach'),
    [
        pytest.param(
            _rows('p >= shift(p, along=h, offset=1, within=h[day], edge=0)'),
            Reach("constraint 'k'", 'h[day]', 'partition'),
            id='a-shift-inside-groups',
        ),
        pytest.param(
            _rows('p >= shift(p, along=h, offset=width, edge=0)'),
            Reach("constraint 'k'", 'width', 'offset'),
            id='an-offset-from-data',
        ),
    ],
)
def test_a_reach_only_data_can_say_names_what_says_it(patch, reach):
    """The verdict names the parameter or mapping and what it stands as, rather than refusing the model, so a driver holding the data knows what to read and `resolved` knows how to fold it."""
    verdict = _verdict(**patch)
    assert not verdict.windowable, 'undecided until data is attached'
    assert verdict.undecided == (reach,), 'the report names what the driver has to read, once'
    assert not verdict.coupled, 'and nothing structural ties the axis'


@pytest.mark.parametrize(
    ('patch', 'least', 'ahead'),
    [
        pytest.param(_rows('p >= shift(p, along=h, offset=width, edge=0)'), 1, 0, id='offsets-behind-ask-nothing'),
        pytest.param(
            _rows('p >= shift(p, along=h, offset=width, edge=0)'), -3, 3, id='offsets-ahead-read-by-the-least'
        ),
        pytest.param(
            _rows('shift(p, along=h, offset=width, edge=0) + shift(p, along=h, offset=-1, edge=0) + p >= 0'),
            -3,
            3,
            id='a-folded-value-widens-what-the-model-reads-on-its-own',
        ),
    ],
)
def test_a_named_reach_resolves_to_the_lookahead_its_values_need(patch, least, ahead):
    """The rule turning a value into a reach lives here and nowhere in a driver: the driver reads the least value and hands it over."""
    verdict = _verdict(**patch).resolved({'width': least})
    assert verdict.windowable, 'with every named reach folded in, nothing is undecided'
    assert verdict.ahead == ahead, 'the value decides the lookahead, by its sign'


def test_a_read_through_a_mapping_is_undecided_on_the_axis_it_reads():
    """`at(cap, by=u[zone])` reads `zone` at whatever coordinate the mapping chooses, so how far that reaches along `zone` is the mapping's data to say."""
    verdict = _verdict('zone', **_rows('p - at(cap, by=u[zone]) <= 0'))
    assert not verdict.windowable and not verdict.coupled, 'undecided until the mapping is attached'
    assert verdict.undecided == (Reach("constraint 'k'", 'u[zone]', 'coordinate'),), (
        'the report names the mapping a driver has to read'
    )


def test_a_sum_over_the_axis_couples_a_constraint_and_leaves_the_objective_alone():
    """The crux."""
    assert _verdict(**_rows('p >= 0')).windowable, 'the objective sums over h and that is not a coupling'
    coupled = _verdict(**_rows('sum(p, over=h) <= budget', dims=['u']))
    assert not coupled.windowable, 'the same sum in a constraint is one'


def test_a_position_inside_a_cased_region_is_found():
    """`children` descends into a region's value and not its `when`, so a mask written inside `cases:` is reachable by no expression walk — and seeding a quantity at the start of the axis is exactly what a rolling horizon does."""
    verdict = _verdict(
        expressions={
            'prev': {
                'dims': ['h', 'u'],
                'cases': {'opening': {'when': 'position(h) == 0', 'expression': 0}},
                'otherwise': 'shift(p, along=h, offset=1, edge=0)',
            }
        },
        **_rows('p - prev <= 1'),
    )
    assert "constraint 'k'" in verdict.restarts, 'the seed fires once over a horizon and once per window'


def test_the_lookahead_is_the_widest_reach_of_any_block():
    verdict = _verdict(
        constraints={
            'near': {'dims': ['h', 'u'], 'expression': 'p >= shift(p, along=h, offset=-1, edge=0)'},
            'far': {'dims': ['h', 'u'], 'expression': 'p >= shift(p, along=h, offset=-5, edge=0)'},
        }
    )
    assert verdict.ahead == 5, 'one window must see past its last row as far as any block reads'


@pytest.mark.parametrize(
    ('patch', 'rows'),
    [
        pytest.param(_rows('p >= 0'), (), id='a-pointwise-row-belongs-to-one-block'),
        pytest.param(_rows('p >= shift(p, along=h, offset=-2, edge=0)'), (), id='and-so-is-one-a-lookahead-completes'),
        pytest.param(
            _rows('p >= shift(p, along=h, offset=width, edge=0)'), (), id='an-undecided-reach-is-not-yet-a-border-row'
        ),
        pytest.param(_rows('sum(p, over=h) <= budget', dims=['u']), ('k',), id='a-horizon-total-is-one'),
        pytest.param(_rows("p >= shift(p, along=h, offset=1, edge='wrap')"), ('k',), id='and-so-is-a-row-that-wraps'),
    ],
)
def test_a_row_reaches_the_border_only_when_no_one_block_holds_it(patch, rows):
    assert _verdict(**patch).linking_rows == rows, 'the border names each constraint and no other, whole'
