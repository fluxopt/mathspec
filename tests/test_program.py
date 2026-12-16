# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT


"""The program a spec lowers to, as `docs/reference/reading.md` reads it."""

from __future__ import annotations

from pathlib import Path
from typing import Any, get_args

import pytest

from mathspec import to_spec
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
    Constant,
    Dimension,
    DimensionComparison,
    DimensionTable,
    Divide,
    Expression,
    ExpressionComparison,
    Footprint,
    Join,
    JoinedCondition,
    Mask,
    Multiply,
    Not,
    Or,
    ParameterComparison,
    ParameterDefined,
    ParameterReference,
    Power,
    Program,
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


#: The mask `examples/dispatch.yaml` puts on `dispatch`, as the plan carries it.
CAPACITY_POSITIVE = ParameterComparison('capacity', '>', 0.0, ('generator',))


#: One dimension, one parameter, one bounded variable and a scalar constraint:
#: the smallest model that loads, for a claim about the plan's record rather
#: than about the math in it. A test adds what it judges with :func:`varied`.
TINY = {
    'dimensions': {'g': {'ordered': True}},
    'parameters': {'cost': {'dims': ['g']}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}}},
    'constraints': {'c': {'dims': [], 'expression': 'sum(p, over=g) >= 1'}},
}


#: `fixtures.SMALL_MODEL` plus a second mapping and an integer
#: offset. Which node a construct becomes is mostly a claim about the dim it
#: joins on and the dim it groups by, and stating that needs a third dimension
#: and two mappings of one of them.
SHAPES_MODEL = varied(
    SMALL_MODEL,
    **{'dimensions.z': {'dtype': 'str'}, 'mappings.g.z': {'dim': 'z'}, 'parameters.lead': {'dims': [], 'dtype': 'int'}},
)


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


def test_a_reduction_over_several_axes_couples_every_one_of_them():
    program = to_spec({**BASE, 'constraints': {'all': {'dims': [], 'expression': 'sum(p) <= budget'}}}).program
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
