# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Dim sets are a type system, checked before any data is attached."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast, get_args

import pytest

from mathspec import merge, override, rename, to_spec, typeset
from mathspec._advising import advice
from mathspec._dimensions import DimensionError, _check_condition_dims, sorted_dims
from mathspec._resolution import Namespace
from mathspec.errors import LanguageError, SchemaError
from mathspec.program import (
    Cases,
    Constant,
    DimensionTable,
    DimensionTablePairComparison,
    Dual,
    Expression,
    ExpressionReference,
    Join,
    JoinedCondition,
    Mask,
    ParameterReference,
    Sum,
    Translate,
    VariableReference,
    WindowSum,
    children,
)
from tests.fixtures import (
    DISPATCH_MODEL,
    EXAMPLES,
    SMALL_MODEL,
    SPECS,
    expression_of,
    spec_of,
    varied,
    where_of,
)

if TYPE_CHECKING:
    from mathspec.spec import Spec


#: Every class an expression node is an instance of.
EXPRESSION_NODES = get_args(Expression)


#: `fixtures.DISPATCH_MODEL` plus buses: a dim rule is mostly about an
#: expression carrying a dim its frame does not, which needs three dims to
#: state. `snap_bus` is over `snapshot` so it can partition the axis the
#: translations step along; `spinup` and `horizon` are the named amount that
#: obeys the position rules and the one that spans that axis; `bus_lead` is
#: over a dim `p` does not carry, so it is readable only through a `by=`.
BASE = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'generator': {'dtype': 'str', 'ordered': True},
        'bus': {'dtype': 'str'},
        'zone': {'dtype': 'str'},
        'gen_zone': {'over': ['generator', 'snapshot'], 'missing': 'refused'},
    },
    'mappings': {
        'generator': {
            'bus': {'dim': 'bus'},
            'gen_bz_bus': {'dim': 'bus'},
            'zone': {'dim': 'zone'},
            'b0': {'dim': 'bus'},
            'b1': {'dim': 'bus'},
        },
        'snapshot': {'bus': {'dim': 'bus'}, 'rep': {'dim': 'snapshot'}},
        'gen_zone': {'zone': {'dim': 'zone'}},
    },
    'parameters': {
        'p_max': {'dims': ['generator']},
        'cost': {'dims': ['generator']},
        'load': {'dims': ['snapshot', 'bus']},
        'zone_cap': {'dims': ['zone']},
        'zone_load': {'dims': ['snapshot', 'zone']},
        'bz': {'dims': ['bus', 'zone']},
        'spinup': {'dims': ['generator'], 'dtype': 'int'},
        'horizon': {'dims': ['snapshot'], 'dtype': 'int'},
        'bus_lead': {'dims': ['bus'], 'dtype': 'int'},
    },
    'variables': {'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {
        'balance': {
            'dims': ['snapshot', 'bus'],
            'expression': 'sum(p, over=generator, by=generator[bus]) == load',
        }
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}


def _spec(**overrides) -> Spec:
    return spec_of(BASE, **overrides)


def _dims(expr: str) -> frozenset[str]:
    s = _spec()
    return frozenset(expression_of(expr, Namespace(s), 't').dims)


@pytest.fixture
def namespace() -> Namespace:
    return Namespace(_spec())


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('expr', 'expected'),
    [
        ('7', set()),
        ('cost', {'generator'}),
        ('p', {'snapshot', 'generator'}),
        ('-p', {'snapshot', 'generator'}),
        ('p * cost', {'snapshot', 'generator'}),
        ('sum(p)', set()),
        ('sum(p * cost)', set()),
        ('sum(p, over=generator)', {'snapshot'}),
        ('sum(p * cost, over=generator)', {'snapshot'}),
        pytest.param('sum(p, over=[snapshot, generator])', set(), id='a-list-sums-every-dim-it-names'),
        pytest.param('sum(p, over=[generator])', {'snapshot'}, id='a-list-of-one-is-that-dim'),
        ('sum(p, over=generator, by=generator[bus])', {'snapshot', 'bus'}),
        ("shift(p, along=snapshot, offset=1, edge='wrap')", {'snapshot', 'generator'}),
        ("shift(p, along=snapshot, offset=spinup, edge='wrap')", {'snapshot', 'generator'}),
        ('sum_back(p, along=snapshot, window=spinup)', {'snapshot', 'generator'}),
        pytest.param(
            "shift(p, along=snapshot, offset=bus_lead, edge='wrap', within=snapshot[bus])",
            {'snapshot', 'generator'},
            id='a-by-makes-an-offset-over-another-dim-readable-one-lag-per-group',
        ),
        pytest.param(
            'sum_back(p, along=snapshot, window=bus_lead, within=snapshot[bus])',
            {'snapshot', 'generator'},
            id='a-by-makes-a-width-over-another-dim-readable-one-window-per-group',
        ),
        pytest.param('p + 1', {'snapshot', 'generator'}, id='a-scalar-broadcasts'),
        pytest.param(
            'sum(p, over=generator, by=gen_zone[zone])',
            {'snapshot', 'zone'},
            id='a-mapping-of-a-dimension-with-members-sums-away-the-key-it-names-and-keeps-the-other',
        ),
        pytest.param(
            'sum(p, over=snapshot, by=gen_zone[zone])',
            {'generator', 'zone'},
            id='the-same-table-read-along-its-other-key',
        ),
        pytest.param(
            'at(zone_load, by=gen_zone[zone])',
            {'snapshot', 'generator'},
            id='its-lookup-keeps-the-joined-key-too',
        ),
        pytest.param(
            "shift(p, along=generator, offset=1, edge='wrap', within=gen_zone[zone])",
            {'snapshot', 'generator'},
            id='a-partition-along-one-key-joined-on-the-other',
        ),
        pytest.param(
            "shift(p, along=generator, offset=1, edge='wrap', within=generator[gen_bz_bus])",
            {'snapshot', 'generator'},
            id='a-partition-grouped-by-one-value-column-of-a-two-value-table',
        ),
        pytest.param(
            'sum_back(p, along=generator, window=2, within=generator[gen_bz_bus, zone])',
            {'snapshot', 'generator'},
            id='a-window-grouped-by-both-value-columns-named',
        ),
        pytest.param(
            "shift(p, along=generator, offset=1, edge='wrap', within=generator[b0, b1])",
            {'snapshot', 'generator'},
            id='a-partition-grouped-by-two-columns-over-one-dimension-adds-nothing',
        ),
        pytest.param(
            'sum(p, over=generator, by=generator[bus])',
            {'snapshot', 'bus'},
            id='the-dot-is-legal-on-a-mapping',
        ),
        pytest.param(
            'sum(p, over=generator, by=generator[gen_bz_bus, zone])',
            {'snapshot', 'bus', 'zone'},
            id='a-to-list-lands-on-a-product-from-one-table',
        ),
        pytest.param(
            'at(bz, by=generator[gen_bz_bus, zone])',
            {'generator'},
            id='a-from-list-reads-two-value-columns-at-once',
        ),
        pytest.param(
            'sum(p, over=[generator, snapshot], by=gen_zone[zone])',
            {'zone'},
            id='an-over-list-joins-on-two-key-columns-at-once',
        ),
        pytest.param(
            'sum(p, over=generator, by=generator[gen_bz_bus])',
            {'snapshot', 'bus'},
            id='a-value-column-not-named-is-not-read',
        ),
        pytest.param(
            'sum(p, over=generator, by=generator[gen_bz_bus])',
            {'snapshot', 'bus'},
            id='by-and-over-compose',
        ),
        pytest.param(
            'sum(p, over=snapshot, by=snapshot[rep])',
            {'snapshot', 'generator'},
            id='a-map-into-its-own-dimension-keeps-the-frame',
        ),
        pytest.param('at(p, by=snapshot[rep])', {'snapshot', 'generator'}, id='and-so-does-its-lookup'),
        pytest.param('sum(p, over=[generator, snapshot])', set(), id='a-plain-sum-over-a-list'),
        pytest.param(
            'sum(p, over=[generator, snapshot], by=generator[bus])',
            {'bus'},
            id='a-dim-the-mapping-has-no-column-over-is-summed-after-the-group-by',
        ),
        pytest.param(
            "shift(p, along=snapshot, offset=1, edge='wrap', within=snapshot[rep])",
            {'snapshot', 'generator'},
            id='a-partition-into-its-own-dimension',
        ),
    ],
)
def test_dim_inference(expr, expected):
    assert _dims(expr) == expected


def _dims_with(expr: str, **overrides) -> frozenset[str]:
    s = _spec(**overrides)
    return frozenset(expression_of(expr, Namespace(s), 't').dims)


def test_a_value_column_added_to_a_mapping_changes_no_call():
    """A name in `over=` is a column of the mapping, so `rep_of` gaining `alt` over `snapshot` leaves every call as it was."""
    wider = {'mappings.snapshot.rep': {'dim': 'snapshot'}, 'mappings.snapshot.alt': {'dim': 'snapshot'}}
    before = _dims('sum(p, over=snapshot, by=snapshot[rep])')
    assert _dims_with('sum(p, over=snapshot, by=snapshot[rep])', **wider) == before == {'snapshot', 'generator'}
    assert _dims_with('sum(p, over=snapshot, by=snapshot[alt])', **wider) == before, (
        'the new column is grouped by where it is named'
    )


def test_a_lookup_carries_the_whole_key_and_what_the_operand_brings_beside_it():
    """A lookup groups by the key however the call splits it, and a dim the operand carries and the lookup does not join on rides along."""
    assert _dims('at(zone_load, by=generator[zone])') == {'generator', 'snapshot'}


def test_a_sum_joins_on_a_key_column_and_a_value_column_together():
    """The columns a sum joins on and sums away are not one kind: it needs one key column, and may name a value column beside it."""
    assert _dims('sum(p * load, over=[generator, bus], by=generator[zone])') == {'snapshot', 'zone'}


def test_a_bare_name_reaches_the_variable_a_dual_the_same_named_constraint():
    """Constraints sit outside the flat namespace, so only `dual()` reads the constraint store — a bare name never does, even one a constraint shares (#74)."""
    shadowing = {'variables.balance': {'dims': ['snapshot'], 'bounds': {'lower': 0}}}
    assert _dims_with('balance', **shadowing) == {'snapshot'}, 'a bare name resolves to the variable of that name'
    assert _dims_with('dual(balance)', **shadowing) == {'snapshot', 'bus'}, 'dual() alone reaches the constraint'


@pytest.mark.parametrize(
    ('expr', 'error', 'match'),
    [
        pytest.param(
            'sum(p, over=bus)',
            DimensionError,
            r'sum\(over=bus\) but the expression has only the dims',
            id='sum-over-an-absent-dim-is-an-error-not-a-noop',
        ),
        pytest.param(
            'sum(p, over=[generator, bus])',
            DimensionError,
            r'sum\(over=bus\) but the expression has only the dims',
            id='and-so-is-one-absent-dim-in-a-list',
        ),
        pytest.param(
            'sum(sum(p))',
            SchemaError,
            r'its operand has no dimensions to sum over',
            id='a-bare-sum-of-a-scalar-is-an-error-not-a-noop',
        ),
        pytest.param(
            'sum(sum(p, over=bus))',
            DimensionError,
            r'sum\(over=bus\) but the expression has only the dims',
            id='a-dim-fault-under-a-bare-sum',
        ),
        pytest.param(
            'sum(sum(p, over=bus), over=generator)',
            DimensionError,
            r'sum\(over=bus\) but the expression has only the dims',
            id='and-the-same-fault-under-a-sum-over-a-named-dim',
        ),
        pytest.param(
            'sum(load, over=generator, by=generator[bus])',
            DimensionError,
            r"sum\(by=generator\[bus\]\) joins on \['generator'\] to sum it away",
            id='sum-requires-the-grouped-dim',
        ),
        pytest.param(
            "shift(cost, along=snapshot, offset=1, edge='wrap')",
            DimensionError,
            r'shift\(along=snapshot\) but the expression has only the dims',
            id='shift-requires-the-dim',
        ),
        pytest.param(
            "shift(p, along=snapshot, offset=cost, edge='wrap')",
            SchemaError,
            r'declared dtype: float',
            id='a-named-offset-is-integral-58',
        ),
        pytest.param(
            "shift(p, along=snapshot, offset=horizon, edge='wrap')",
            DimensionError,
            r"Declare 'horizon' over dims without 'snapshot'",
            id='a-named-offset-does-not-span-the-axis-it-steps-along',
        ),
        pytest.param(
            'sum_back(p, along=snapshot, window=cost)',
            SchemaError,
            r'declared dtype: float',
            id='a-named-width-is-integral',
        ),
        pytest.param(
            'sum_back(p, along=snapshot, window=horizon)',
            DimensionError,
            r"sum_back\(window=horizon\) steps along 'snapshot'",
            id='a-named-width-does-not-span-the-summed-axis',
        ),
        pytest.param(
            "shift(p, along=snapshot, offset=-spinup, edge='wrap')",
            SchemaError,
            r'negates a named offset',
            id='a-named-offset-is-not-negated-at-the-call-62',
        ),
        pytest.param(
            'sum_back(p, along=snapshot, window=-spinup)',
            SchemaError,
            r'A width has no sign',
            id='a-named-width-has-no-direction-to-negate',
        ),
        pytest.param(
            "shift(p, along=snapshot, offset=bus_lead, edge='wrap')",
            DimensionError,
            r"varies over \['bus'\], which the expression does not carry",
            id='a-named-offset-is-read-where-the-expression-has-a-coordinate',
        ),
        pytest.param(
            'sum(cost, over=generator, by=gen_zone[zone])',
            DimensionError,
            r"the operand is over 'generator' and not over 'snapshot'.*sum\(at\(cost, by=gen_zone\[generator\]\)",
            id='a-grouped-sum-needs-the-keys-it-joins-on',
        ),
        pytest.param(
            "shift(cost, along=generator, offset=1, edge='wrap', within=gen_zone[zone])",
            DimensionError,
            r"within=gen_zone\[zone\]\) joins on \['snapshot'\]",
            id='a-partition-needs-the-keys-it-joins-on',
        ),
    ],
)
def test_an_ill_dimensioned_expression_is_rejected(expr, error, match):
    """The class says what is wrong: a dim rule broken is a `DimensionError`, and anything else a `SchemaError`."""
    with pytest.raises(error, match=match):
        _dims(expr)


def test_an_outer_product_is_legal_and_carries_both_dim_sets():
    """Binary ops union."""
    assert _dims('cost + load') == {'generator', 'snapshot', 'bus'}, (
        'a binary operator unions its two sides rather than requiring one to contain the other'
    )


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('patch', 'match'),
    [
        pytest.param(
            {'constraints.stray': {'dims': ['snapshot'], 'expression': 'p <= p_max'}},
            r"carries dims \['generator'\] that are not in its dims:",
            id='stray-dim-in-a-constraint',
        ),
        pytest.param(
            {'constraints.unused': {'dims': ['snapshot', 'generator', 'bus'], 'expression': 'p <= p_max'}},
            r"does not carry \['bus'\]",
            id='dims-dim-the-equation-never-uses',
        ),
        pytest.param(
            {'variables.cap': {'dims': ['generator'], 'where': 'load > 0'}},
            r"where-parameter 'load' reads dims \['bus', 'snapshot'\]",
            id='where-dim-outside-the-frame',
        ),
        pytest.param(
            {'variables.cap': {'dims': ['generator'], 'where': 'snapshot > 0'}},
            "where-dimension 'snapshot'",
            id='where-comparison-on-a-dim-outside-the-frame',
        ),
        pytest.param(
            {'variables.cap': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 'load'}}},
            r"bounds.upper parameter 'load' has dims \['bus', 'snapshot'\]",
            id='bound-parameter-dim-outside-dims',
        ),
        pytest.param(
            {'variables.cap': {'dims': ['generator'], 'domain': 'binary', 'bounds': {'upper': 'load'}}},
            r"bounds.upper parameter 'load' has dims \['bus', 'snapshot'\]",
            id='bound-parameter-dim-outside-dims-on-a-binary',
        ),
    ],
)
def test_an_ill_dimensioned_entry_is_rejected(patch, match):
    with pytest.raises(DimensionError, match=match):
        _spec(**patch)


class TestTheEdgeRulesAreDecidedAtLoad:
    """A file accepted by one door and refused by the next is the bug these close (#193)."""

    BASE: ClassVar[dict[str, Any]] = {
        'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {'dtype': 'str', 'ordered': True}},
        'parameters': {'cap': {'dims': ['g']}, 'lead': {'dims': ['g'], 'dtype': 'int'}},
        'variables': {'p': {'dims': ['t', 'g'], 'bounds': {'lower': 0, 'upper': 1}}},
        'constraints': {'k': {'dims': ['t', 'g'], 'expression': 'p <= 1'}},
    }

    def _refused(self, expression: str) -> str:
        """The message `to_spec` refuses *expression* with — a `SchemaError`, since every rule here is resolution's."""
        raw = varied(self.BASE, **{'constraints.k.expression': expression})
        with pytest.raises(SchemaError) as caught:
            to_spec(raw)
        return str(caught.value)

    @pytest.mark.parametrize(
        ('expression', 'fragment'),
        [
            pytest.param(
                'p <= shift(cap, along=g, offset=1)',
                'leaves the vacated positions with no value',
                id='a-shift-over-data-with-no-edge',
            ),
            pytest.param(
                'p <= shift(p, along=t, offset=lead)',
                'a named offset cannot leave its vacated positions absent yet',
                id='a-named-offset-with-no-edge',
            ),
            pytest.param(
                'p <= shift(p, along=t, offset=1, edge=2)',
                'over a variable only edge=0 is allowed',
                id='a-nonzero-edge-over-a-variable',
            ),
            pytest.param(
                'p <= sum_back(p, along=t, window=2, edge=0)',
                "takes 'wrap' or nothing",
                id='a-numeric-edge-on-a-window',
            ),
            pytest.param(
                "p <= shift(p, along=t, offset=1.5, edge='wrap')",
                'must be a whole number',
                id='a-fractional-amount',
            ),
        ],
    )
    def test_an_edge_rule_is_refused_by_to_spec(self, expression, fragment):
        assert fragment in self._refused(expression)

    @pytest.mark.parametrize('width', ['0', '1.5', '-2'], ids=['zero', 'fractional', 'negative'])
    def test_a_literal_width_below_one_is_refused_by_to_spec(self, width):
        """A negative literal once slipped past the load-time test (#222)."""
        assert 'at least 1' in self._refused(f'p <= sum_back(p, along=t, window={width})')


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_a_condition_that_admits_every_row_has_no_leaves_left_to_read(namespace):
    """`where_of` folds an always-true mask to `None`, so there is no node to ask."""
    assert where_of('True', namespace, 'test') is None, 'folded away, not a condition over nothing'


def test_the_frame_check_and_the_reading_walk_the_same_leaves(namespace):
    """One rule, two readers — the check reports per leaf and so cannot take the union."""
    where = where_of('p_max > 0', namespace, 'test')
    assert where is not None

    assert where.dims == ('generator',), 'read at the generator axis'
    with pytest.raises(DimensionError, match=r"where-parameter 'p_max' reads dims \['generator'\]"):
        _check_condition_dims(where, frozenset({'snapshot'}), 'test', namespace.spec)


def test_names_read_takes_both_sides_of_a_column_pair():
    """The one leaf that names two entries — two maps compared on the dimension they share."""
    where = DimensionTablePairComparison('from_bus', 'bus', 'to_bus', 'bus', '!=', ('line',))

    assert Mask(where).names_read == {'from_bus', 'to_bus'}, 'a column pair names both maps it compares'


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_a_body_outside_its_declared_frame_is_refused():
    wide = varied(DISPATCH_MODEL, **{'expressions.limit': {'dims': ['generator'], 'expression': 'p * p_max'}})
    with pytest.raises(DimensionError, match=r"the body carries dims \['snapshot'\] outside the dims: \['generator'\]"):
        to_spec(wide)


@pytest.mark.parametrize(
    ('patch', 'extra', 'subject'),
    [
        pytest.param(
            {'expressions.limit': {'dims': ['snapshot', 'generator'], 'expression': 'p_max'}},
            "['snapshot']",
            'the expression is not',
            id='a-plain-expression',
        ),
        pytest.param(
            {
                'parameters.flag': {'dims': ['generator'], 'dtype': 'bool'},
                'expressions.limit': {
                    'dims': ['snapshot', 'generator'],
                    'cases': {'flagged': {'when': 'flag', 'expression': 'p_max'}},
                    'otherwise': 5,
                },
            },
            "['snapshot']",
            'no case value and no `when:` is',
            id='cases',
        ),
    ],
)
def test_a_dims_that_gives_a_dim_the_expression_is_not_indexed_over_is_refused(patch, extra, subject):
    """Such a `dims:` loaded, and a reference read the expression as constant along the extra dim."""
    with pytest.raises(
        DimensionError,
        match=re.escape(f"Named expression 'limit': dims: gives {extra}, but {subject} indexed over {extra}"),
    ):
        to_spec(varied(DISPATCH_MODEL, **patch))


def test_a_row_over_more_dims_than_the_entry_it_reads_is_refused():
    """A row over `snapshot` that reads an entry over `generator` alone would be the same row once per snapshot."""
    row = {'constraints.capped': {'dims': ['snapshot', 'generator'], 'expression': 'cap <= 10'}}
    with pytest.raises(DimensionError, match=r"does not carry \['snapshot'\], which its dims: declares"):
        to_spec(varied(DISPATCH_MODEL, **row, **{'expressions.cap': 'sum(p, over=snapshot) - p_max'}))


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

#: Every spec in the repository, before and after each expansion pair.
EVERY_SPEC = [
    *SPECS,
    *sorted((Path(__file__).parent / 'expand').glob('*/*.yaml')),
    Path(__file__).parent / 'typesetting' / 'golden' / 'model.yaml',
]


def _derived(node: Expression, spec: Spec) -> frozenset[str]:
    """The dims of *node* by the rules of the language reference, derived from the spec without reading ``dims``."""
    if isinstance(node, Constant):
        return frozenset()
    if isinstance(node, ParameterReference):
        return frozenset({**spec.parameters, **spec.given.parameters}[node.name].dims)
    if isinstance(node, VariableReference):
        return frozenset({**spec.variables, **spec.given.variables, **spec.given.expressions}[node.name].dims or ())
    if isinstance(node, Dual):
        return frozenset({**spec.constraints, **spec.given.constraints}[node.constraint].dims)
    if isinstance(node, ExpressionReference):
        return _derived(node.body, spec)
    if isinstance(node, Cases):
        return frozenset().union(*(_derived(r.value, spec) | frozenset(r.when.dims) for r in node.regions))
    if isinstance(node, Join):
        joined = _derived(node.operand, spec) - set(node.columns.joined_dims)
        return joined | set(node.columns.grouped_dims)
    if isinstance(node, Sum):
        return _derived(node.operand, spec) - {axis.dimension for axis in node.over if axis.column is None}
    if isinstance(node, Translate | WindowSum):
        return _derived(node.operand, spec)
    return frozenset().union(*(_derived(child, spec) for child in children(node)))


def _expressions(root: object) -> Iterator[Expression]:
    """Every expression node reachable from *root*, a program or any part of one, each once."""
    seen: set[int] = set()
    stack = [root]
    while stack:
        item = stack.pop()
        if id(item) in seen or isinstance(item, str | int | float | bool | None):
            continue
        seen.add(id(item))
        if isinstance(item, EXPRESSION_NODES):
            yield cast('Expression', item)
        if isinstance(item, Mapping):
            stack.extend(item.values())
        elif isinstance(item, tuple | list | frozenset):
            stack.extend(item)
        elif is_dataclass(item):
            stack.extend(getattr(item, f.name) for f in fields(item))


@pytest.mark.parametrize('path', EVERY_SPEC, ids=lambda path: str(path.relative_to(Path(__file__).parent.parent)))
def test_every_expression_node_states_its_dims_sorted_by_name(path):
    """A consumer read a node's dims by deriving them again, as the loader did to check them and then threw away."""
    spec = spec_of(path)
    for loaded in (spec, spec.expand()):
        nodes = list(_expressions(loaded.program))
        assert nodes, f'{path.name} lowers to no expression node'
        for node in nodes:
            derived = _derived(node, loaded)
            assert node.dims == tuple(sorted(derived)), (
                f'{type(node).__name__} in {path.name} states {node.dims}, and the rules give {sorted(derived)}, '
                f'sorted by name'
            )


#: Two operator faults, each in an entry of its own.
TWO_DIM_FAULTS = {
    'constraints.over_bus': {'dims': [], 'expression': 'sum(sum(p, over=bus), over=generator) <= 1'},
    'constraints.along_bus': {
        'dims': ['generator'],
        'expression': "shift(cost, along=snapshot, offset=1, edge='wrap') <= 1",
    },
}


@pytest.mark.parametrize(
    ('patch', 'error', 'listed'),
    [
        pytest.param(TWO_DIM_FAULTS, DimensionError, ['sum(over=bus)', 'shift(along=snapshot)'], id='two-dim-faults'),
        pytest.param(
            {**TWO_DIM_FAULTS, 'constraints.typo': {'dims': [], 'expression': 'sum(nothing) <= 1'}},
            SchemaError,
            ['sum(over=bus)', 'shift(along=snapshot)', "'nothing'"],
            id='and-a-name-nothing-declares',
        ),
        pytest.param(
            {
                'constraints.read': {
                    'dims': ['generator'],
                    'where': 'at(cost > 0, by=generator[bus])',
                    'expression': 'sum(p, over=snapshot) <= 1',
                }
            },
            DimensionError,
            ["joins on ['bus'], which the condition does not carry"],
            id='a-condition-read-through-a-dim-it-lacks',
        ),
    ],
)
def test_every_fault_resolution_meets_is_listed_under_the_class_of_what_is_wrong(patch, error, listed):
    """A dim fault met while a node was built was a `SchemaError`, and the same fault met later a `DimensionError`."""
    with pytest.raises(error) as raised:
        _spec(**patch)
    missing = [text for text in listed if text not in str(raised.value)]
    assert not missing, f'every fault is listed, not the first: {missing} are absent'


def _dims_tuples(root: object) -> Iterator[tuple[str, tuple[str, ...]]]:
    """Every ``dims`` and ``frame`` a program holds, at any depth, under the name of the class that holds it."""
    seen: set[int] = set()
    stack = [root]
    while stack:
        item = stack.pop()
        if id(item) in seen or isinstance(item, str | int | float | bool | None):
            continue
        seen.add(id(item))
        if isinstance(item, Mask | DimensionTable):
            yield type(item).__name__, item.dims
        if isinstance(item, Mapping):
            stack.extend(item.values())
        elif isinstance(item, tuple | list | frozenset):
            stack.extend(item)
        elif is_dataclass(item) and not isinstance(item, type):
            for f in fields(item):
                value = getattr(item, f.name)
                if f.name in ('dims', 'frame') and isinstance(value, tuple):
                    yield type(item).__name__, value
                else:
                    stack.append(value)


@pytest.mark.parametrize('path', SPECS, ids=lambda path: str(path.relative_to(EXAMPLES)))
def test_every_dims_of_the_program_is_sorted_by_name(path):
    spec = to_spec(path)
    for loaded in (spec, spec.expand()):
        found = list(_dims_tuples(loaded.program))
        assert found, f'{path.name} holds no dims'
        unsorted = [(holder, dims) for holder, dims in found if list(dims) != sorted(dims)]
        assert not unsorted, f'{path.name}: these dims are not sorted by name: {unsorted[:3]}'


# ---------------------------------------------------------------------------
# A dimension that is an alias of another: the same labels under a second name, so an entry is over them twice.
# ---------------------------------------------------------------------------


#: `g` twice: `from_g` is an alias of it, `link` a parameter over both, and a constraint reading the far end.
TWICE: dict[str, Any] = varied(
    SMALL_MODEL,
    **{
        'dimensions.from_g': {'alias': 'g'},
        'parameters.link': {'dims': ['from_g', 'g'], 'missing': 0},
        'constraints.inflow': {'dims': ['g'], 'expression': 'p == sum(link * at(p, by=from_g[g]), over=from_g)'},
    },
)


@pytest.mark.parametrize('fmt', ['markdown', 'latex', 'typst'])
def test_an_alias_prints_as_a_primed_index_over_the_same_set(fmt: str):
    """The read through the alias is the identity, so the far end prints at the primed index, not through a function."""
    out = typeset(to_spec(TWICE), fmt)
    assert "g'" in out, 'the alias is the index of g, primed'
    assert 'from_g(' not in out and 'g(' not in out.replace("g'", ''), 'the identity table prints no function'


@pytest.mark.parametrize(
    ('patch', 'message'),
    [
        pytest.param(
            {'dimensions.from_g': {'alias': 'g', 'dtype': 'int'}},
            "is an alias of 'g', and takes its dtype, labels and order from it. Delete dtype:, or set it on 'g'.",
            id='a-dtype-of-its-own',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'g', 'ordered': False}},
            'Delete ordered:',
            id='an-order-of-its-own',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'g', 'over': ['g']}},
            'Delete over:',
            id='members-of-its-own',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'nope'}},
            "Dimension 'from_g': alias: 'nope' is no declared dimension.",
            id='an-undeclared-dimension',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'from_g'}},
            "Dimension 'from_g': alias: 'from_g' is the dimension itself.",
            id='itself',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'g'}, 'dimensions.to_g': {'alias': 'from_g'}},
            "Dimension 'to_g': alias: 'from_g' is an alias of 'g' itself. Write alias: g.",
            id='an-alias-of-an-alias',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'g'}, 'mappings.from_g.h': {'dim': 'h'}},
            "mappings: 'from_g' is an alias of 'g', and an alias has no mappings of its own. Declare them on the "
            'dimension it is an alias of: mappings: g:.',
            id='a-mapping-under-the-alias',
        ),
    ],
)
def test_an_alias_that_says_more_or_less_than_its_dimension_is_refused(patch: dict[str, Any], message: str):
    with pytest.raises(LanguageError) as caught:
        to_spec(varied(SMALL_MODEL, **patch))
    assert message in str(caught.value)


@pytest.mark.parametrize(
    ('frame', 'expression', 'indexed'),
    [
        pytest.param(['g'], 'p == sum(sum(w, over=g), over=from_g, by=from_g[g])', "w_{g',g''}", id='under-g'),
        pytest.param(['from_g', 'g'], 'x == sum(sum(w, over=g), over=from_g)', "w_{g'',g'''}", id='under-both'),
        pytest.param(['from_g', 'g'], 'x == sum(sum(w, over=from_g), over=g)', "w_{g''',g''}", id='under-both-swapped'),
    ],
)
def test_a_sum_inside_an_entry_over_the_alias_takes_an_index_of_its_own(
    frame: list[str], expression: str, indexed: str
):
    """A sum over `g` inside a sum over its alias printed `w_{g',g'}`: its dummy took the alias's own index."""
    spec = to_spec(
        varied(
            SMALL_MODEL,
            **{
                'dimensions.from_g': {'alias': 'g'},
                'variables.w': {'dims': ['from_g', 'g']},
                'variables.x': {'dims': ['from_g', 'g']},
                'constraints.out': {'dims': frame, 'expression': expression},
            },
        )
    )
    assert indexed in typeset(spec, 'markdown'), 'each sum takes an index no dimension and no enclosing sum prints'


def test_a_condition_compares_the_label_an_alias_reads():
    """`from_g[g] == 'a'` was refused as a column of a dimension: a condition did not read the mapping the alias implies."""
    out = typeset(to_spec(varied(TWICE, **{'parameters.link.where': "from_g[g] == 'a'"})), 'markdown')
    assert "only where $`g' = " in out, 'the condition reads the label at the primed index'


# ---------------------------------------------------------------------------
# A dimension that lists its members under `over:`: what loads, what it implies, and what is refused.
# ---------------------------------------------------------------------------


#: The example of #1011: `connection` lists (unit, port) pairs, `trade` lists
#: two regions through an alias, and `active` is a sparse set with an ordered member.
MODEL: dict[str, Any] = {
    'dimensions': {
        'unit': {},
        'port': {},
        'bus': {},
        'region': {},
        'snapshot': {'dtype': 'int', 'ordered': True},
        'period': {'dtype': 'int', 'ordered': True},
        'connection': {'over': ['unit', 'port']},
        'from_region': {'alias': 'region'},
        'trade': {'over': ['from_region', 'region']},
        'active': {'over': ['unit', 'period'], 'missing': 'absent'},
    },
    'mappings': {'connection': {'bus': {'dim': 'bus'}}},
    'parameters': {
        'capacity': {'dims': ['unit']},
        'rating': {'dims': ['unit', 'port']},
        'tariff': {'dims': ['region']},
        'load': {'dims': ['bus', 'snapshot']},
    },
    'variables': {
        'flow': {'dims': ['connection', 'snapshot'], 'bounds': {'lower': 0}},
        'shipped': {'dims': ['trade'], 'bounds': {'lower': 0}},
    },
    'constraints': {
        'limit': {'dims': ['connection', 'snapshot'], 'expression': 'flow <= at(capacity, by=connection[unit])'},
        'balance': {
            'dims': ['bus', 'snapshot'],
            'expression': 'sum(flow, over=connection, by=connection[bus]) == load',
        },
    },
}


FRAGMENT: dict[str, Any] = {
    'dimensions': {'unit': {}, 'port': {}, 'connection': {'over': ['unit', 'port']}},
    'variables': {'flow': {'dims': ['connection']}},
}


def _refusal(**patch: Any) -> str:
    """The message `to_spec` refuses the model patched with, and it has to refuse."""
    with pytest.raises(LanguageError) as caught:
        to_spec(varied(MODEL, **patch))
    return str(caught.value)


def _constraint(expression: str, dims: list[str]) -> dict[str, Any]:
    return {'constraints.probe': {'dims': dims, 'expression': expression}}


def test_a_dimension_with_members_has_a_table_of_its_name():
    program = to_spec(MODEL).program
    connection = program.dimensions['connection']
    assert connection.over == ('port', 'unit'), 'members are sorted by name'
    assert connection.missing == 'absent', 'a tuple dimension is a sparse subset unless the file says refused'
    flat = DimensionTable((('port', 'port'), ('unit', 'unit'), ('bus', 'bus')), ('port', 'unit'), 'absent')
    assert program.dimension_tables['connection'] == DimensionTable(
        (('connection', 'connection'), ('bus', 'bus'), ('port', 'port'), ('unit', 'unit')), ('connection',), flat=flat
    ), (
        'the dimension table is keyed by the dimension, with a column per member and per mapping, and a view keyed by the members'
    )
    assert program.dimensions['trade'].over == ('from_region', 'region'), 'an alias lists one dimension twice'
    assert program.dimensions['unit'].over == (), 'a plain dimension has no members'


#: A second tuple dimension that shares `unit` with `connection`, and an entry over each.
SHARED_MEMBER: dict[str, Any] = {
    'dimensions.assignment': {'over': ['unit', 'period']},
    'mappings.connection.spare': {'dim': 'unit'},
    'variables.sent': {'dims': ['connection']},
    'variables.on': {'dims': ['assignment']},
}


def test_a_member_column_is_compared_with_a_column_of_a_mapping_keyed_alike():
    """Rule 2 of #1011: the implied dimension table is a mapping in a comparison of two columns, as on main."""
    constraint = {'dims': ['connection'], 'expression': 'sent <= 1', 'where': 'connection[unit] == connection[spare]'}
    spec = to_spec(varied(MODEL, **SHARED_MEMBER, **{'constraints.probe': constraint}))
    pair = DimensionTablePairComparison('connection', 'unit', 'connection', 'spare', '==', ('connection',))
    assert spec.program.constraints['probe'].where.atoms == (pair,)


def test_two_tuple_dimensions_compare_no_member_column():
    """Two mappings keyed over different dimensions compare nowhere, as on main: no entry is over both keys."""
    constraint = {'dims': ['connection'], 'expression': 'sent <= 1', 'where': 'connection[unit] == assignment[unit]'}
    message = _refusal(**SHARED_MEMBER, **{'constraints.probe': constraint})
    assert "keyed over different dimensions ('connection' by ['connection'], 'assignment' by ['assignment'])" in message
    assert 'Compare columns of one dimension, or of two with the same members' in message


@pytest.mark.parametrize(
    ('cases', 'fragment'),
    [
        pytest.param(
            {'same': 'connection[unit] == connection[spare]', 'apart': 'connection[unit] != connection[spare]'},
            None,
            id='a-comparison-and-its-complement',
        ),
        pytest.param(
            {'same': 'connection[unit] == connection[spare]', 'gas': "connection[unit] == 'gas'"},
            'connection[spare] vs connection[unit] is equal',
            id='a-comparison-and-a-label',
        ),
    ],
)
def test_a_case_tests_a_member_column_against_another_column(cases, fragment):
    """The exclusivity check reads the comparison as one fact per tuple: true, false, or a row missing."""
    entry = {
        'dims': ['connection'],
        'cases': {name: {'when': when, 'expression': 'sent'} for name, when in cases.items()},
        'otherwise': 0,
    }
    patch = {**SHARED_MEMBER, 'expressions.e': entry}
    if fragment is None:
        to_spec(varied(MODEL, **patch))
    else:
        assert fragment in _refusal(**patch)


def _entry(kind: str, dims: list[str]) -> dict[str, Any]:
    """An entry of *kind* over *dims*, its `where:` joining the two tuple dimensions where it has one."""
    where = 'connection[unit] == assignment[unit]'
    entries: dict[str, dict[str, Any]] = {
        'parameter': {'parameters.probe': {'dims': dims, 'where': where}},
        'variable': {'variables.probe': {'dims': dims, 'where': where}},
        'constraint': {'constraints.probe': {'dims': dims, 'expression': 'sent <= 1', 'where': where}},
        'named-expression': {'expressions.probe': {'dims': dims, 'expression': 'sent'}},
        'case': {
            'expressions.probe': {'dims': dims, 'cases': {'a': {'when': where, 'expression': 'sent'}}, 'otherwise': 0}
        },
        'piecewise': {
            'parameters.xs': {'dims': ['period']},
            'parameters.ys': {'dims': ['period']},
            'piecewise.probe': {'dims': dims, 'along': 'period', 'links': {'x': ['sent', 'xs'], 'y': ['on', 'ys']}},
        },
        'given-variable': {'given.variables.probe': {'dims': dims}},
    }
    return entries[kind]


_SPREAD_EACH = (
    'and spread each operand onto them: at(<operand>, by=assignment[period, unit]) and at(<operand>, '
    'by=connection[port, unit])'
)
_KEYED = 'with where: assignment[period, unit] AND connection[port, unit]'


@pytest.mark.parametrize(
    ('kind', 'rewrite'),
    [
        pytest.param('constraint', _SPREAD_EACH, id='constraint'),
        pytest.param('named-expression', _SPREAD_EACH, id='named-expression'),
        pytest.param('case', _SPREAD_EACH, id='case'),
        pytest.param('parameter', _KEYED, id='parameter'),
        pytest.param('variable', _KEYED, id='variable'),
        pytest.param('piecewise', _KEYED, id='piecewise'),
        pytest.param('given-variable', _KEYED, id='given-variable'),
    ],
)
def test_an_overlap_refusal_suggests_a_spread_only_to_an_entry_with_an_expression(kind, rewrite):
    """An entry without an expression has no operand to spread, so its join over the members is a `where:`."""
    message = _refusal(**SHARED_MEMBER, **_entry(kind, ['connection', 'assignment']))
    assert f'Write the entry over the members, dims: [period, port, unit], {rewrite}.' in message


#: `connection` and `assignment` share `unit`; `f` steps along `snapshot`, which `snap_unit` sends to a unit.
PAIRED: dict[str, Any] = varied(
    FRAGMENT,
    **{
        'dimensions.bus': {},
        'dimensions.period': {'dtype': 'int', 'ordered': True},
        'dimensions.snapshot': {'dtype': 'int', 'ordered': True},
        'dimensions.assignment': {'over': ['unit', 'period']},
        'mappings.snapshot.unit': {'dim': 'unit'},
        'variables.on': {'dims': ['assignment']},
        'variables.f': {'dims': ['connection', 'snapshot']},
    },
)

_DEPOT = {'dimensions.depot': {'over': ['unit', 'bus']}, 'variables.stock': {'dims': ['depot']}}


def _curve(along: str) -> dict[str, Any]:
    """A curve over `assignment` whose breakpoints are over *along*."""
    links = {'x': ['on', 'xs'], 'y': ['y', 'ys']}
    return {
        'parameters.xs': {'dims': [along]},
        'parameters.ys': {'dims': [along]},
        'variables.y': {'dims': ['assignment']},
        'piecewise.curve': {'dims': ['assignment'], 'along': along, 'links': links},
    }


@pytest.mark.parametrize(
    ('refused', 'fragment', 'rewrite'),
    [
        pytest.param(
            _constraint('flow + on <= 1', ['connection', 'assignment']),
            'dims: [period, port, unit], and spread each operand onto them: at(<operand>, by=assignment[period, unit]) '
            'and at(<operand>, by=connection[port, unit])',
            _constraint(
                'at(flow, by=connection[port, unit]) + at(on, by=assignment[period, unit]) <= 1',
                ['period', 'port', 'unit'],
            ),
            id='an-entry-over-the-members',
        ),
        pytest.param(
            {'variables.x': {'dims': ['connection', 'assignment']}},
            'connection_unit: {alias: unit} and connection: {over: [connection_unit, port]}',
            {
                'dimensions.connection_unit': {'alias': 'unit'},
                'dimensions.connection': {'over': ['connection_unit', 'port']},
                'variables.x': {'dims': ['connection', 'assignment']},
            },
            id='an-alias-of-the-shared-member',
        ),
        pytest.param(
            {'variables.x': {'dims': ['connection', 'assignment']}},
            _KEYED,
            {
                'dimensions.plugged': {'over': ['port', 'unit'], 'missing': 'absent'},
                'dimensions.busy': {'over': ['period', 'unit'], 'missing': 'absent'},
                'variables.x': {
                    'dims': ['period', 'port', 'unit'],
                    'where': 'plugged[port, unit] AND busy[period, unit]',
                },
            },
            id='a-variable-over-the-members-with-a-mapping-for-each',
        ),
        pytest.param(
            {'variables.x': {'dims': ['connection', 'assignment', 'unit']}},
            "If every pair is meant, leave 'unit' out, and let connection list its own alias",
            {
                'dimensions.connection_unit': {'alias': 'unit'},
                'dimensions.connection': {'over': ['connection_unit', 'port']},
                'variables.x': {'dims': ['connection', 'assignment']},
            },
            id='an-alias-of-the-shared-member-beside-the-member',
        ),
        pytest.param(
            {**_DEPOT, **_constraint('flow + on + stock <= 1', ['connection', 'assignment', 'depot'])},
            'dims: [bus, period, port, unit], and spread each operand onto them: at(<operand>, '
            'by=assignment[period, unit]), at(<operand>, by=connection[port, unit]) and at(<operand>, '
            'by=depot[bus, unit])',
            {
                **_DEPOT,
                **_constraint(
                    'at(flow, by=connection[port, unit]) + at(on, by=assignment[period, unit]) '
                    '+ at(stock, by=depot[bus, unit]) <= 1',
                    ['bus', 'period', 'port', 'unit'],
                ),
            },
            id='three-that-share-a-member-over-the-members',
        ),
        pytest.param(
            {**_DEPOT, 'variables.x': {'dims': ['connection', 'assignment', 'depot']}},
            'connection_unit: {alias: unit}, connection: {over: [connection_unit, port]}, depot_unit: '
            '{alias: unit} and depot: {over: [bus, depot_unit]}',
            {
                'dimensions.connection_unit': {'alias': 'unit'},
                'dimensions.connection': {'over': ['connection_unit', 'port']},
                'dimensions.depot_unit': {'alias': 'unit'},
                'dimensions.depot': {'over': ['bus', 'depot_unit']},
                'variables.x': {'dims': ['connection', 'assignment', 'depot']},
            },
            id='three-that-share-a-member-each-with-an-alias',
        ),
        pytest.param(
            {
                'dimensions.from_unit': {'alias': 'unit'},
                'dimensions.assignment': {'over': ['from_unit', 'period']},
                'dimensions.connection': {'over': ['from_unit', 'port']},
                'variables.x': {'dims': ['connection', 'assignment']},
            },
            'connection_from_unit: {alias: unit}',
            {
                'dimensions.from_unit': {'alias': 'unit'},
                'dimensions.connection_from_unit': {'alias': 'unit'},
                'dimensions.assignment': {'over': ['from_unit', 'period']},
                'dimensions.connection': {'over': ['connection_from_unit', 'port']},
                'variables.x': {'dims': ['connection', 'assignment']},
            },
            id='a-shared-member-that-is-an-alias',
        ),
        pytest.param(
            {'variables.x': {'dims': ['connection', 'unit']}},
            "Drop 'unit' from dims:",
            {'variables.x': {'dims': ['connection']}},
            id='a-dimension-beside-its-member',
        ),
        pytest.param(
            {'dimensions.from_unit': {'alias': 'unit'}, 'dimensions.pair': {'over': ['from_unit', 'from_unit']}},
            'from_from_unit: {alias: unit}, and list both: over: [from_from_unit, from_unit]',
            {
                'dimensions.from_unit': {'alias': 'unit'},
                'dimensions.from_from_unit': {'alias': 'unit'},
                'dimensions.pair': {'over': ['from_from_unit', 'from_unit']},
            },
            id='an-alias-twice-under-over',
        ),
        pytest.param(
            {
                'dimensions.from_unit': {'alias': 'unit'},
                'dimensions.pair': {'over': {'src': 'from_unit', 'dst': 'from_unit'}},
            },
            'src: {alias: unit}, dst: {alias: unit}, and list the names: over: [src, dst]',
            {
                'dimensions.src': {'alias': 'unit'},
                'dimensions.dst': {'alias': 'unit'},
                'dimensions.pair': {'over': ['src', 'dst']},
            },
            id='a-mapping-through-an-alias',
        ),
        pytest.param(
            {'dimensions.pair': {'over': {'unit': 'unit', 'port': 'port'}}},
            'not a mapping. List the dimensions: over: [unit, port].',
            {'dimensions.pair': {'over': ['unit', 'port']}},
            id='a-mapping-that-repeats-no-dimension',
        ),
        pytest.param(
            {'dimensions.c2': {'alias': 'connection'}},
            "Declare 'c2' with the same members instead: c2: {over: [port, unit]}.",
            {'dimensions.c2': {'over': ['port', 'unit']}},
            id='an-alias-of-a-dimension-with-members',
        ),
        pytest.param(
            _curve('period'),
            "Step along an alias of it, curve_period: {alias: period}, and declare the breakpoints over 'curve_period'.",
            {**_curve('curve_period'), 'dimensions.curve_period': {'alias': 'period'}},
            id='a-curve-along-a-member',
        ),
        pytest.param(
            {'expressions.e': 'sum(f, over=snapshot, by=snapshot[unit])'},
            "Sum 'connection' out of the operand first",
            {'expressions.e': 'sum(sum(f, over=connection), over=snapshot, by=snapshot[unit])'},
            id='a-join-that-adds-a-member-beside-its-dimension',
        ),
        pytest.param(
            {'objective': {'sense': 'minimize', 'expression': 'sum(flow * on)'}},
            'Spread each operand onto its members: at(on, by=assignment[period, unit]) and '
            'at(flow, by=connection[port, unit]).',
            {
                'objective': {
                    'sense': 'minimize',
                    'expression': 'sum(at(flow, by=connection[port, unit]) * at(on, by=assignment[period, unit]))',
                }
            },
            id='two-operands-that-share-a-member',
        ),
        pytest.param(
            _constraint('flow >= 0', ['unit', 'port']),
            'Spread the operand onto its members: at(flow, by=connection[port, unit]).',
            _constraint('at(flow, by=connection[port, unit]) >= 0', ['unit', 'port']),
            id='an-operand-over-the-dimension-in-an-entry-over-the-members',
        ),
        pytest.param(
            {'variables.w': {'dims': ['unit', 'port']}, **_constraint('w <= flow', ['unit', 'port'])},
            'The entry is over the members, so write at(flow, by=connection[port, unit]).',
            {
                'variables.w': {'dims': ['unit', 'port']},
                **_constraint('w <= at(flow, by=connection[port, unit])', ['unit', 'port']),
            },
            id='an-operand-over-the-dimension-meets-one-over-the-members',
        ),
        pytest.param(
            {
                'parameters.open': {'dims': ['connection'], 'dtype': 'bool'},
                'variables.w': {'dims': ['unit', 'port'], 'where': 'open'},
            },
            'Spread the operand onto its members: at(open, by=connection[port, unit]).',
            {
                'parameters.open': {'dims': ['connection'], 'dtype': 'bool'},
                'variables.w': {'dims': ['unit', 'port'], 'where': 'at(open, by=connection[port, unit])'},
            },
            id='a-where-over-the-dimension-on-an-entry-over-the-members',
        ),
        pytest.param(
            _constraint('at(flow, by=connection[unit]) >= 0', ['unit', 'port']),
            'List every member to spread the operand onto them: at(flow, by=connection[port, unit]).',
            _constraint('at(flow, by=connection[port, unit]) >= 0', ['unit', 'port']),
            id='a-spread-that-leaves-a-member-out',
        ),
        pytest.param(
            _constraint('at(flow, by=connection[unit]) >= 0', ['unit']),
            "To add up over ['port'], write sum(flow, over=connection, by=connection[unit]).",
            _constraint('sum(flow, over=connection, by=connection[unit]) >= 0', ['unit']),
            id='a-spread-that-leaves-a-member-out-summed',
        ),
    ],
)
def test_the_rewrite_a_refusal_suggests_loads(refused, fragment, rewrite):
    """A refusal that suggests a rewrite holds it out as one that loads."""
    with pytest.raises(LanguageError) as caught:
        to_spec(varied(PAIRED, **refused))
    assert fragment in str(caught.value)
    to_spec(varied(PAIRED, **rewrite)).expand()


def test_an_alias_per_side_opts_into_every_pair():
    """The allocation of #1011: each side lists its own alias of `region`, so the two share no member."""
    allocation = {
        'dimensions': {
            'region': {},
            'plant': {},
            'site': {},
            'supply_region': {'alias': 'region'},
            'demand_region': {'alias': 'region'},
            'supply': {'over': ['supply_region', 'plant']},
            'demand': {'over': ['demand_region', 'site']},
        },
        'variables': {'x': {'dims': ['supply', 'demand']}},
    }
    assert to_spec(allocation).program.variables['x'].dims == ('demand', 'supply')
    assert [note.subject for note in advice(allocation) if note.kind == 'never-an-axis'] == [], (
        'x reaches each member, and each alias the dimension it aliases'
    )


def test_tuple_dimensions_without_a_shared_member_share_an_entry():
    patch = {
        'dimensions.scenario_year': {'over': ['region', 'period']},
        'variables.probe': {'dims': ['connection', 'scenario_year']},
    }
    assert to_spec(varied(MODEL, **patch)).program.variables['probe'].dims == ('connection', 'scenario_year')


def test_a_sparse_set_with_an_ordered_member_is_read_at_a_tuple():
    """Rule 9 of #1011: `active` stays a dimension with members over (unit, period), and an entry over `connection` reads it with `at`."""
    built = {'dims': ['connection', 'period'], 'where': 'at(active[period, unit], by=connection[unit])'}
    spec = to_spec(varied(MODEL, **{'variables.built': built}))
    (atom,) = spec.program.variables['built'].where.atoms
    assert isinstance(atom, JoinedCondition)
    assert spec.program.variables['built'].where.dims == ('connection', 'period')


#: Two dimensions with members that share `unit`, and entries over each and over the members.
SPREAD: dict[str, Any] = varied(
    MODEL,
    **{
        'dimensions.assignment': {'over': ['unit', 'period']},
        'dimensions.side': {'alias': 'port'},
        'dimensions.link': {'over': ['unit', 'side']},
        'parameters.open': {'dims': ['connection'], 'dtype': 'bool'},
        'parameters.limit': {'dims': ['connection']},
        'variables.y': {'dims': ['assignment']},
        'variables.x': {'dims': ['connection', 'period']},
        'variables.w': {'dims': ['unit', 'port', 'snapshot']},
        'variables.on_link': {'dims': ['link']},
    },
)


@pytest.mark.parametrize(
    'by',
    [pytest.param('connection[unit, port]', id='as-declared'), pytest.param('connection[port, unit]', id='swapped')],
)
def test_at_spreads_an_operand_over_the_dimension_onto_its_members(by):
    """Rule 6 of #1011: `at` by every member of the dimension its operand is over was refused as a lookup that joins on what the operand lacks."""
    patch = _constraint(f'w <= at(flow, by={by})', ['unit', 'port', 'snapshot'])
    spread = to_spec(varied(SPREAD, **patch)).program.constraints['probe'].rhs
    assert isinstance(spread, Join)
    assert spread.dims == ('port', 'snapshot', 'unit'), 'the dimension goes and its members arrive'
    assert spread.columns.joined == ('connection',), 'the operand is matched on the tuple'
    assert spread.columns.grouped == ('port', 'unit'), 'every member arrives, sorted by role'
    assert spread.columns.axes == (), 'the members identify one tuple, so the join opens no axis to sum'


def test_a_sum_by_every_member_still_adds_up():
    """The sum is 0 where no tuple exists and the spread is absent there, so the two stay two programs."""
    patch = _constraint('w <= sum(flow, over=connection, by=connection[unit, port])', ['unit', 'port', 'snapshot'])
    summed = to_spec(varied(SPREAD, **patch)).program.constraints['probe'].rhs
    assert isinstance(summed, Sum)
    assert isinstance(summed.operand, Join)
    assert len(summed.operand.columns.axes) == 1, 'the sum closes the axis over the dimension'


def _curve(x: str, x_dims: list[str], by: str | None = None) -> dict[str, Any]:
    """A curve over `connection` whose link `x` reads *x* over `a`, which is over *x_dims*, walking *by* where given."""
    link = {'expression': x, 'values': 'xs'} | ({'by': by} if by else {})
    return {
        'parameters.xs': {'dims': ['period']},
        'parameters.ys': {'dims': ['period']},
        'variables.a': {'dims': x_dims},
        'variables.b': {'dims': ['connection']},
        'piecewise.curve': {'dims': ['connection'], 'along': 'period', 'links': {'x': link, 'y': ['b', 'ys']}},
    }


@pytest.mark.parametrize(
    ('expression', 'frame'),
    [
        pytest.param(
            'x <= at(at(y, by=assignment[unit, period]), by=connection[unit])',
            ['connection', 'period'],
            id='a-left-join-of-two-dimensions-that-share-a-member',
        ),
        pytest.param(
            'sum(at(flow, by=connection[unit, port]), over=port) >= 0',
            ['unit', 'snapshot'],
            id='a-sum-after-the-spread',
        ),
        pytest.param(
            "shift(at(flow, by=connection[unit, port]), along=snapshot, offset=1, edge='wrap') <= w",
            ['unit', 'port', 'snapshot'],
            id='a-shift-along-another-dimension',
        ),
        pytest.param(
            'y >= at(shift(at(y, by=assignment[unit, period]), along=period, offset=1), by=assignment[unit, period])',
            ['assignment'],
            id='a-shift-along-a-member-read-back-at-each-tuple',
        ),
    ],
)
def test_a_spread_loads_in_a_constraint(expression, frame):
    """Rule 6 of #1011: each of these was refused, as an `at` that joins on a member the operand lacks."""
    row = to_spec(varied(SPREAD, **_constraint(expression, frame))).program.constraints['probe']
    assert sorted_dims(row.lhs.dims, row.rhs.dims) == tuple(sorted(frame)), 'the row is over its dims: and no more'


@pytest.mark.parametrize(
    ('patch', 'read', 'dims'),
    [
        pytest.param(
            {'expressions.e': {'dims': ['side', 'unit'], 'expression': 'at(on_link, by=link[unit, side])'}},
            lambda program: program.expressions['e'].expression,
            ('side', 'unit'),
            id='an-alias-member-arrives-as-the-alias',
        ),
        pytest.param(
            {
                'expressions.e': {
                    'dims': ['from_region', 'region'],
                    'expression': 'at(shipped, by=trade[from_region, region])',
                }
            },
            lambda program: program.expressions['e'].expression,
            ('from_region', 'region'),
            id='one-dimension-twice-through-an-alias',
        ),
        pytest.param(
            {
                'expressions.e': {
                    'dims': ['unit', 'port', 'snapshot'],
                    'expression': 'at(flow, by=connection[unit, port])',
                }
            },
            lambda program: program.expressions['e'].expression,
            ('port', 'snapshot', 'unit'),
            id='a-named-expression',
        ),
        pytest.param(
            {
                'expressions.e': {'dims': ['connection', 'snapshot'], 'expression': '2 * flow'},
                'expressions.f': {
                    'dims': ['unit', 'port', 'snapshot'],
                    'expression': 'at(e, by=connection[unit, port])',
                },
            },
            lambda program: program.expressions['f'].expression,
            ('port', 'snapshot', 'unit'),
            id='a-named-expression-as-the-operand',
        ),
        pytest.param(
            {
                'expressions.e': {
                    'dims': ['unit', 'port', 'snapshot'],
                    'cases': {'open': {'when': 'at(open, by=connection[unit, port])', 'expression': 'w'}},
                    'otherwise': '0',
                }
            },
            lambda program: program.expressions['e'].expression,
            ('port', 'snapshot', 'unit'),
            id='one-case-and-otherwise',
        ),
        pytest.param(
            {'variables.w.bounds.upper': 'at(limit, by=connection[unit, port])'},
            lambda program: program.variables['w'].upper,
            ('port', 'unit'),
            id='a-bound',
        ),
        pytest.param(
            {'variables.w.where': 'at(open, by=connection[unit, port])'},
            lambda program: program.variables['w'].where,
            ('port', 'unit'),
            id='a-condition',
        ),
        pytest.param(
            {'variables.w.where': 'at(limit > 0, by=connection[port, unit])'},
            lambda program: program.variables['w'].where,
            ('port', 'unit'),
            id='a-comparison-in-a-condition',
        ),
        pytest.param(
            _curve('at(a, by=connection[unit, port])', ['unit', 'port']),
            lambda program: program.piecewise['curve'].links[0].expression,
            ('connection',),
            id='the-rewrite-of-a-piecewise-link-that-names-every-member',
        ),
        pytest.param(
            _curve('at(a, by=connection[unit])', ['unit']),
            lambda program: program.piecewise['curve'].links[0].expression,
            ('connection',),
            id='the-rewrite-of-a-piecewise-link-that-names-one-member',
        ),
    ],
)
def test_a_spread_loads_in_an_entry_that_is_no_constraint(patch, read, dims):
    """Rule 6 of #1011: a spread reads as a lookup does in every entry, and the rewrite a refused `by:` suggests loads."""
    assert read(to_spec(varied(SPREAD, **patch)).program).dims == dims, 'the entry is over the dims the reads bring'


@pytest.mark.parametrize(
    ('patch', 'error', 'fragments'),
    [
        pytest.param(
            _constraint('at(flow, by=connection[unit]) >= 0', ['unit', 'snapshot']),
            DimensionError,
            (
                "at(by=connection[unit]) lists ['unit'] of the members ['port', 'unit'] of 'connection'",
                'at(flow, by=connection[port, unit])',
                'sum(flow, over=connection, by=connection[unit])',
            ),
            id='a-partial-list',
        ),
        pytest.param(
            {'variables.w.where': 'at(open, by=connection[port])'},
            DimensionError,
            (
                "Variable 'w': at(by=connection[port]) lists ['port'] of the members ['port', 'unit']",
                'at(<operand>, by=connection[port, unit])',
            ),
            id='a-partial-list-in-a-condition',
        ),
        pytest.param(
            _constraint('w <= flow', ['unit', 'port', 'snapshot']),
            DimensionError,
            (
                "w is over 'port' and 'unit', the members of 'connection', and flow is over 'connection'",
                'The entry is over the members, so write at(flow, by=connection[port, unit])',
            ),
            id='an-operand-over-every-member-meets-the-dimension',
        ),
        pytest.param(
            _constraint('flow >= 0', ['unit', 'port', 'snapshot']),
            DimensionError,
            ("carries dims ['connection'] that are not in its dims", 'at(flow, by=connection[port, unit])'),
            id='a-constraint-over-the-members-reads-the-dimension',
        ),
        pytest.param(
            {'expressions.e': {'dims': ['unit', 'port', 'snapshot'], 'expression': '2 * flow'}},
            DimensionError,
            ("the body carries dims ['connection']", 'at(flow, by=connection[port, unit])'),
            id='a-named-expression-over-the-members-reads-the-dimension',
        ),
        pytest.param(
            {'variables.w.bounds.upper': 'limit'},
            DimensionError,
            ("parameter 'limit' has dims ['connection'] outside", 'at(limit, by=connection[port, unit])'),
            id='a-bound-over-the-dimension',
        ),
        pytest.param(
            {'variables.w.where': 'open'},
            DimensionError,
            ("reads dims ['connection'] outside the declared dims", 'at(open, by=connection[port, unit])'),
            id='a-where-over-the-dimension',
        ),
        pytest.param(
            _curve('a', ['unit', 'port'], 'connection[unit, port]'),
            DimensionError,
            (
                "piecewise 'curve' link 'x': by: connection[unit, port] names members of 'connection'",
                'at(<expression>, by=connection[unit, port])',
            ),
            id='a-piecewise-link-that-walks-every-member',
        ),
        pytest.param(
            _curve('a', ['unit'], 'connection[unit]'),
            DimensionError,
            (
                "piecewise 'curve' link 'x': by: connection[unit] names members of 'connection'",
                'at(<expression>, by=connection[unit])',
            ),
            id='a-piecewise-link-that-walks-one-member',
        ),
        pytest.param(
            _curve('a', ['connection'], 'connection[connection]'),
            SchemaError,
            ("at(by=connection[connection]) names ['connection'], a key column of 'connection'",),
            id='a-piecewise-link-that-walks-the-key',
        ),
        pytest.param(
            _constraint('at(flow, by=connection[bus]) >= 0', ['bus', 'snapshot']),
            DimensionError,
            ("at(by=connection[bus]) joins on ['bus']", 'use sum() instead'),
            id='a-mapping-keyed-by-the-dimension-is-no-spread',
        ),
        pytest.param(
            _constraint(
                "shift(at(flow, by=connection[unit, port]), along=connection, offset=1, edge='wrap') >= 0",
                ['unit', 'port', 'snapshot'],
            ),
            SchemaError,
            ("shift(along=connection) reads the order of 'connection'",),
            id='a-shift-along-the-dimension',
        ),
    ],
)
def test_a_spread_that_does_not_load_is_refused_with_the_rewrite(patch, error, fragments):
    """A refusal names the rewrite, and its class says whether a dim rule refused it."""
    with pytest.raises(LanguageError) as caught:
        to_spec(varied(SPREAD, **patch))
    assert type(caught.value) is error, f'{error.__name__}, the class a dim rule or the language raises here'
    for fragment in fragments:
        assert fragment in str(caught.value), f'the refusal says {fragment!r}'


def _stray(**entry: Any) -> dict[str, Any]:
    """*entry* beside `on` and `lim`, over `connection` and `snapshot`, and `v`, a variable over the members."""
    return {
        'parameters.on': {'dims': ['connection', 'snapshot'], 'dtype': 'bool'},
        'parameters.lim': {'dims': ['connection', 'snapshot']},
        'variables.v': {'dims': ['unit', 'port']},
        **entry,
    }


@pytest.mark.parametrize(
    ('patch', 'message'),
    [
        pytest.param(
            _stray(**_constraint('flow >= 0', ['unit', 'port'])),
            "Constraint 'probe': the expression carries dims ['connection', 'snapshot'] that are not in its dims: "
            "['port', 'unit']. Add them to dims:, or sum them out.",
            id='a-constraint',
        ),
        pytest.param(
            _stray(**{'expressions.e': {'dims': ['unit', 'port'], 'expression': '2 * flow'}}),
            "Named expression 'e': the body carries dims ['connection', 'snapshot'] outside the dims: ['port', "
            "'unit']. Add them to dims:, or take them out of the body.",
            id='a-named-expression',
        ),
        pytest.param(
            _stray(**{'variables.v.bounds.upper': 'lim'}),
            "Variable 'v': bounds.upper parameter 'lim' has dims ['connection', 'snapshot'] outside the variable's "
            "dims ['port', 'unit']. Declare 'lim' over the variable's dims.",
            id='a-bound',
        ),
        pytest.param(
            _stray(**{'variables.v.where': 'on'}),
            "Variable 'v': where-parameter 'on' reads dims ['connection', 'snapshot'] outside the declared dims "
            "['port', 'unit']. Add them to dims:, or test a name over the declared dims.",
            id='a-where',
        ),
    ],
)
def test_no_spread_is_suggested_where_a_dimension_would_stay_outside(patch, message):
    """A spread brings the members of one dimension, so it is the rewrite only where that dimension is all that is outside."""
    with pytest.raises(DimensionError) as caught:
        to_spec(varied(SPREAD, **patch))
    assert str(caught.value) == message


_CASES = {'dims': ['unit', 'port', 'snapshot'], 'otherwise': '0'}


def test_cases_that_both_admit_a_spread_condition_are_refused_with_the_tuple():
    cases = {
        'open': {'when': 'at(open, by=connection[unit, port])', 'expression': 'w'},
        'wide': {'when': 'w_on', 'expression': '2 * w'},
    }
    patch = {
        'parameters.w_on': {'dims': ['unit', 'port'], 'dtype': 'bool'},
        'expressions.e': {**_CASES, 'cases': cases},
    }
    with pytest.raises(SchemaError) as caught:
        to_spec(varied(SPREAD, **patch))
    assert (
        "cases 'open' and 'wide' both claim the value where open through connection[port, unit] is true, w_on is true."
        in str(caught.value)
    )


@pytest.mark.parametrize(
    ('patch', 'fragments'),
    [
        pytest.param(
            {'dimensions.pair': {'over': ['connection', 'bus']}},
            (
                "Dimension 'pair' lists 'connection' under 'over:', and 'connection' has members of its own",
                "over: ['bus', 'port', 'unit']",
            ),
            id='a-tuple-dimension-as-a-member',
        ),
        pytest.param(
            {'dimensions.pair': {'over': ['unit', 'nope']}},
            ("Dimension 'pair' references undeclared dimension 'nope'",),
            id='an-undeclared-member',
        ),
        pytest.param(
            {'dimensions.connection.ordered': True},
            (
                'dimensions.connection',
                '`ordered: true`',
                'orders no dimension with members',
                "over ['port', 'unit']",
                'where:',
            ),
            id='ordered',
        ),
        pytest.param(
            {'dimensions.connection.one_of': ['a']},
            ('dimensions.connection', '`one_of:`', 'the label is the tuple of its members', 'one_of: of a member'),
            id='one-of',
        ),
        pytest.param(
            {'dimensions.connection.dtype': 'str'},
            ('dimensions.connection', '`dtype:`', 'the label is the tuple of its members', 'dtype: of a member'),
            id='dtype',
        ),
        pytest.param(
            {'dimensions.bus.missing': 'refused'},
            ('dimensions.bus', '`missing:`', 'without `over:`', 'Delete `missing:`'),
            id='missing-without-members',
        ),
        pytest.param(
            {'dimensions.connection.missing': 0},
            ('missing: 0 on a dimension', 'takes absent or refused'),
            id='missing-is-a-number',
        ),
        pytest.param(
            {'dimensions.connection.over': []},
            ('dimensions.connection.over', 'lists no member', 'leave `over:` out'),
            id='no-member',
        ),
        pytest.param(
            {'dimensions.trade.over': {'from_region': 'region', 'region': 'region'}},
            (
                'dimensions.trade.over',
                'takes a list of dimensions, not a mapping. Name each member that repeats a dimension as an alias '
                'of it under dimensions:, from_region: {alias: region}, and list the names: '
                'over: [from_region, region].',
            ),
            id='a-mapping-of-members',
        ),
        pytest.param(
            {'dimensions.pair': {'over': ['region', 'region']}},
            (
                "Dimension 'pair' lists 'region' twice under 'over:'. Declare an alias of it under dimensions:, "
                'from_region: {alias: region}, and list both: over: [from_region, region].',
            ),
            id='a-dimension-twice',
        ),
        pytest.param(
            {'dimensions.pair': {'over': ['nope', 'nope']}},
            (
                "Dimension 'pair' references undeclared dimension 'nope'.",
                "Dimension 'pair' lists 'nope' twice under 'over:'. Declare an alias of it under dimensions:, "
                'from_nope: {alias: nope}, and list both: over: [from_nope, nope].',
            ),
            id='an-undeclared-dimension-twice',
        ),
        pytest.param(
            {'mappings.connection.unit': {'dim': 'unit'}},
            (
                "Mapping 'connection[unit]' has the name of a member of 'connection', and connection[unit] already reads the member.",
            ),
            id='a-mapping-named-after-a-member',
        ),
        pytest.param(
            _constraint("shift(flow, along=connection, offset=1, edge='wrap') >= 0", ['connection', 'snapshot']),
            (
                "shift(along=connection) reads the order of 'connection'",
                'orders no dimension with members',
                "over ['port', 'unit']",
            ),
            id='shift',
        ),
        pytest.param(
            _constraint('sum_back(flow, along=connection, window=2) >= 0', ['connection', 'snapshot']),
            (
                "sum_back(along=connection) reads the order of 'connection'",
                'orders no dimension with members',
                'with `where: "connection[port, unit]"`',
            ),
            id='sum-back',
        ),
        pytest.param(
            {'variables.flow.where': 'position(connection) == 0'},
            ("position(connection) reads the order of 'connection'", 'orders no dimension with members'),
            id='position',
        ),
        pytest.param(
            {
                'parameters.xs': {'dims': ['connection']},
                'parameters.ys': {'dims': ['connection']},
                'variables.x': {'dims': []},
                'variables.y': {'dims': []},
                'piecewise.curve': {'dims': [], 'along': 'connection', 'links': {'x': ['x', 'xs'], 'y': ['y', 'ys']}},
            },
            (
                "piecewise 'curve': along: connection reads the order of 'connection'",
                'orders no dimension with members',
            ),
            id='piecewise',
        ),
        pytest.param(
            {
                'variables.flow.bounds.upper': 1,
                'sos.pick': {'variable': 'flow', 'along': 'connection', 'type': 2},
            },
            ("Sos 'pick': type: 2 along connection reads the order of 'connection'", "over ['port', 'unit']"),
            id='sos-of-type-2',
        ),
        pytest.param(
            _constraint('sum(flow, over=unit) >= 0', ['connection', 'snapshot']),
            (
                "'unit' is a member of 'connection'",
                'sum(flow, over=connection, by=connection[port])',
            ),
            id='over-names-a-member',
        ),
        pytest.param(
            _constraint('sum(flow, over=unit, by=connection[port]) >= 0', ['port', 'snapshot']),
            ("over=unit names a member of 'connection'", 'sum(flow, over=connection, by=connection[port])'),
            id='over-names-a-member-beside-by',
        ),
        pytest.param(
            _constraint('sum(flow, over=unit, by=connection[bus]) >= 0', ['bus', 'snapshot']),
            (
                "over=unit names a member of 'connection', which is one dimension here",
                'over=connection, by=connection[bus]',
            ),
            id='over-names-a-member-beside-a-mapping',
        ),
        pytest.param(
            _constraint('sum(flow, over=[unit, port]) >= 0', ['snapshot']),
            ("'unit' is a member of 'connection'", 'Write sum(flow, over=connection).'),
            id='over-names-every-member',
        ),
        pytest.param(
            _constraint('sum(shipped, over=region) >= 0', ['trade']),
            ("'region' is a member of 'trade'", 'Write sum(shipped, over=trade, by=trade[from_region]).'),
            id='over-names-a-member-beside-its-alias',
        ),
        pytest.param(
            _constraint('flow <= capacity', ['connection', 'snapshot']),
            (
                "capacity is over 'unit', a member of 'connection', and flow is over 'connection'",
                "The entry is over 'connection', so write at(capacity, by=connection[unit])",
            ),
            id='a-member-operand-meets-the-tuple',
        ),
        pytest.param(
            _constraint('flow <= capacity', ['unit', 'snapshot']),
            ("flow is over 'connection'", 'sum(flow, over=connection, by=connection[unit])'),
            id='a-member-operand-meets-the-tuple-in-a-frame-over-the-member',
        ),
        pytest.param(
            {'objective': {'sense': 'minimize', 'expression': 'sum(flow * capacity)'}},
            (
                "The objective: capacity is over 'unit', a member of 'connection', and flow is over 'connection'",
                'at(capacity, by=connection[unit])',
            ),
            id='a-member-operand-meets-the-tuple-in-a-product',
        ),
        pytest.param(
            _constraint('sum(flow * capacity, over=unit) <= 1', ['connection', 'snapshot']),
            ("flow is over 'connection'", 'at(capacity, by=connection[unit])'),
            id='a-member-operand-meets-the-tuple-under-a-sum',
        ),
        pytest.param(
            {'assumptions.a': 'at(rating, by=connection[unit, port]) > capacity'},
            (
                "Assumption 'a': capacity is over 'unit', a member of 'connection', and at(rating, by=connection[port, unit]) is over 'connection'",
            ),
            id='a-member-operand-meets-the-tuple-in-an-assumption',
        ),
        pytest.param(
            {
                'parameters.xs': {'dims': ['period']},
                'parameters.ys': {'dims': ['period']},
                'variables.y': {'dims': ['connection']},
                'piecewise.curve': {
                    'dims': ['connection'],
                    'along': 'period',
                    'links': {'x': ['y', 'xs'], 'y': ['y', 'ys']},
                    'where': 'at(rating, by=connection[unit, port]) > capacity',
                },
            },
            (
                "piecewise 'curve' where: capacity is over 'unit', a member of 'connection', and at(rating, by=connection[port, unit]) is over 'connection'",
            ),
            id='a-member-operand-meets-the-tuple-in-a-piecewise-where-its-assumptions-repeat',
        ),
        pytest.param(
            {'variables.flow.where': 'at(rating, by=connection[unit, port]) > capacity'},
            (
                "Variable 'flow': capacity is over 'unit', a member of 'connection', and at(rating, by=connection[port, unit]) is over 'connection'",
            ),
            id='a-member-operand-meets-the-tuple-in-a-condition',
        ),
        pytest.param(
            {'expressions.e': {'dims': ['unit'], 'expression': '2 * capacity'}}
            | _constraint('flow <= e', ['connection', 'snapshot']),
            ('at(e, by=connection[unit])',),
            id='a-named-expression-over-a-member-meets-the-tuple',
        ),
        pytest.param(
            {'expressions.e': {'dims': ['connection', 'snapshot'], 'expression': 'capacity'}},
            ("the body carries dims ['unit']", 'at(capacity, by=connection[unit])'),
            id='a-named-expression-body-over-a-member',
        ),
        pytest.param(
            {
                'expressions.e': {
                    'dims': ['connection', 'snapshot'],
                    'cases': {'a': {'when': "connection[unit] == 'u'", 'expression': 'capacity'}},
                    'otherwise': 'flow',
                }
            },
            ("the value carries dims ['unit']", 'at(capacity, by=connection[unit])'),
            id='a-case-value-over-a-member',
        ),
        pytest.param(
            {'variables.u': {'dims': ['unit']}} | _constraint('u <= 1', ['connection']),
            ("carries dims ['unit'] that are not in its dims", 'at(u, by=connection[unit])'),
            id='a-constraint-over-a-member-its-dims-lack',
        ),
        pytest.param(
            {'variables.flow.bounds.upper': 'capacity'},
            ("parameter 'capacity' has dims ['unit'] outside", 'at(capacity, by=connection[unit])'),
            id='a-bound-over-a-member',
        ),
        pytest.param(
            {'variables.flow.where': 'capacity > 0'},
            ("reads dims ['unit'] outside the declared dims", 'at(capacity, by=connection[unit])'),
            id='a-where-over-a-member',
        ),
        pytest.param(
            {'variables.flow.where': "connection == 'a'"},
            ("'connection' lists its members", 'no label to compare', "connection[port] == 'a'"),
            id='a-label-comparison',
        ),
        pytest.param(
            {'variables.flow.where': 'connection'},
            ('a bare dimension name is true at every coordinate', 'where: "connection[port] == \'...\'"'),
            id='a-bare-dimension-with-members',
        ),
        pytest.param(
            {**SHARED_MEMBER, 'objective': {'sense': 'minimize', 'expression': 'sum(sent * on)'}},
            ("The objective: sent * on is over 'assignment' and 'connection', which share 'unit'.",),
            id='two-tuple-dimensions-that-share-a-member-meet-in-the-objective',
        ),
        pytest.param(
            {**SHARED_MEMBER, 'expressions.e': 'sent * on'},
            ("Named expression 'e': sent * on is over 'assignment' and 'connection', which share 'unit'.",),
            id='two-tuple-dimensions-that-share-a-member-meet-in-a-named-expression',
        ),
        pytest.param(
            {**SHARED_MEMBER, **_constraint('sum(sent * on, over=assignment) <= 1', ['connection'])},
            ("Constraint 'probe': sent * on is over 'assignment' and 'connection', which share 'unit'.",),
            id='two-tuple-dimensions-that-share-a-member-meet-under-a-sum',
        ),
        pytest.param(
            {
                'mappings.snapshot.unit': {'dim': 'unit'},
                'expressions.e': 'sum(flow, over=snapshot, by=snapshot[unit])',
            },
            (
                "Named expression 'e': sum(by=snapshot[unit]) is over 'connection' and its member 'unit', so the "
                'expression would pair every connection with every unit.',
            ),
            id='a-join-adds-a-member-beside-the-tuple',
        ),
        pytest.param(
            {
                **SHARED_MEMBER,
                **_constraint(
                    'shift(flow, along=snapshot, offset=1, within=connection[unit]) >= 0', ['connection', 'snapshot']
                ),
            },
            ("shift(within=connection[unit]) reads the order of 'connection'", 'orders no dimension with members'),
            id='within-through-the-dimension',
        ),
        pytest.param(
            {'dimensions.c2': {'alias': 'connection'}},
            ("Dimension 'c2': alias: 'connection' is a dimension with members.",),
            id='an-alias-of-a-dimension-with-members',
        ),
        pytest.param(
            {
                **SHARED_MEMBER,
                'parameters.xs': {'dims': ['period']},
                'parameters.ys': {'dims': ['period']},
                'piecewise.curve': {
                    'dims': ['assignment'],
                    'along': 'period',
                    'links': {'x': ['on', 'xs'], 'y': ['on', 'ys']},
                },
            },
            (
                "piecewise 'curve': along: 'period' is a member of 'assignment' in dims:, so the curve would pair "
                'every assignment with every period. Step along an alias of it, curve_period: {alias: period}, and '
                "declare the breakpoints over 'curve_period'.",
            ),
            id='a-curve-along-a-member-of-its-dimension',
        ),
        pytest.param(
            {'dimensions.ring': {'over': ['loop', 'unit']}, 'dimensions.loop': {'over': ['ring', 'port']}},
            ("Dimension 'ring' lists 'loop'", "over: ['port', 'unit']"),
            id='two-dimensions-as-members-of-each-other',
        ),
    ],
)
def test_what_a_tuple_dimension_does_not_take_is_refused_with_the_rewrite(patch, fragments):
    message = _refusal(**patch)
    for fragment in fragments:
        assert fragment in message


@pytest.mark.parametrize(
    'connection',
    [
        pytest.param({'over': ['unit']}, id='other-members'),
        pytest.param({'over': ['unit', 'port'], 'missing': 'refused'}, id='other-missing'),
        pytest.param({}, id='no-members'),
    ],
)
def test_fragments_that_disagree_on_the_members_are_refused(connection):
    other = {
        'dimensions': {'port': {}, 'unit': {}, 'connection': connection},
        'variables': {'loss': {'dims': ['connection']}},
    }
    with pytest.raises(LanguageError, match=r"say different things about the dimension 'connection'") as raised:
        merge([FRAGMENT, other])
    assert 'Make the two identical' in str(raised.value)


def test_a_patch_cannot_change_the_members():
    with pytest.raises(LanguageError, match=r"declares the dimension 'connection'"):
        override(FRAGMENT, [{'dimensions': {'connection': {'over': ['unit']}}}])


def test_rename_reaches_the_members_and_the_implied_table():
    renamed = rename(MODEL, {'unit': 'plant', 'connection': 'link', 'region': 'zone'})
    assert renamed.dimensions['link'].over == ('plant', 'port')
    assert renamed.dimensions['trade'].over == ('from_region', 'zone'), 'an alias member keeps its name'
    assert renamed.constraints['limit'].expression == 'flow <= at(capacity, by=link[plant])'
    assert rename(renamed, {'plant': 'unit', 'link': 'connection', 'zone': 'region'}) == to_spec(MODEL)


# --- the flat view: an entry over the members reads the dimension table by its members ---

#: `flow` lists `unit` and `port` apart, and `connection` says which pairs exist.
FLAT: dict[str, Any] = {
    'dimensions': {
        'unit': {},
        'port': {},
        'bus': {},
        'area': {},
        'snapshot': {'dtype': 'int', 'ordered': True},
        'connection': {'over': ['unit', 'port'], 'missing': 'absent'},
    },
    'mappings': {
        'connection': {'bus': {'dim': 'bus'}, 'backup': {'dim': 'bus', 'missing': 'absent'}},
        'snapshot': {'season': {'dim': 'area'}},
    },
    'parameters': {'load': {'dims': ['bus', 'snapshot']}, 'cap': {'dims': ['bus']}},
    'variables': {
        'flow': {'dims': ['unit', 'port', 'snapshot'], 'where': 'connection[port, unit]', 'bounds': {'lower': 0}}
    },
    'constraints': {
        'balance': {
            'dims': ['bus', 'snapshot'],
            'expression': 'sum(flow, over=[unit, port], by=connection[bus]) == load',
        },
    },
}
_PAIRS = ['unit', 'port', 'snapshot']


def _flat_probe(expression: str, dims: list[str], **keys: Any) -> dict[str, Any]:
    return varied(FLAT, **{'constraints.probe': {'dims': dims, 'expression': expression, **keys}})


@pytest.mark.parametrize(
    ('where', 'fragment'),
    [
        pytest.param(
            'connection', "'connection' is a dimension with members, and its bare name is one label of it", id='bare'
        ),
        pytest.param('not connection', 'its bare name is one label of it', id='bare-under-not'),
        pytest.param('connection[unit]', "'connection[unit]' names 'unit', and a test of the tuples", id='one-member'),
        pytest.param('connection[unit, bus]', "names 'unit' and 'bus'", id='a-member-beside-a-mapping'),
        pytest.param('connection[unit, port, unit]', "names 'unit', 'port' and 'unit'", id='a-member-twice'),
    ],
)
def test_a_test_of_the_tuples_names_every_member_and_its_rewrite_loads(where, fragment):
    """A tuple is one label of the dimension, so an entry over the members reaches the tuples only by naming them."""
    with pytest.raises(LanguageError) as caught:
        to_spec(_flat_probe('flow <= 1', _PAIRS, where=where))
    message = str(caught.value)
    assert fragment in message
    assert message.rstrip('".').endswith('connection[port, unit]'), (
        'the refusal ends in the test that names every member'
    )
    rewritten = where.replace(where.removeprefix('not '), 'connection[port, unit]')
    assert to_spec(_flat_probe('flow <= 1', _PAIRS, where=rewritten)).program.constraints['probe'].where is not None


@pytest.mark.parametrize(
    ('dims', 'where', 'rewrite'),
    [
        pytest.param(['unit'], 'connection[unit]', 'count(connection[port, unit], over=port) >= 1', id='one-member'),
        pytest.param(
            ['unit'], 'connection[port, unit]', 'count(connection[port, unit], over=port) >= 1', id='every-member'
        ),
        pytest.param(
            ['snapshot'],
            'connection[port, unit]',
            'count(connection[port, unit], over=[port, unit]) >= 1',
            id='no-member',
        ),
    ],
)
def test_a_test_of_the_tuples_in_an_entry_short_of_a_member_suggests_a_count_that_loads(dims, where, rewrite):
    """The refusal suggests a rewrite that loads, rather than a test of the tuples the entry is not over."""
    with pytest.raises(LanguageError) as caught:
        to_spec(varied(FLAT, **{'variables.half': {'dims': dims, 'where': where}}))
    assert str(caught.value).rstrip('.').endswith(rewrite), 'the refusal ends in the count over the missing members'
    spec = to_spec(varied(FLAT, **{'variables.half': {'dims': dims, 'where': rewrite}}))
    assert spec.program.variables['half'].where is not None


@pytest.mark.parametrize(
    ('patch', 'fragments'),
    [
        pytest.param(
            {'constraints.probe': {'dims': _PAIRS, 'expression': 'flow <= at(cap, by=connection[bus])'}},
            (
                "flow is over 'port' and 'unit', the members of 'connection', and at(cap, by=connection[bus]) is "
                "over 'connection'",
                'The entry is over the members, so write at(at(cap, by=connection[bus]), by=connection[port, unit]).',
            ),
            id='at-lands-on-the-dimension',
        ),
        pytest.param(
            {'constraints.probe': {'dims': _PAIRS, 'expression': 'flow <= 1', 'where': "connection[unit] == 'gas'"}},
            ("'unit' is a key column of 'connection' here", 'Compare the coordinate itself, unit == <label>'),
            id='a-member-column-in-a-frame-over-the-members',
        ),
        pytest.param(
            {'variables.half': {'dims': ['unit'], 'where': 'connection[port, unit]'}},
            ("'connection[port, unit]' reads 'port', which the entry is not over", 'Add it to dims:'),
            id='a-frame-over-one-member-only',
        ),
        pytest.param(
            {'constraints.probe': {'dims': ['snapshot'], 'expression': 'sum(flow, over=connection) >= 0'}},
            (
                "sum(over=connection) but the expression has only the dims ['port', 'snapshot', 'unit']",
                'Write sum(flow, over=[port, unit]).',
            ),
            id='a-sum-over-the-dimension-of-an-operand-over-the-members',
        ),
        pytest.param(
            {'variables.sent': {'dims': ['connection', 'unit']}},
            ("lists 'connection' and its member 'unit' in dims:", "Drop 'unit' from dims:"),
            id='an-entry-over-the-dimension-and-a-member',
        ),
        pytest.param(
            {'variables.sent': {'dims': ['connection'], 'where': 'connection'}},
            ('a bare dimension name is true at every coordinate',),
            id='the-bare-dimension-in-a-frame-over-it',
        ),
        pytest.param(
            {'variables.sent': {'dims': ['connection'], 'where': 'connection[port, unit]'}},
            ("'connection[port, unit]' is true at every coordinate of an entry over 'connection'. Remove it.",),
            id='the-members-named-in-a-frame-over-the-dimension',
        ),
    ],
)
def test_what_the_flat_view_does_not_take_is_refused_with_the_rewrite(patch, fragments):
    with pytest.raises(LanguageError) as caught:
        to_spec(varied(FLAT, **patch))
    for fragment in fragments:
        assert fragment in str(caught.value)


_MEETS = "flow is over 'port' and 'unit', the members of 'connection', and"
_MEETS_UNIT = "capacity is over 'unit', a member of 'connection', and flow is over 'connection'."


@pytest.mark.parametrize(
    ('model', 'patch', 'message'),
    [
        pytest.param(
            FLAT,
            _constraint('flow <= at(cap, by=connection[bus])', _PAIRS),
            f"Constraint 'probe': {_MEETS} at(cap, by=connection[bus]) is over 'connection'. The entry is over the "
            'members, so write at(at(cap, by=connection[bus]), by=connection[port, unit]).',
            id='an-entry-over-the-members',
        ),
        pytest.param(
            varied(FLAT, **{'variables.sent': {'dims': ['connection', 'snapshot']}}),
            _constraint('sent <= flow', ['connection', 'snapshot']),
            f"Constraint 'probe': {_MEETS} sent is over 'connection'. The entry is over 'connection', so write "
            'at(flow, by=connection[port, unit]).',
            id='an-entry-over-the-dimension',
        ),
        pytest.param(
            varied(FLAT, **{'parameters.rating': {'dims': ['unit', 'port']}}),
            {
                'constraints.probe': {
                    'dims': _PAIRS,
                    'expression': 'flow >= 0',
                    'where': 'rating <= at(cap, by=connection[bus])',
                }
            },
            "Constraint 'probe': rating is over 'port' and 'unit', the members of 'connection', and "
            "at(cap, by=connection[bus]) is over 'connection'. The entry is over the members, so write "
            'at(at(cap, by=connection[bus]), by=connection[port, unit]).',
            id='a-where-over-the-members',
        ),
        pytest.param(
            MODEL,
            _constraint('flow <= capacity', ['unit', 'snapshot']),
            f"Constraint 'probe': {_MEETS_UNIT} The entry is over the member, so write "
            'sum(flow, over=connection, by=connection[unit]).',
            id='an-entry-over-one-member',
        ),
        pytest.param(
            MODEL,
            {'objective': {'sense': 'minimize', 'expression': 'sum(flow * capacity)'}},
            f"The objective: {_MEETS_UNIT} If the entry is over 'unit', write "
            "sum(flow, over=connection, by=connection[unit]). If it is over 'connection', write "
            'at(capacity, by=connection[unit]).',
            id='the-objective-has-no-entry-dims',
        ),
    ],
)
def test_where_two_operands_meet_the_refusal_gives_the_rewrite_for_the_entry(model, patch, message):
    """The refusal gives the one rewrite that fits the dims of the entry, and both only where the entry has none."""
    with pytest.raises(DimensionError) as caught:
        to_spec(varied(model, **patch))
    assert str(caught.value) == message


# --- at through a mapping, on an operand over a member the call does not name ---

#: `FLAT` with operands over a member of `connection`, over both, and over none.
LOOKUPS: dict[str, Any] = varied(
    FLAT,
    **{
        'parameters.tariff': {'dims': ['bus', 'unit']},
        'parameters.kind': {'dims': ['bus', 'unit'], 'dtype': 'str'},
        'parameters.rating': {'dims': ['unit', 'port']},
        'parameters.size': {'dims': ['unit']},
    },
)


_LOCAL = varied(
    LOOKUPS, **{'constraints.limit': {'dims': _PAIRS, 'expression': 'flow <= at(tariff, by=connection[bus])'}}
)


@pytest.mark.parametrize(
    ('fmt', 'read'),
    [
        pytest.param('latex', r'\mathrm{tariff}_{\mathrm{bus}(p,\ u),u}', id='latex'),
        pytest.param('markdown', r'\mathrm{tariff}_{\mathrm{bus}(p,\ u),u}', id='markdown'),
        pytest.param('typst', 'upright("tariff")_(upright("bus")(p, u),u)', id='typst'),
    ],
)
def test_a_lookup_in_the_flat_view_prints_the_mapping_at_the_members(fmt, read):
    assert read in typeset(to_spec(_LOCAL), fmt)


def _kinds(first: str, second: str) -> dict[str, Any]:
    cases = {
        'a': {'when': f'at({first}, by=connection[bus])', 'expression': 'flow'},
        'b': {'when': second, 'expression': '2 * flow'},
    }
    return varied(LOOKUPS, **{'expressions.e': {'dims': _PAIRS, 'cases': cases, 'otherwise': '0'}})


def test_cases_that_both_admit_a_lookup_in_the_flat_view_are_refused():
    with pytest.raises(
        LanguageError, match=r"cases 'a' and 'b' both claim the value where kind through connection\[bus\] is 'a'"
    ):
        to_spec(_kinds("kind == 'a'", "at(kind != 'b', by=connection[bus])"))
