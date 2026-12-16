# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/dimensions.md`, Dimensions: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, get_args

import pytest
import yaml
from pydantic import ValidationError

from mathspec import merge, override, rename, to_spec, typeset
from mathspec._advising import advice
from mathspec._dimensions import DimensionError, _check_condition_dims
from mathspec._resolution import Namespace
from mathspec._typesetting import FORMATS
from mathspec.errors import LanguageError, SchemaError
from mathspec.program import (
    Cases,
    Constant,
    DimensionTable,
    DimensionTableComparison,
    DimensionTableDefined,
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
from mathspec.spec import DimensionSpec
from tests.fixtures import (
    DISPATCH_MODEL,
    EXAMPLES,
    FLAT,
    FRAGMENT,
    LOOKUPS,
    MODEL,
    PAIRS,
    SHARED_MEMBER,
    SMALL_MODEL,
    SPECS,
    SPREAD,
    TWO_SETS,
    base_spec,
    cased,
    dims_of,
    dims_with,
    entries_reversed,
    flat_probe,
    lookup_cases,
    probe_constraint,
    raw_of,
    refusal_of,
    sets_reversed,
    small_spec,
    spec_of,
    varied,
    where_of,
)

if TYPE_CHECKING:
    from mathspec.spec import Spec


EXPRESSION_NODES = get_args(Expression)
"""Every class an expression node is an instance of."""


@pytest.fixture
def namespace() -> Namespace:
    return Namespace(base_spec())


EVERY_SPEC = [
    *SPECS,
    *sorted((Path(__file__).parent / 'expand').glob('*/*.yaml')),
    Path(__file__).parent / 'typesetting' / 'golden' / 'model.yaml',
]
"""Every spec in the repository, before and after each expansion pair."""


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


TWICE: dict[str, Any] = varied(
    SMALL_MODEL,
    **{
        'dimensions.from_g': {'alias': 'g'},
        'parameters.link': {'dims': ['from_g', 'g'], 'missing': 0},
        'constraints.inflow': {'dims': ['g'], 'expression': 'p == sum(link * at(p, by=from_g[g]), over=from_g)'},
    },
)
"""`g` twice: `from_g` is an alias of it, `link` a parameter over both, and a constraint reading the far end."""


def _refusal(**patch: Any) -> str:
    """The message `to_spec` refuses the model patched with, and it has to refuse."""
    with pytest.raises(LanguageError) as caught:
        to_spec(varied(MODEL, **patch))
    return str(caught.value)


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


UNORDERED = raw_of("""
dimensions: { t: { dtype: int }, bp: { dtype: int } }
parameters: { on: { dims: [t], dtype: bool }, bp_x: { dims: [bp] }, bp_y: { dims: [bp] } }
variables:
  x: { dims: [t], bounds: { lower: 0, upper: 1 } }
  y: { dims: [t], bounds: { lower: 0, upper: 1 } }
  z: { dims: [bp], bounds: { lower: 0, upper: 1 } }
""")
"""One dimension every construct below reads the order of, and a breakpoint
dimension for the two formulations; neither declares its order."""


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


_ALIASED_ORDER = {'t': 'time', 'bp': 'point'}
"""`t` and `bp` as aliases, so their order is that of the dimension each aliases."""


def _exclusive(where: str, expression: str) -> dict[str, Any]:
    return varied(
        TWO_SETS,
        **{'constraints.exclusive': {'dims': ['unit', 'port', 'period'], 'where': where, 'expression': expression}},
    )


ALIASED_H: dict[str, Any] = varied(
    SMALL_MODEL, mappings={}, variables={'p': {'dims': ['g']}}, **{'dimensions.from_h': {'alias': 'h'}}
)
"""`from_h` is an alias of `h`, and no mapping and no entry other than `p` is over either."""

FRAMED = varied(DISPATCH_MODEL, **{'expressions.limit': {'dims': ['snapshot', 'generator'], 'expression': 'p * p_max'}})
"""A quantity over every snapshot and generator, with its dims declared."""

_CASES = {'dims': ['unit', 'port', 'snapshot'], 'otherwise': '0'}

_OVER_PAIRS = ('port', 'unit')


def _kwarg_model(expression: str, dims: list[str] | None = None) -> dict[str, Any]:
    """A model over (snapshot, generator), with `zone` a mapping into `bus`."""
    return {
        'dimensions': {
            'snapshot': {'dtype': 'int', 'ordered': True},
            'bus': {'dtype': 'str'},
            'generator': {'dtype': 'str'},
        },
        'mappings': {'generator': {'bus': {'dim': 'bus'}}},
        'parameters': {'load': {'dims': ['snapshot']}},
        'variables': {'p': {'dims': ['snapshot', 'generator']}},
        'constraints': {'c': {'dims': ['snapshot'] if dims is None else dims, 'expression': expression}},
    }


class TestContract:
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
    def test_an_overlap_refusal_suggests_a_spread_only_to_an_entry_with_an_expression(self, kind, rewrite):
        message = _refusal(**SHARED_MEMBER, **_entry(kind, ['connection', 'assignment']))
        assert f'Write the entry over the members, dims: [period, port, unit], {rewrite}.' in message

    @pytest.mark.parametrize(
        ('where', 'fragment'),
        [
            pytest.param(
                'connection',
                "'connection' is a dimension with members, and its bare name is one label of it",
                id='bare',
            ),
            pytest.param('not connection', 'its bare name is one label of it', id='bare-under-not'),
            pytest.param(
                'connection[unit]', "'connection[unit]' names 'unit', and a test of the tuples", id='one-member'
            ),
            pytest.param('connection[unit, bus]', "names 'unit' and 'bus'", id='a-member-beside-a-mapping'),
            pytest.param('connection[unit, port, unit]', "names 'unit', 'port' and 'unit'", id='a-member-twice'),
        ],
    )
    def test_a_test_of_the_tuples_names_every_member_and_its_rewrite_loads(self, where, fragment):
        with pytest.raises(LanguageError) as caught:
            to_spec(flat_probe('flow <= 1', PAIRS, where=where))
        message = str(caught.value)
        assert fragment in message
        assert message.rstrip('".').endswith('connection[port, unit]'), (
            'the refusal ends in the test that names every member'
        )
        rewritten = where.replace(where.removeprefix('not '), 'connection[port, unit]')
        assert to_spec(flat_probe('flow <= 1', PAIRS, where=rewritten)).program.constraints['probe'].where is not None

    @pytest.mark.parametrize(
        ('dims', 'where', 'rewrite'),
        [
            pytest.param(
                ['unit'], 'connection[unit]', 'count(connection[port, unit], over=port) >= 1', id='one-member'
            ),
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
    def test_a_test_of_the_tuples_in_an_entry_short_of_a_member_suggests_a_count_that_loads(self, dims, where, rewrite):
        with pytest.raises(LanguageError) as caught:
            to_spec(varied(FLAT, **{'variables.half': {'dims': dims, 'where': where}}))
        assert str(caught.value).rstrip('.').endswith(rewrite), 'the refusal ends in the count over the missing members'
        spec = to_spec(varied(FLAT, **{'variables.half': {'dims': dims, 'where': rewrite}}))
        assert spec.program.variables['half'].where is not None

    @pytest.mark.parametrize('aliased', [pytest.param(False, id='declared'), pytest.param(True, id='an-alias')])
    @pytest.mark.parametrize(('patch', 'dimension'), _READS_ORDER)
    def test_a_construct_that_reads_order_along_an_unordered_dimension_is_refused(self, patch, dimension, aliased):
        aliases = {alias: {'alias': target} for alias, target in _ALIASED_ORDER.items()}
        targets = {target: {'dtype': 'int'} for target in _ALIASED_ORDER.values()}
        model = varied(UNORDERED, dimensions={**aliases, **targets}) if aliased else UNORDERED
        owner = _ALIASED_ORDER[dimension] if aliased else dimension
        named = f"'{dimension}', an alias of '{owner}'" if aliased else f"'{dimension}'"
        message = refusal_of(model, **patch)
        assert f'reads the order of {named}, which is not declared ordered' in message, message
        assert f"'{owner}: {{ordered: true}}' under dimensions:" in message, 'the refusal names the rewrite'

    @pytest.mark.parametrize(
        'kind', ['parameter', 'variable', 'constraint', 'named-expression', 'case', 'piecewise', 'given-variable']
    )
    @pytest.mark.parametrize(
        ('dims', 'fragment'),
        [
            pytest.param(['connection', 'assignment'], "which share 'unit'", id='two-sharing-a-member'),
            pytest.param(
                ['connection', 'unit'], "lists 'connection' and its member 'unit'", id='one-beside-its-member'
            ),
        ],
    )
    def test_an_entry_over_overlapping_tuple_dimensions_is_refused_whatever_its_where(self, kind, dims, fragment):
        """A tuple dimension is opaque, so an entry over two that share a member pairs tuples whose members differ."""
        message = _refusal(**SHARED_MEMBER, **_entry(kind, dims))
        assert fragment in message

    def test_an_alias_per_side_asks_for_every_pair(self):
        """The allocation of #1011: each side lists its own alias of `region`, so the two share no member."""
        model = {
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
        assert to_spec(model).program.variables['x'].dims == ('demand', 'supply')
        assert [note.subject for note in advice(model) if note.kind == 'never-an-axis'] == [], (
            'x reaches each member, and each alias the dimension it aliases'
        )

    def test_tuple_dimensions_without_a_shared_member_share_an_entry(self):
        patch = {
            'dimensions.scenario_year': {'over': ['region', 'period']},
            'variables.probe': {'dims': ['connection', 'scenario_year']},
        }
        assert to_spec(varied(MODEL, **patch)).program.variables['probe'].dims == ('connection', 'scenario_year')

    @pytest.mark.parametrize('fmt', ['markdown', 'latex', 'typst'])
    def test_an_alias_prints_as_a_primed_index_over_the_same_set(self, fmt: str):
        out = typeset(to_spec(TWICE), fmt)
        assert "g'" in out, 'the alias is the index of g, primed'
        assert 'from_g(' not in out and 'g(' not in out.replace("g'", ''), 'the identity table prints no function'

    def test_an_alias_has_the_labels_dtype_and_order_of_its_dimension(self):
        dimension = to_spec(TWICE).program.dimensions['from_g']
        assert dimension.alias == 'g', 'the program names the dimension whose labels the alias has'
        assert (dimension.dtype, dimension.ordered) == ('str', True), 'dtype and order come from g'

    @pytest.mark.parametrize(
        'shifted',
        [
            pytest.param('shift(x, along=from_g, offset=1, edge=0)', id='along'),
            pytest.param('shift(x, along=from_g, offset=1, edge=0, within=from_g[g])', id='within-its-mapping'),
        ],
    )
    def test_an_alias_is_ordered_where_its_dimension_is(self, shifted: str):
        """`shift` along an alias steps as it does along the dimension it aliases."""
        ramp = {'dims': ['from_g'], 'expression': f'x >= {shifted}'}
        to_spec(varied(TWICE, **{'variables.x': {'dims': ['from_g']}, 'constraints.ramp': ramp}))

    @pytest.mark.parametrize(('patch', 'dimension'), _READS_ORDER)
    def test_the_same_construct_along_an_ordered_dimension_loads(self, patch, dimension):
        ordered = varied(UNORDERED, **{f'dimensions.{dimension}.ordered': True})
        to_spec(varied(ordered, **patch))

    @pytest.mark.parametrize(
        ('declared', 'read'),
        [
            pytest.param({'over': ['g', 'h']}, 'absent', id='left-out-is-absent'),
            pytest.param({'over': ['g', 'h'], 'missing': 'absent'}, 'absent', id='absent'),
            pytest.param({'over': ['g', 'h'], 'missing': 'refused'}, 'refused', id='refused'),
        ],
    )
    def test_a_dimension_with_members_says_whether_every_combination_is_listed(self, declared, read):
        table = to_spec(varied(SMALL_MODEL, **{'dimensions.pair': declared})).program.dimension_tables['pair']
        assert table.flat is not None and table.flat.missing == read
        assert table.missing == 'refused', 'a label of the dimension is a row of its own table'

    @pytest.mark.parametrize('missing', ['absent', 'refused'])
    def test_missing_says_whether_the_full_product_is_required(self, missing):
        spec = to_spec(varied(MODEL, **{'dimensions.connection.missing': missing}))
        assert spec.program.dimensions['connection'].missing == missing
        assert spec.program.dimension_tables['connection'].missing == 'refused', (
            'every tuple has its members, either way'
        )

    @pytest.mark.parametrize(
        ('frame', 'expression', 'indexed'),
        [
            pytest.param(['g'], 'p == sum(sum(w, over=g), over=from_g, by=from_g[g])', "w_{g',g''}", id='under-g'),
            pytest.param(['from_g', 'g'], 'x == sum(sum(w, over=g), over=from_g)', "w_{g'',g'''}", id='under-both'),
            pytest.param(
                ['from_g', 'g'], 'x == sum(sum(w, over=from_g), over=g)', "w_{g''',g''}", id='under-both-swapped'
            ),
        ],
    )
    def test_a_sum_inside_an_entry_over_the_alias_takes_an_index_of_its_own(
        self, frame: list[str], expression: str, indexed: str
    ):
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

    def test_a_condition_compares_the_label_an_alias_reads(self):
        out = typeset(to_spec(varied(TWICE, **{'parameters.link.where': "from_g[g] == 'a'"})), 'markdown')
        assert "only where $`g' = " in out, 'the condition reads the label at the primed index'

    @pytest.mark.parametrize(
        ('expression', 'dims'),
        [
            pytest.param('flow <= at(capacity, by=connection[unit])', ['connection', 'snapshot'], id='one-member'),
            pytest.param(
                'flow <= at(rating, by=connection[unit, port])', ['connection', 'snapshot'], id='every-member'
            ),
            pytest.param('shipped <= at(tariff, by=trade[region])', ['trade'], id='a-member-beside-its-alias'),
            pytest.param(
                'sum(flow, over=connection, by=connection[port]) >= 0', ['port', 'snapshot'], id='sum-to-a-member'
            ),
            pytest.param('sum(flow, over=connection) >= 0', ['snapshot'], id='sum-the-tuples-away'),
        ],
    )
    def test_a_member_is_read_through_the_implied_table(self, expression, dims):
        constraint = to_spec(varied(MODEL, **probe_constraint(expression, dims))).program.constraints['probe']
        assert sorted({*constraint.lhs.dims, *constraint.rhs.dims}) == sorted(dims)

    def test_a_bound_reads_a_parameter_of_a_member(self):
        spec = to_spec(varied(MODEL, **{'variables.flow.bounds.upper': 'at(capacity, by=connection[unit])'}))
        assert spec.program.variables['flow'].upper.dims == ('connection',)

    def test_a_condition_compares_a_member_label(self):
        spec = to_spec(varied(MODEL, **{'variables.flow.where': "connection[unit] == 'gas'"}))
        (atom,) = spec.program.variables['flow'].where.atoms
        assert atom == DimensionTableComparison('connection', 'unit', '==', 'gas', ('connection',))

    @pytest.mark.parametrize(
        ('expression', 'dims', 'joined', 'grouped', 'flat'),
        [
            pytest.param(
                'at(tariff, by=connection[bus])',
                ('port', 'unit'),
                ('unit', 'bus'),
                ('port', 'unit'),
                True,
                id='an-operand-over-a-member-the-call-does-not-name',
            ),
            pytest.param(
                'at(tariff, by=connection[backup])',
                ('port', 'unit'),
                ('unit', 'backup'),
                ('port', 'unit'),
                True,
                id='through-a-mapping-that-may-hold-no-label',
            ),
            pytest.param(
                'at(cap, by=connection[bus])',
                ('connection',),
                ('bus',),
                ('connection',),
                False,
                id='an-operand-over-no-member',
            ),
            pytest.param(
                'at(size, by=connection[unit])', ('connection',), ('unit',), ('connection',), False, id='a-named-member'
            ),
            pytest.param(
                'at(rating, by=connection[unit, port])',
                ('connection',),
                ('port', 'unit'),
                ('connection',),
                False,
                id='every-member-named',
            ),
            pytest.param(
                'at(tariff, by=connection[unit, bus])',
                ('connection',),
                ('bus', 'unit'),
                ('connection',),
                False,
                id='the-member-named-beside-the-mapping',
            ),
        ],
    )
    def test_at_reads_the_flat_view_only_at_an_operand_over_a_member_it_does_not_name(
        self, expression, dims, joined, grouped, flat
    ):
        program = to_spec(varied(LOOKUPS, **{'expressions.e': expression})).program
        join = program.expressions['e'].expression
        assert isinstance(join, Join)
        table = program.dimension_tables['connection']
        assert join.columns.table is (table.flat if flat else table)
        assert (join.dims, join.columns.joined, join.columns.grouped) == (dims, joined, grouped)
        assert not join.columns.spreads

    def test_an_operand_over_the_dimension_is_still_read_by_the_dimension(self):
        program = to_spec(
            varied(
                LOOKUPS,
                **{'variables.sent.dims': ['connection'], 'expressions.e': 'at(sent, by=connection[unit, port])'},
            )
        ).program
        join = program.expressions['e'].expression
        assert isinstance(join, Join)
        assert join.columns.spreads
        assert join.columns.table is program.dimension_tables['connection']

    def test_a_dimension_with_members_has_a_view_keyed_by_its_members(self):
        program = to_spec(FLAT).program
        keyed = program.dimension_tables['connection']
        assert keyed.key == ('connection',), 'one dimension table per dimension, keyed by the dimension'
        assert keyed.missing == 'refused', 'every tuple the data lists has its members'
        assert keyed.flat is not None
        assert keyed.flat.key == _OVER_PAIRS, 'the flat view is keyed by the members'
        assert keyed.flat.missing == 'absent', 'a pair the data does not list is absent, as the dimension declares'
        assert keyed.flat.partial == keyed.partial == ('backup',), 'a mapping keeps its own missing in both views'
        assert program.dimension_table('connection', _OVER_PAIRS) is keyed.flat
        assert program.dimension_table('connection', ('connection',)) is keyed

    @pytest.mark.parametrize(
        ('where', 'atom'),
        [
            pytest.param(
                'connection[port, unit]', DimensionTableDefined('connection', _OVER_PAIRS), id='the-pair-is-listed'
            ),
            pytest.param(
                'connection[unit, port]',
                DimensionTableDefined('connection', _OVER_PAIRS),
                id='the-members-in-another-order',
            ),
            pytest.param(
                'connection[backup]',
                DimensionTableDefined('connection', _OVER_PAIRS, 'backup'),
                id='a-mapping-gives-a-label',
            ),
            pytest.param(
                "connection[bus] == 'north'",
                DimensionTableComparison('connection', 'bus', '==', 'north', _OVER_PAIRS),
                id='a-mapping-compared-with-a-label',
            ),
            pytest.param(
                'connection[bus] == connection[backup]',
                DimensionTablePairComparison('connection', 'bus', 'connection', 'backup', '==', _OVER_PAIRS),
                id='two-mappings-compared',
            ),
        ],
    )
    def test_a_where_over_the_members_reads_the_table_by_its_members(self, where, atom):
        spec = to_spec(flat_probe('flow <= 1', PAIRS, where=where))
        assert spec.program.constraints['probe'].where.atoms == (atom,)

    @pytest.mark.parametrize(
        'expression',
        [
            pytest.param('flow <= at(at(cap, by=connection[bus]), by=connection[unit, port])', id='at-then-a-spread'),
            pytest.param(
                'shift(flow, along=snapshot, offset=1, edge=0, within=snapshot[season]) >= 0',
                id='within-beside-the-members',
            ),
        ],
    )
    def test_an_entry_over_the_members_loads_and_is_typeset(self, expression):
        spec = to_spec(flat_probe(expression, PAIRS, where='connection[port, unit]'))
        for fmt in FORMATS:
            assert typeset(spec, fmt)

    @pytest.mark.parametrize(
        ('labels', 'refusal'),
        [
            pytest.param(('north', 'north'), "lists 'north' twice", id='a-duplicate'),
            pytest.param((), 'lists no label', id='no-label'),
        ],
    )
    def test_a_one_of_built_in_python_is_held_to_the_same_rules(self, labels, refusal):
        """A tuple passed to ``DimensionSpec`` skipped the checks that a YAML list gets, so a duplicate loaded."""
        with pytest.raises(ValidationError, match=refusal):
            DimensionSpec(one_of=labels)


class TestRefusals:
    @pytest.mark.parametrize(
        ('expr', 'error', 'match'),
        [
            pytest.param(
                'sum(cost, over=generator, by=gen_zone[zone])',
                DimensionError,
                r"the operand is over 'generator' and not over 'snapshot'.*sum\(at\(cost, by=gen_zone\[generator\]\)",
                id='a-grouped-sum-needs-the-keys-it-joins-on',
            )
        ],
    )
    def test_an_expression_over_the_wrong_dims_is_refused(self, expr, error, match):
        with pytest.raises(error, match=match):
            dims_of(expr)

    def test_the_frame_check_and_the_reading_walk_the_same_leaves(self, namespace):
        where = where_of('p_max > 0', namespace, 'test')
        assert where is not None

        assert where.dims == ('generator',), 'read at the generator axis'
        with pytest.raises(DimensionError, match=r"where-parameter 'p_max' reads dims \['generator'\]"):
            _check_condition_dims(where, frozenset({'snapshot'}), 'test', namespace.spec)

    def test_two_tuple_dimensions_compare_no_member_column(self):
        constraint = {
            'dims': ['connection'],
            'expression': 'sent <= 1',
            'where': 'connection[unit] == assignment[unit]',
        }
        message = _refusal(**SHARED_MEMBER, **{'constraints.probe': constraint})
        assert (
            "keyed over different dimensions ('connection' by ['connection'], 'assignment' by ['assignment'])"
            in message
        )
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
    def test_a_case_tests_a_member_column_against_another_column(self, cases, fragment):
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

    @pytest.mark.parametrize(
        'connection',
        [
            pytest.param({'over': ['unit']}, id='other-members'),
            pytest.param({'over': ['unit', 'port'], 'missing': 'refused'}, id='other-missing'),
            pytest.param({}, id='no-members'),
        ],
    )
    def test_fragments_that_disagree_on_the_members_are_refused(self, connection):
        other = {
            'dimensions': {'port': {}, 'unit': {}, 'connection': connection},
            'variables': {'loss': {'dims': ['connection']}},
        }
        with pytest.raises(LanguageError, match=r"say different things about the dimension 'connection'") as raised:
            merge([FRAGMENT, other])
        assert 'Make the two identical' in str(raised.value)

    def test_a_patch_cannot_change_the_members(self):
        with pytest.raises(LanguageError, match=r"declares the dimension 'connection'"):
            override(FRAGMENT, [{'dimensions': {'connection': {'over': ['unit']}}}])

    def test_the_frame_must_name_declared_dimensions(self):
        with pytest.raises(SchemaError, match="references undeclared dimension 'region'"):
            to_spec(cased(dims=['snapshot', 'region']))

    def test_a_spread_in_a_divisor_is_told_to_test_its_set_not_to_fill(self):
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
        ('expression', 'dims'),
        [
            pytest.param('shipped >= 0', ['region'], id='two-members-over-one-dimension'),
            pytest.param('flow >= 0', ['unit', 'snapshot'], id='a-member-the-dims-lack'),
        ],
    )
    def test_no_spread_is_advised_where_it_would_be_refused(self, expression, dims):
        """The refusal of a stray dimension suggests `at` by every member only where that call loads in the entry."""
        message = _refusal(**probe_constraint(expression, dims))
        assert 'Add them to dims:, or sum them out' in message
        assert 'at(' not in message, 'the spread needs every member in dims:, each over a dimension of its own'

    def test_no_advice_about_a_tuple_dimension_where_none_is_in_play(self):
        """A stray dimension that is no member keeps the advice it had."""
        message = _refusal(**probe_constraint('flow <= load', ['connection', 'snapshot']))
        assert 'Add them to dims:, or sum them out' in message
        assert 'at(' not in message, 'bus is no member of connection'

    @pytest.mark.parametrize(
        'dims',
        [
            pytest.param(['pair'], id='an-entry-over-the-dimension'),
            pytest.param(['g', 'h'], id='an-entry-over-the-members'),
        ],
    )
    def test_the_member_a_bare_comparison_is_told_to_read_is_one_the_language_takes(self, dims):
        """A refusal that names a member is holding out a rewrite, so the rewrite has to load."""
        patch = {'dimensions.pair': {'over': ['g', 'h']}}
        message = refusal_of(**patch, **{'variables.x': {'dims': dims, 'where': "pair == 'x'"}})
        named = re.search(r'Compare a member: (.+)\.$', message)
        assert named is not None, f'the refusal holds out no comparison to write instead: {message}'
        small_spec(**patch, **{'variables.x': {'dims': dims, 'where': named.group(1)}})


class TestEdgeCases:
    def test_a_bare_name_reaches_the_variable_a_dual_the_same_named_constraint(self):
        """Constraints sit outside the flat namespace, so only `dual()` reads the constraint store — a bare name never does, even one a constraint shares (#74)."""
        patch = {'variables.balance': {'dims': ['snapshot'], 'bounds': {'lower': 0}}}
        assert dims_with('balance', **patch) == {'snapshot'}, 'a bare name resolves to the variable of that name'
        assert dims_with('dual(balance)', **patch) == {'snapshot', 'bus'}, 'dual() alone reaches the constraint'

    def test_an_outer_product_loads_and_carries_both_dim_sets(self):
        assert dims_of('cost + load') == {'generator', 'snapshot', 'bus'}, (
            'a binary operator unions its two sides rather than requiring one to contain the other'
        )

    def test_a_condition_that_admits_every_row_has_no_leaves_left_to_read(self, namespace):
        assert where_of('True', namespace, 'test') is None, 'folded away, not a condition over nothing'

    def test_names_read_takes_both_sides_of_a_column_pair(self):
        where = DimensionTablePairComparison('from_bus', 'bus', 'to_bus', 'bus', '!=', ('line',))

        assert Mask(where).names_read == {'from_bus', 'to_bus'}, 'a column pair names both maps it compares'

    @pytest.mark.parametrize('path', EVERY_SPEC, ids=lambda path: str(path.relative_to(Path(__file__).parent.parent)))
    def test_every_expression_node_states_its_dims_sorted_by_name(self, path):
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

    @pytest.mark.parametrize('path', SPECS, ids=lambda path: str(path.relative_to(EXAMPLES)))
    def test_every_dims_of_the_program_is_sorted_by_name(self, path):
        spec = to_spec(path)
        for loaded in (spec, spec.expand()):
            found = list(_dims_tuples(loaded.program))
            assert found, f'{path.name} holds no dims'
            wrong = [(entry, dims) for entry, dims in found if list(dims) != sorted(dims)]
            assert not wrong, f'{path.name}: these dims are not sorted by name: {wrong[:3]}'

    def test_a_dimension_with_members_has_a_table_of_its_name(self):
        program = to_spec(MODEL).program
        connection = program.dimensions['connection']
        assert connection.over == ('port', 'unit'), 'members are sorted by name'
        assert connection.missing == 'absent', 'a tuple dimension is a sparse subset unless the file says refused'
        flat = DimensionTable((('port', 'port'), ('unit', 'unit'), ('bus', 'bus')), ('port', 'unit'), 'absent')
        assert program.dimension_tables['connection'] == DimensionTable(
            (('connection', 'connection'), ('bus', 'bus'), ('port', 'port'), ('unit', 'unit')),
            ('connection',),
            flat=flat,
        ), (
            'the dimension table is keyed by the dimension, with a column per member and per mapping, and a view keyed by the members'
        )
        assert program.dimensions['trade'].over == ('from_region', 'region'), 'an alias lists one dimension twice'
        assert program.dimensions['unit'].over == (), 'a plain dimension has no members'

    def test_a_dimension_with_an_ordered_member_is_read_at_a_tuple(self):
        """Rule 9 of #1011: `active` stays a dimension with members over (unit, period), and an entry over `connection` reads it with `at`."""
        built = {'dims': ['connection', 'period'], 'where': 'at(active[period, unit], by=connection[unit])'}
        spec = to_spec(varied(MODEL, **{'variables.built': built}))
        (atom,) = spec.program.variables['built'].where.atoms
        assert isinstance(atom, JoinedCondition)
        assert spec.program.variables['built'].where.dims == ('connection', 'period')

    def test_a_sum_by_every_member_still_adds_up(self):
        patch = probe_constraint(
            'w <= sum(flow, over=connection, by=connection[unit, port])', ['unit', 'port', 'snapshot']
        )
        summed = to_spec(varied(SPREAD, **patch)).program.constraints['probe'].rhs
        assert isinstance(summed, Sum)
        assert isinstance(summed.operand, Join)
        assert len(summed.operand.columns.axes) == 1, 'the sum closes the axis over the dimension'

    def test_rename_reaches_the_members_and_the_implied_table(self):
        renamed = rename(MODEL, {'unit': 'plant', 'connection': 'link', 'region': 'zone'})
        assert renamed.dimensions['link'].over == ('plant', 'port')
        assert renamed.dimensions['trade'].over == ('from_region', 'zone'), 'an alias member keeps its name'
        assert renamed.constraints['limit'].expression == 'flow <= at(capacity, by=link[plant])'
        assert rename(renamed, {'plant': 'unit', 'link': 'connection', 'zone': 'region'}) == to_spec(MODEL)

    def test_an_alias_writes_back_only_its_alias(self):
        spec = to_spec(TWICE)
        assert yaml.safe_load(spec.to_yaml())['dimensions']['from_g'] == {'alias': 'g'}, 'the alias sets nothing else'
        assert to_spec(spec.to_yaml()) == spec, 'the file round-trips'

    @pytest.mark.parametrize(
        ('patch', 'unused'),
        [
            pytest.param({}, ['from_h', 'h'], id='nothing-uses-the-alias'),
            pytest.param({'variables.w': {'dims': ['from_h']}}, [], id='an-entry-is-over-the-alias'),
        ],
    )
    def test_the_table_an_alias_implies_reaches_no_dimension(self, patch: dict[str, Any], unused: list[str]):
        """An alias nothing used drew no advice: the mapping it implies counted as a column over both dimensions."""
        notes = advice(varied(ALIASED_H, **patch))
        assert [n.subject for n in notes if n.kind == 'never-an-axis'] == unused, (
            'an unused alias is advised, and an alias in use reaches the dimension whose labels it has'
        )

    @pytest.mark.parametrize(
        ('expr', 'expected'),
        [
            pytest.param(
                'sum(p, over=generator, by=connection[bus])',
                {'snapshot', 'bus'},
                id='a-sum-through-a-dimension-with-members-groups-by-a-key-column',
            ),
            pytest.param(
                'sum(load, over=bus, by=connection[generator])',
                {'snapshot', 'generator'},
                id='and-the-same-table-summed-the-other-way',
            ),
        ],
    )
    def test_a_dimension_with_members_is_summed_between_its_key_columns(self, expr, expected):
        """A dimension with members holds no value column, so the column a sum groups by is a key column."""
        assert (
            dims_with(expr, **{'dimensions.connection': {'over': ['generator', 'bus'], 'missing': 'refused'}})
            == expected
        )

    def test_a_dual_carries_the_constraints_own_frame(self):
        """`dual(c)` is a row dual at every coordinate of the constraint's declared `dims`."""
        s = base_spec()
        assert dims_with('dual(balance)') == frozenset(s.constraints['balance'].dims) == {'snapshot', 'bus'}

    @pytest.mark.parametrize(
        ('condition', 'expected'),
        [
            pytest.param('p_max > 0', {'generator'}, id='a-parameter-through-its-own-dims'),
            pytest.param('snapshot == 0', {'snapshot'}, id='a-dimension-through-itself'),
            pytest.param('position(snapshot) == 0', {'snapshot'}, id='a-position-through-the-axis-it-counts'),
            pytest.param('snapshot[bus] == "b1"', {'snapshot'}, id='a-mapping-through-the-dim-it-maps-out-of'),
            pytest.param(
                'gen_zone[zone] == "z1"',
                {'generator', 'snapshot'},
                id='a-mapping-of-a-dimension-with-members-through-both-keys',
            ),
            pytest.param(
                'gen_zone[generator, snapshot]', {'generator', 'snapshot'}, id='a-dimension-with-members-the-same'
            ),
            pytest.param('snapshot[rep] == 3', {'snapshot'}, id='a-map-into-its-own-dimension-through-its-key'),
            pytest.param(
                'position(snapshot, within=snapshot[rep]) == 0', {'snapshot'}, id='a-position-within-a-representative'
            ),
            pytest.param(
                'position(generator, within=gen_zone[zone]) == 0',
                {'generator', 'snapshot'},
                id='a-position-within-a-group-of-a-mapping-of-a-dimension-with-members-reads-both-keys',
            ),
            pytest.param(
                'position(generator, within=generator[zone]) == 0',
                {'generator'},
                id='a-position-within-one-named-value-column-reads-the-key',
            ),
            pytest.param('p_max > 0 AND snapshot == 0', {'generator', 'snapshot'}, id='a-conjunction-reads-both-sides'),
            pytest.param('NOT p_max > 0', {'generator'}, id='a-negation-reads-what-it-negates'),
            pytest.param('False', set(), id='a-literal-reads-nothing'),
        ],
    )
    def test_a_condition_is_read_at_the_coordinates_its_leaves_are_read_at(self, namespace, condition, expected):
        """The dim rule for the condition side."""
        where = where_of(condition, namespace, 'test')

        assert where is not None, 'a condition the connectives cannot settle survives the fold'
        assert where.dims == tuple(sorted(expected))

    @pytest.mark.parametrize(
        ('condition', 'expected'),
        [
            pytest.param('p_max > 0', {'p_max'}, id='a-parameter-comparison-names-the-parameter'),
            pytest.param('cost', {'cost'}, id='a-parameter-bare-names-the-parameter'),
            pytest.param('p', {'p'}, id='a-variable-bare-names-the-variable'),
            pytest.param('snapshot[bus] == "b1"', {'snapshot'}, id='a-mapping-comparison-names-the-mapping'),
            pytest.param('gen_zone[generator, snapshot]', {'gen_zone'}, id='a-dimension-named-by-its-members-names-it'),
            pytest.param('snapshot == 0', set(), id='a-dimension-names-nothing-it-is-a-coordinate'),
            pytest.param('position(snapshot) == 0', set(), id='a-position-names-nothing'),
            pytest.param('p_max > 0 AND snapshot == 0', {'p_max'}, id='a-conjunction-drops-the-dimension-side'),
            pytest.param(
                'p_max > 0 AND snapshot[bus] == "b1"', {'p_max', 'snapshot'}, id='a-conjunction-unions-both-names'
            ),
            pytest.param('NOT p_max > 0', {'p_max'}, id='a-negation-names-what-it-negates'),
            pytest.param('False', set(), id='a-literal-names-nothing'),
        ],
    )
    def test_a_condition_names_the_entries_its_leaves_test(self, namespace, condition, expected):
        """A dimension names no entry — it is a coordinate — so `names_read` drops it where `dims` keeps it."""
        where = where_of(condition, namespace, 'test')

        assert where is not None, 'a condition the connectives cannot settle survives the fold'
        assert where.names_read == expected

    def test_a_declared_frame_is_the_frame_as_written(self):
        """A plain entry's frame was its body's, in file order; declared, it is the dims: as written."""
        spec = to_spec(
            varied(FRAMED, **{'expressions.limit': {'dims': ['generator', 'snapshot'], 'expression': 'p * p_max'}})
        )
        assert spec.program.expressions['limit'].dims == ('generator', 'snapshot')
        assert spec.to_dict()['expressions']['limit']['dims'] == ['generator', 'snapshot'], 'and it round-trips'

    @pytest.mark.parametrize('path', SPECS, ids=lambda path: str(path.relative_to(EXAMPLES)))
    def test_the_order_a_file_writes_dimensions_in_reaches_no_value_of_the_program(self, path):
        """An entry kept the order its `dims:` wrote, and a frame the loader derived took the order `dimensions:` declares."""
        spec = to_spec(path)
        data = sets_reversed(spec.to_dict())
        reversed_order = to_spec({**data, 'dimensions': dict(reversed(cast('dict', data['dimensions']).items()))})
        assert reversed_order.program == spec.program, 'the order of dimensions: and of every dims: changes no value'
        assert reversed_order.expand().program == spec.expand().program, 'nor of the program its expansion lowers to'

    @pytest.mark.parametrize('path', SPECS, ids=lambda path: str(path.relative_to(EXAMPLES)))
    def test_the_order_a_file_writes_a_list_in_reaches_no_value_of_the_spec(self, path):
        """A spec held each `dims:` list and each side of a mapping as its file wrote them, so two files that state one spec loaded to two specs, and wrote back two texts."""
        spec = to_spec(path)
        backwards = to_spec(sets_reversed(spec.to_dict()))
        assert backwards == spec, (
            'every dims:, one_of: and kwargs: list and each side of a mapping is sorted as the spec loads'
        )
        assert backwards.to_yaml() == spec.to_yaml(), 'so the spec writes back one text'

    @pytest.mark.parametrize('path', SPECS, ids=lambda path: str(path.relative_to(EXAMPLES)))
    def test_the_order_a_file_lists_its_entries_in_reaches_no_value_of_the_spec(self, path):
        """A spec held each section's entries in the order its file listed them, so two files that state one spec wrote back two texts and lowered to programs that list their entries in two orders."""
        spec = to_spec(path)
        backwards = to_spec(entries_reversed(spec.to_dict()))
        assert backwards.to_yaml() == spec.to_yaml(), 'the entries of each section are sorted as the spec loads'
        for section in (
            'dimensions',
            'dimension_tables',
            'parameters',
            'conditions',
            'variables',
            'expressions',
            'constraints',
            'sos',
            'piecewise',
            'assumptions',
        ):
            assert list(getattr(backwards.program, section)) == list(getattr(spec.program, section)), (
                f'so the program lists its {section} in one order'
            )

    @pytest.mark.parametrize(
        'condition',
        [
            pytest.param('zone_of[generator, snapshot]', id='the-members-of-the-dimension'),
            pytest.param("zone_of[zone] == 'north'", id='a-mapping-against-a-label'),
            pytest.param('zone_of[zone] == home_of[zone]', id='a-mapping-against-another'),
        ],
    )
    def test_a_condition_on_a_table_states_its_key_dims_sorted_by_name(self, condition):
        """A condition on a mapping stated the dims in the order the mapping lists its key."""
        backwards = {'over': ['snapshot', 'generator']}
        patch = {
            'dimensions.zone_of': backwards,
            'dimensions.home_of': backwards,
            'mappings.zone_of.zone': {'dim': 'zone'},
            'mappings.home_of.zone': {'dim': 'zone'},
            'variables.p.where': condition,
        }
        where = base_spec(**patch).program.variables['p'].where
        assert where is not None
        assert [dims for _, dims in _dims_tuples(where.root)] == [('generator', 'snapshot')], (
            'the condition states the key dims of the flat view, sorted by name'
        )

    def test_the_order_of_the_members_changes_nothing(self):
        swapped = varied(MODEL, **{'dimensions.connection': {'over': ['port', 'unit']}})
        assert to_spec(swapped) == to_spec(MODEL)

    @pytest.mark.parametrize('fmt', FORMATS)
    def test_a_member_column_compared_with_another_column_is_typeset(self, fmt):
        constraint = {
            'dims': ['connection'],
            'expression': 'sent <= 1',
            'where': 'connection[unit] == connection[spare]',
        }
        spec = to_spec(varied(MODEL, **SHARED_MEMBER, **{'constraints.probe': constraint}))
        text = typeset(spec, fmt).split('probe', 1)[1]
        assert 'unit' in text, f'{fmt} prints the member column'
        assert 'spare' in text, f'{fmt} prints the mapping'

    @pytest.mark.parametrize(
        ('patch', 'spreads'),
        [
            pytest.param(
                probe_constraint('w <= at(flow, by=connection[unit, port])', ['unit', 'port', 'snapshot']),
                {'connection'},
                id='a-row',
            ),
            pytest.param(
                {'variables.w.bounds.upper': 'at(limit, by=connection[unit, port])'}, {'connection'}, id='a-bound'
            ),
            pytest.param(
                probe_constraint(
                    'w <= sum(flow, over=connection, by=connection[unit, port])', ['unit', 'port', 'snapshot']
                ),
                set(),
                id='a-sum-by-every-member',
            ),
        ],
    )
    def test_the_footprint_names_each_dimension_a_row_spreads(self, patch, spreads):
        """A spread is a `Join` in `footprint.kinds`, as a sum by every member is, so the kinds alone hid it from an engine."""
        footprint = to_spec(varied(SPREAD, **patch)).program.footprint
        assert footprint.spreads == spreads, 'the dimensions read at the tuples of their members'

    @pytest.mark.parametrize(
        'patch',
        [
            pytest.param(
                {
                    'expressions.e': {
                        **_CASES,
                        'cases': {
                            'open': {'when': 'at(open, by=connection[unit, port])', 'expression': 'w'},
                            'shut': {'when': 'not at(open, by=connection[unit, port])', 'expression': '2 * w'},
                        },
                    }
                },
                id='a-spread-and-its-negation',
            ),
            pytest.param(
                {
                    'conditions.is_open': {'condition': 'at(open, by=connection[port, unit])'},
                    'expressions.e': {
                        **_CASES,
                        'cases': {
                            'open': {'when': 'at(open, by=connection[unit, port])', 'expression': 'w'},
                            'shut': {'when': 'not is_open', 'expression': '2 * w'},
                        },
                    },
                },
                id='the-members-in-another-order-through-a-named-condition',
            ),
        ],
    )
    def test_cases_split_by_a_spread_condition_load(self, patch):
        """A spread reaches one row of the dimension, so a condition and its negation claim no tuple together."""
        to_spec(varied(SPREAD, **patch))

    @pytest.mark.parametrize('fmt', FORMATS)
    def test_a_spread_prints_the_tuple_as_the_index(self, fmt):
        spec = varied(
            FRAGMENT,
            **{
                'parameters.open': {'dims': ['connection'], 'dtype': 'bool'},
                'variables.w': {'dims': ['unit', 'port'], 'where': 'at(open, by=connection[unit, port])'},
                'constraints.probe': {
                    'dims': ['unit', 'port'],
                    'expression': 'w <= at(flow, by=connection[unit, port])',
                },
            },
        )
        printed = typeset(to_spec(spec), fmt)
        index = FORMATS[fmt].parenthesise(FORMATS[fmt].joined(['p', 'u'], ''))
        for name in ('flow', 'open'):
            read = FORMATS[fmt].subscript(
                FORMATS[fmt].upright(name) if name == 'open' else FORMATS[fmt].italic(name), [index]
            )
            assert read in printed, (
                f'{fmt} reads {name} at the tuple of its members, in the order the legend lists them'
            )

    @pytest.mark.parametrize('fmt', FORMATS)
    def test_a_member_read_inside_a_spread_prints_as_the_index_of_the_member(self, fmt):
        """A gather inside a spread printed `capacity_{connection.unit((p, u))}`, which is `capacity_u`."""
        spec = varied(
            FRAGMENT,
            **{
                'parameters.capacity': {'dims': ['unit']},
                'variables.w': {'dims': ['unit', 'port']},
                'constraints.probe': {
                    'dims': ['unit', 'port'],
                    'expression': 'w <= at(flow * at(capacity, by=connection[unit]), by=connection[unit, port])',
                },
            },
        )
        printed = typeset(to_spec(spec), fmt)
        out = FORMATS[fmt]
        assert out.subscript(out.upright('capacity'), ['u']) in printed, (
            f'{fmt} reads capacity at the unit of the tuple'
        )

    @pytest.mark.parametrize('fmt', FORMATS)
    @pytest.mark.parametrize(
        ('missing', 'relation'),
        [pytest.param('absent', 'subset_of', id='a-subset'), pytest.param('refused', 'equal', id='the-full-product')],
    )
    def test_the_legend_prints_the_members(self, fmt, missing, relation):
        spec = to_spec(varied(FRAGMENT, **{'dimensions.connection.missing': missing}))
        ops = FORMATS[fmt].operators
        c, p, u = ((r'cal(%s)' if fmt == 'typst' else r'\mathcal{%s}') % letter for letter in 'CPU')
        assert f'{c} {ops[relation]} {p} {ops["times"]} {u}' in typeset(spec, fmt), f'{fmt} prints the product'
        relation = r'upright("connection")' if fmt == 'typst' else r'\mathrm{connection}'
        assert relation not in typeset(spec, fmt), 'the implied relation has no row of its own beside the product'

    def test_a_set_of_type_1_runs_along_a_dimension_with_members(self):
        """A type-1 set uses no order, so a dimension without one carries it."""
        sos = {'variables.flow.bounds.upper': 1, 'sos.pick': {'variable': 'flow', 'along': 'connection', 'type': 1}}
        assert to_spec(varied(MODEL, **sos)).sos['pick'].along == 'connection'

    @pytest.mark.parametrize(
        ('variables', 'unused'),
        [
            pytest.param(
                {'x': {'dims': ['snapshot']}},
                ['connection', 'from_unit', 'link', 'port', 'unit'],
                id='nothing-is-over-the-dimension',
            ),
            pytest.param(
                {'x': {'dims': ['connection']}}, ['from_unit', 'link', 'snapshot'], id='an-entry-is-over-the-dimension'
            ),
            pytest.param({'x': {'dims': ['link']}}, ['connection', 'snapshot'], id='a-member-is-an-alias'),
        ],
    )
    def test_the_implied_table_does_not_count_as_a_use(self, variables, unused):
        """The mapping the entry implies has a column over the dimension and each member, so it counted as reaching them."""
        spec = {
            'dimensions': {
                'unit': {},
                'port': {},
                'snapshot': {},
                'connection': {'over': ['unit', 'port']},
                'from_unit': {'alias': 'unit'},
                'link': {'over': ['from_unit', 'port']},
            },
            'variables': variables,
        }
        notes = sorted(note.subject for note in advice(spec) if note.kind == 'never-an-axis')
        assert notes == unused, (
            'an entry over the dimension reaches its members, and the implied dimension table reaches nothing'
        )

    def test_fragments_that_agree_on_the_members_merge(self):
        other = {
            'dimensions': {'port': {}, 'unit': {}, 'connection': {'over': ['port', 'unit']}},
            'variables': {'loss': {'dims': ['connection']}},
        }
        assert merge([FRAGMENT, other]).program.dimensions['connection'].over == ('port', 'unit')

    @pytest.mark.parametrize('canonical', [False, True])
    def test_a_spec_with_members_is_written_and_read_back(self, canonical):
        spec = to_spec(MODEL)
        assert to_spec(spec.to_yaml(canonical=canonical)).program == spec.program

    @pytest.mark.parametrize('fmt', FORMATS)
    def test_a_listed_pair_prints_as_membership_of_the_dimension(self, fmt):
        text = typeset(to_spec(FLAT), fmt)
        pair = r'\left( p,\ u \right) \in \mathcal{C}'
        member = {'latex': pair, 'markdown': pair, 'typst': '(p, u) in cal(C)'}
        assert member[fmt] in text

    @pytest.mark.parametrize(
        'second',
        [
            pytest.param("at(kind == 'b', by=connection[bus])", id='another-label'),
            pytest.param("not at(kind == 'a', by=connection[bus])", id='the-negation'),
        ],
    )
    def test_cases_split_by_a_lookup_in_the_flat_view_load(self, second):
        assert 'e' in to_spec(lookup_cases("kind == 'a'", second)).program.expressions

    def test_a_named_expression_holding_a_lookup_in_the_flat_view_is_read_in_two_entries(self):
        patch = {
            'expressions.local': 'at(tariff, by=connection[bus])',
            'constraints.each': {'dims': PAIRS, 'expression': 'flow <= local'},
            'constraints.per_unit': {
                'dims': ['unit', 'snapshot'],
                'expression': 'sum(flow, over=port) <= sum(local, over=port)',
            },
        }
        program = to_spec(varied(LOOKUPS, **patch)).program
        local = program.expressions['local'].expression
        assert local.dims == _OVER_PAIRS
        assert program.constraints['each'].rhs.dims == _OVER_PAIRS
        assert program.constraints['per_unit'].rhs.dims == ('unit',)

    @pytest.mark.parametrize(
        ('expression', 'dims'),
        [
            pytest.param('sum(p, over=generator) == load', ['snapshot'], id='a-sum'),
            pytest.param('sum(p, over=generator, by=generator[bus]) == load', ['snapshot', 'bus'], id='a-grouped-sum'),
            pytest.param(
                "shift(p, along=snapshot, offset=1, edge='wrap') == load",
                ['snapshot', 'generator'],
                id='a-wrapping-shift',
            ),
            pytest.param('shift(p, along=snapshot, offset=1) == load', ['snapshot', 'generator'], id='a-bare-shift'),
        ],
    )
    def test_declared_dimensions_still_pass(self, expression, dims):
        to_spec(_kwarg_model(expression, dims))

    def test_a_read_lands_on_the_dims_it_produces_and_reads_the_table(self):
        """The mask is over the subject of the mapping, and a tool attaches the dimension table as well as the operand."""
        mask = where_of("at(h == 'north', by=g[h])", Namespace(small_spec()), 'probe')
        assert mask is not None
        assert sorted(mask.dims) == ['g'], "'h' is read at g[h](g), so g is all the mask is over"
        assert mask.names_read == frozenset({'g'}), 'the dimension table is data a tool attaches, the label is not'

    @pytest.mark.parametrize(
        'declared',
        [
            pytest.param({'dtype': 'int'}, id='left-out'),
            pytest.param({'dtype': 'int', 'ordered': False}, id='written-false'),
            pytest.param({'dtype': 'int', 'ordered': True}, id='written-true'),
        ],
    )
    def test_a_dimension_writes_ordered_as_its_file_wrote_it(self, declared):
        """`ordered: false` was dropped on the way back out, so a file that wrote it did not round-trip unchanged."""
        spec = to_spec({'dimensions': {'t': declared}})
        assert spec.to_dict()['dimensions'] == {'t': declared}, 'the dimension writes the fields its file wrote'
        assert to_spec(spec.to_dict()) == spec

    @pytest.mark.parametrize(
        'dump',
        [
            pytest.param({'exclude_defaults': True}, id='exclude_defaults'),
            pytest.param({'exclude_unset': True}, id='exclude_unset'),
            pytest.param({'exclude': {'dimensions': {'t': {'ordered'}}}}, id='exclude'),
        ],
    )
    def test_a_dump_that_leaves_ordered_out_still_writes_the_dimension(self, dump):
        """The serializer dropped `ordered` with `del`, so a dump that had already left it out raised a KeyError."""
        spec = to_spec({'dimensions': {'t': {'dtype': 'int'}}})
        assert spec.model_dump(**dump)['dimensions'] == {'t': {'dtype': 'int'}}
