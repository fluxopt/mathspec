# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/mappings.md`, Mappings: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from mathspec import to_spec, typeset
from mathspec._dimensions import sorted_dims
from mathspec._resolution import Namespace
from mathspec._spelling import spelled
from mathspec._typesetting import to_markdown, typeset_line
from mathspec._yaml import parse_yaml
from mathspec.errors import LanguageError, SchemaError
from mathspec.program import (
    Axis,
    Cases,
    Column,
    DimensionTableDefined,
    DimensionTablePairComparison,
    Join,
    MissingBy,
    Sum,
    walk,
)
from tests.fixtures import (
    DISPATCH_MODEL,
    EXAMPLES,
    FLAT,
    H_LABELS,
    LOOKUPS,
    MASKED_PAIR,
    MISSING_BY_H,
    MODEL,
    PAIRS,
    SHARED_MEMBER,
    SMALL_MODEL,
    SPECS,
    SPREAD,
    base_spec,
    dims_of,
    dims_with,
    expression_of,
    flat_probe,
    lookup_cases,
    probe_constraint,
    raw_of,
    refusal_of,
    small_spec,
    up_model,
    varied,
)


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


_LOCAL = varied(
    LOOKUPS, **{'constraints.limit': {'dims': PAIRS, 'expression': 'flow <= at(tariff, by=connection[bus])'}}
)


SECTIONS = ('dimensions', 'parameters', 'variables', 'expressions', 'macros', 'constraints', 'piecewise', 'sos')


ENTRIES: dict[str, Any] = {
    'dimensions': {'dtype': 'str'},
    'parameters': {'dims': ['g']},
    'variables': {'dims': ['g']},
    'expressions': {'expression': 'c'},
    'macros': {'args': ['x'], 'template': 'x * 2'},
    'constraints': {'dims': ['g'], 'expression': 'p <= c'},
    'piecewise': {'along': 'g', 'dims': [], 'links': {'p': ['p', 'c'], 'q': ['q', 'c']}, 'method': 'convex'},
    'sos': {'variable': 'p', 'along': 'g', 'type': 1},
}


def _named(section: str, name: str) -> dict[str, Any]:
    model = copy.deepcopy(SMALL_MODEL)
    model.setdefault(section, {})[name] = ENTRIES[section]
    return model


def _cap(expression: str, **patch: Any) -> dict[str, Any]:
    """`SMALL_MODEL` with a parameter `d` over `h` and a constraint `cap` over `g` that states *expression*."""
    return {'parameters.d': {'dims': ['h']}, 'constraints.cap': {'dims': ['g'], 'expression': expression}, **patch}


_GOLDEN = Path(__file__).parent / 'typesetting' / 'golden' / 'model.yaml'


_OVER_PAIRS = ('port', 'unit')


class TestContract:
    @pytest.mark.parametrize(
        ('declared', 'read'),
        [
            pytest.param({'dim': 'h'}, 'refused', id='left-out-is-refused'),
            pytest.param({'dim': 'h', 'missing': 'refused'}, 'refused', id='refused'),
            pytest.param({'dim': 'h', 'missing': 'absent'}, 'absent', id='absent'),
        ],
    )
    def test_a_mapping_says_whether_every_label_of_its_subject_needs_a_label(self, declared, read):
        table = to_spec(varied(SMALL_MODEL, **{'mappings.g.second': declared})).program.dimension_tables['g']
        assert table.missing_at(['second']) == read
        assert table.missing_at(['h']) == 'refused', 'the reading of one mapping leaves the other as declared'
        assert table.partial == (('second',) if read == 'absent' else ()), (
            'the dimension table lists the mappings that may give none'
        )

    def test_a_lookup_carries_the_whole_key_and_what_the_operand_brings_beside_it(self):
        assert dims_of('at(zone_load, by=generator[zone])') == {'generator', 'snapshot'}, (
            'the lookup is over the key of the mapping and the dims of its operand beside the column it reads'
        )

    def test_a_sum_joins_on_a_key_column_and_a_value_column_together(self):
        assert dims_of('sum(p * load, over=[generator, bus], by=generator[zone])') == {'snapshot', 'zone'}, (
            'the summed dims go, and the grouping column comes in'
        )

    @pytest.mark.parametrize(
        ('where', 'dims', 'reads', 'shown'),
        [
            pytest.param(
                'at(has_curve, by=cost_of[curve])',
                ['cost_of'],
                {'has_curve', 'cost_of'},
                {'has_curve', 'curve'},
                id='the-key-that-arrives-is-a-dimension-with-members',
            ),
            pytest.param(
                'at(has_cost, by=curve[flow, effect])',
                ['curve'],
                {'has_cost', 'curve'},
                {'has_cost', 'flow', 'effect'},
                id='the-read-names-several-columns',
            ),
        ],
    )
    def test_a_read_names_several_columns_as_an_expression_does(self, where, dims, reads, shown):
        """A where string reads several columns of one dimension table, as an expression does (#781)."""
        spec = to_spec(
            {
                'dimensions': {name: {'dtype': 'str'} for name in ('curve', 'effect', 'flow')}
                | {'cost_of': {'over': ['flow', 'effect'], 'missing': 'refused'}},
                'mappings': {
                    'cost_of': {'curve': {'dim': 'curve'}},
                    'curve': {'flow': {'dim': 'flow'}, 'effect': {'dim': 'effect'}},
                },
                'parameters': {
                    'has_curve': {'dims': ['curve'], 'dtype': 'bool'},
                    'has_cost': {'dims': ['flow', 'effect'], 'dtype': 'bool'},
                },
                'variables': {'x': {'dims': dims}},
                'constraints': {'k': {'dims': dims, 'where': where, 'expression': 'x >= 0'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
            }
        )
        mask = spec.program.constraints['k'].where
        assert mask is not None
        assert sorted(mask.dims) == dims, 'the read lands on the columns the other end names'
        assert mask.names_read == reads, 'a tool attaches the dimension table as well as the operand'
        assert to_spec(spec.to_yaml()).program == spec.program, 'the where string reads back to the same mask'
        for fmt in ('markdown', 'latex', 'typst'):
            printed = typeset_line(spec, 'k', fmt).replace('\\_', '_')
            assert all(name in printed for name in shown), (
                f'{fmt} prints the operand and the mapping it is read through'
            )


class TestRefusals:
    def test_cases_that_both_admit_a_lookup_in_the_flat_view_are_refused(self):
        with pytest.raises(
            LanguageError, match=r"cases 'a' and 'b' both claim the value where kind through connection\[bus\] is 'a'"
        ):
            to_spec(lookup_cases("kind == 'a'", "at(kind != 'b', by=connection[bus])"))

    def test_a_text_that_is_not_a_model_says_how_a_string_was_read(self):
        with pytest.raises(SchemaError, match=r'YAML text: the file holds a .*, not a mapping of sections'):
            to_spec('- dimensions\n- variables\n')

    def test_a_masked_parameter_is_not_read_as_its_fill_outside_the_mask(self):
        cases = {'low': {'when': 'NOT cost > -1', 'expression': 1}, 'high': {'when': 'NOT cost < 1', 'expression': 2}}
        patch = {
            'parameters.cost': {'dims': ['g', 'h'], 'missing': 0},
            'expressions.level': {'dims': ['g', 'h'], 'cases': cases, 'otherwise': 0},
        }
        assert small_spec(**patch).program.expressions['level'] is not None, (
            'unmasked, a missing row reads 0 and no case holds'
        )
        masked = {**patch, **MASKED_PAIR, 'parameters.cost': {**patch['parameters.cost'], 'where': 'pair[g, h]'}}
        assert "cases 'high' and 'low' both claim the value where cost has no row" in refusal_of(**masked)

    def test_a_budget_message_names_a_parameter_read_at_two_coordinates_once(self):
        labels = [f'l{i}' for i in range(8)]
        unequal = ' and '.join(f'cap != {i}.5' for i in range(12))
        a = f'at({unequal}, by=tech[parent]) and {unequal} and q > 0'
        b = f'at({unequal} and cap > 100, by=tech[parent]) and {unequal} and cap > 100 and q < 0'
        spec = varied(
            up_model({label: i for i, label in enumerate(labels[:-1])}, 7, a, b),
            **{'dimensions.kind.one_of': labels, 'parameters.q': {'dims': ['tech']}},
        )
        message = refusal_of(spec)
        assert "because a missing row of 'cap' reads as one of several values" in message

    @pytest.mark.parametrize(
        'name',
        [
            pytest.param('', id='empty'),
            pytest.param(' ', id='a-space'),
            pytest.param('a b', id='two-words'),
            pytest.param('1x', id='leading-digit'),
            pytest.param('a-b', id='a-hyphen'),
            pytest.param('a.b', id='a-dot'),
            pytest.param(' x', id='a-leading-space'),
            pytest.param('(x)', id='a-name-in-brackets'),
        ],
    )
    @pytest.mark.parametrize('section', SECTIONS)
    def test_a_name_no_expression_could_write_is_refused(self, section: str, name: str):
        with pytest.raises(LanguageError, match='is not a name'):
            to_spec(_named(section, name))


class TestEdgeCases:
    def test_a_value_column_added_to_a_mapping_changes_no_call(self):
        wider = {'mappings.snapshot.rep': {'dim': 'snapshot'}, 'mappings.snapshot.alt': {'dim': 'snapshot'}}
        before = dims_of('sum(p, over=snapshot, by=snapshot[rep])')
        assert dims_with('sum(p, over=snapshot, by=snapshot[rep])', **wider) == before == {'snapshot', 'generator'}, (
            'a second value column leaves a call that names the first as it was'
        )
        assert dims_with('sum(p, over=snapshot, by=snapshot[alt])', **wider) == before, (
            'the new column is grouped by where it is named'
        )

    def test_a_member_column_is_compared_with_a_column_of_a_mapping_keyed_alike(self):
        """Rule 2 of #1011: the implied dimension table is a mapping in a comparison of two columns, as on main."""
        constraint = {
            'dims': ['connection'],
            'expression': 'sent <= 1',
            'where': 'connection[unit] == connection[spare]',
        }
        spec = to_spec(varied(MODEL, **SHARED_MEMBER, **{'constraints.probe': constraint}))
        pair = DimensionTablePairComparison('connection', 'unit', 'connection', 'spare', '==', ('connection',))
        assert spec.program.constraints['probe'].where.atoms == (pair,)

    @pytest.mark.parametrize(
        'by',
        [
            pytest.param('connection[unit, port]', id='as-declared'),
            pytest.param('connection[port, unit]', id='swapped'),
        ],
    )
    def test_at_spreads_an_operand_over_the_dimension_onto_its_members(self, by):
        """Rule 6 of #1011: `at` by every member of the dimension its operand is over was refused as a lookup that joins on what the operand lacks."""
        patch = probe_constraint(f'w <= at(flow, by={by})', ['unit', 'port', 'snapshot'])
        spread = to_spec(varied(SPREAD, **patch)).program.constraints['probe'].rhs
        assert isinstance(spread, Join)
        assert spread.dims == ('port', 'snapshot', 'unit'), 'the dimension goes and its members arrive'
        assert spread.columns.joined == ('connection',), 'the operand is matched on the tuple'
        assert spread.columns.grouped == ('port', 'unit'), 'every member arrives, sorted by role'
        assert spread.columns.axes == (), 'the members identify one tuple, so the join opens no axis to sum'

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
    def test_a_spread_loads_in_a_constraint(self, expression, frame):
        """Rule 6 of #1011: each of these was refused, as an `at` that joins on a member the operand lacks."""
        row = to_spec(varied(SPREAD, **probe_constraint(expression, frame))).program.constraints['probe']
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
                {'variables.w.bounds.upper': 'at(limit, by=connection[unit, port])'},
                lambda program: program.variables['w'].upper,
                ('port', 'unit'),
                id='a-bound',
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
    def test_a_spread_loads_in_an_entry_that_is_no_constraint(self, patch, read, dims):
        """Rule 6 of #1011: a spread reads as a lookup does in every entry, and the rewrite a refused `by:` suggests loads."""
        assert read(to_spec(varied(SPREAD, **patch)).program).dims == dims, 'the entry is over the dims the reads bring'

    @pytest.mark.parametrize(
        ('fmt', 'read'),
        [
            pytest.param('latex', r'\mathrm{tariff}_{\mathrm{bus}(p,\ u),u}', id='latex'),
            pytest.param('markdown', r'\mathrm{tariff}_{\mathrm{bus}(p,\ u),u}', id='markdown'),
            pytest.param('typst', 'upright("tariff")_(upright("bus")(p, u),u)', id='typst'),
        ],
    )
    def test_a_lookup_in_the_flat_view_prints_the_mapping_at_the_members(self, fmt, read):
        assert read in typeset(to_spec(_LOCAL), fmt)

    @pytest.mark.parametrize(
        'entry',
        [pytest.param({'one_of': ['north', 'south']}, id='a-one-of'), pytest.param({'dtype': 'str'}, id='no-one-of')],
    )
    def test_the_spec_written_back_out_reads_as_itself(self, entry):
        """A dimension that lists its labels under ``one_of`` refuses a condition naming another (#519)."""
        spec = small_spec(**{'dimensions.h': entry})
        assert to_spec(parse_yaml(spec.to_yaml())) == spec
        assert ('one_of' in spec.to_yaml()) == ('one_of' in entry), 'one_of is written only where the file lists one'

    def test_a_number_as_an_expression_reads_back_as_the_string_it_is_written_as(self):
        """`expression: 0` is a constant, and YAML reads it as an int rather than a string."""
        model = small_spec(**{'expressions.always': {'expression': 1.5}})
        assert to_spec(model.to_dict()).expressions['always'].expression == '1.5'

    @pytest.mark.parametrize('name', ['and', 'OR', 'Not', 'true', 'False'])
    @pytest.mark.parametrize('section', SECTIONS)
    def test_a_word_of_the_language_is_no_name(self, section: str, name: str):
        """An entry named `true` or `false` loaded, and a read of it was the literal (#1054)."""
        message = refusal_of(_named(section, name))
        assert f'{section}: {name!r} is not a name.' in message, 'the section and the name the file wrote'
        assert 'It may not be one of AND, OR, NOT, True and False' in message, 'and the rule the name breaks'

    def test_each_entry_is_resolved_once_however_many_readers(self, monkeypatch):
        """Loading, lowering and typesetting a model resolve each expression and where string once (#401)."""
        from mathspec import _lowering as lowering
        from mathspec import _resolution as resolution

        seen: list[tuple[str, str]] = []

        def recorded(door):
            def record(*args, **kwargs):
                seen.append((door.__name__, args[2]))
                return door(*args, **kwargs)

            return record

        doors = (resolution.resolve_expression, resolution.resolve_constraint_text, resolution.resolve_condition_text)
        for module in (lowering, resolution):
            for door in doors:
                monkeypatch.setattr(module, door.__name__, recorded(door))

        spec = to_spec(
            varied(
                DISPATCH_MODEL,
                **{
                    'variables.p.where': 'p_max > 0',
                    'expressions.headroom': {
                        'dims': ['snapshot', 'generator'],
                        'cases': {'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max'}},
                        'otherwise': 'p_max - p',
                    },
                    'constraints.spare': {'dims': ['snapshot', 'generator'], 'expression': 'p <= headroom'},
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
        )
        _ = spec.program
        to_markdown(spec)

        assert sorted(seen) == [
            ('resolve_condition_text', "Assumption 'curve_complete'"),
            ('resolve_condition_text', "Assumption 'curve_complete', where"),
            ('resolve_condition_text', "Constraint 'balance'"),
            ('resolve_condition_text', "Constraint 'spare'"),
            ('resolve_condition_text', "Named expression 'headroom', case 'opening'"),
            ('resolve_condition_text', "Variable 'op_cost'"),
            ('resolve_condition_text', "Variable 'p'"),
            ('resolve_condition_text', "piecewise 'curve' where"),
            ('resolve_constraint_text', "Constraint 'balance'"),
            ('resolve_constraint_text', "Constraint 'spare'"),
            ('resolve_expression', "Named expression 'headroom', case 'opening'"),
            ('resolve_expression', "Named expression 'headroom', otherwise"),
            ('resolve_expression', 'The objective'),
            ('resolve_expression', "Variable 'p' bounds.upper"),
            ('resolve_expression', "piecewise 'curve' link 'op_cost'"),
            ('resolve_expression', "piecewise 'curve' link 'p'"),
        ], 'every expression and condition position once, under the context validation reads it in, and nothing after'

    @pytest.mark.parametrize(
        ('expression', 'fill'),
        [
            pytest.param('p <= at(d, by=g[h], missing=0)', 0.0, id='zero'),
            pytest.param('p <= at(d, by=g[h], missing=2.5)', 2.5, id='another-number-over-data'),
            pytest.param('p <= at(d, by=g[h], missing=-1)', -1.0, id='a-negative-number'),
            pytest.param('p + at(r, by=g[h], missing=0) <= 1', 0.0, id='zero-over-a-variable'),
            pytest.param("p <= at(d, by=g[h], missing='absent')", None, id='absent-says-what-leaving-it-out-says'),
            pytest.param('p <= at(d, by=g[h])', None, id='left-out'),
        ],
    )
    def test_a_lookup_states_what_stands_where_it_reads_nothing(self, expression, fill):
        """`at(x, by=…, missing=)` loads, and the lookup it builds carries the fill (#1093)."""
        program = to_spec(varied(SMALL_MODEL, **_cap(expression))).program
        (join,) = (
            n for n in walk(program.constraints['cap'].lhs, program.constraints['cap'].rhs) if isinstance(n, Join)
        )
        assert join.fill == fill
        assert program.footprint.fills == (frozenset() if fill is None else {'g'}), (
            'the footprint names a filled dimension table'
        )

    @pytest.mark.parametrize('path', [*SPECS, _GOLDEN], ids=lambda p: p.relative_to(EXAMPLES.parent).as_posix())
    def test_every_constraint_reads_back_from_its_spelling(self, path):
        raw = raw_of(path)
        program = to_spec(path).program
        respelled = copy.deepcopy(raw)
        written = []
        for name, entry in raw.get('constraints', {}).items():
            row = program.constraints[name]
            if 'expression' in entry and not isinstance(row.lhs, Cases) and not isinstance(row.rhs, Cases):
                respelled['constraints'][name]['expression'] = f'{spelled(row.lhs)} {row.sense} {spelled(row.rhs)}'
                written.append(name)
        again = to_spec(respelled).program
        for name in written:
            assert again.constraints[name] == program.constraints[name], respelled['constraints'][name]['expression']

    def test_a_join_opens_an_axis_for_the_column_it_drops_and_the_sum_over_it_closes_it(self):
        """A map into its own dimension drops and adds one dimension, so the axis the join opens stands for the column."""
        s = base_spec()
        node = expression_of('sum(p, over=snapshot, by=snapshot[rep])', Namespace(s), 't')
        assert isinstance(node, Sum) and isinstance(node.operand, Join)
        assert node.over == (Axis('snapshot', Column('snapshot', 'snapshot')),), (
            'the sum stands over the axis the join opens'
        )
        assert set(node.dims) == {'generator', 'snapshot'}, 'and the sum over it leaves the frame the row keeps'

    @pytest.mark.parametrize(
        ('expression', 'dims'),
        [
            pytest.param('at(zone_cap, by=gen_zone[zone])', {'gen_zone'}, id='an-operand-over-no-member-lands-on-it'),
            pytest.param(
                'at(at(zone_cap, by=gen_zone[zone]), by=gen_zone[generator, snapshot])',
                {'generator', 'snapshot'},
                id='a-second-at-spreads-it-onto-the-members',
            ),
            pytest.param(
                'at(zone_load, by=gen_zone[zone])', {'generator', 'snapshot'}, id='an-operand-over-a-member-stays-flat'
            ),
            pytest.param(
                'at(zone_load, by=gen_zone[snapshot, zone])', {'gen_zone'}, id='an-operand-read-at-a-named-member-lands'
            ),
        ],
    )
    def test_a_lookup_through_a_mapping_of_a_dimension_with_members_is_over_it_or_over_its_members(
        self, expression, dims
    ):
        assert dims_of(expression) == dims

    def test_a_where_over_the_dimension_reads_the_same_mapping_by_the_dimension(self):
        spec = to_spec(varied(FLAT, **{'variables.sent': {'dims': ['connection'], 'where': 'connection[backup]'}}))
        assert spec.program.variables['sent'].where.atoms == (
            DimensionTableDefined('connection', ('connection',), 'backup'),
        )

    @pytest.mark.parametrize(
        ('expression', 'dims', 'grouped'),
        [
            pytest.param(
                'sum(flow, over=[unit, port], by=connection[bus]) == load', ['bus', 'snapshot'], ('bus',), id='sum'
            ),
            pytest.param(
                'sum(flow, over=port, by=connection[bus]) >= 0',
                ['unit', 'bus', 'snapshot'],
                ('unit', 'bus'),
                id='sum-over-one-member',
            ),
            pytest.param(
                'sum(flow, over=[unit, port], by=connection[backup]) >= 0',
                ['bus', 'snapshot'],
                ('backup',),
                id='sum-by-a-mapping-that-may-hold-no-label',
            ),
        ],
    )
    def test_a_sum_of_an_operand_over_the_members_joins_the_flat_view(self, expression, dims, grouped):
        program = to_spec(flat_probe(expression, dims)).program
        join = program.constraints['probe'].lhs.operand
        assert isinstance(join, Join)
        assert join.columns.table is program.dimension_tables['connection'].flat
        assert join.columns.joined == _OVER_PAIRS
        assert join.columns.grouped == grouped

    @pytest.mark.parametrize(
        ('written', 'node', 'dims'),
        [
            pytest.param(4, 'Constant', (), id='a-number'),
            pytest.param('c', 'ParameterReference', ('g',), id='a-parameter'),
            pytest.param('at(ch, by=g[h])', 'Join', ('g',), id='a-parameter-looked-up-through-a-mapping'),
            pytest.param('at(cht, by=g[h])', 'Join', ('g', 't'), id='a-lookup-that-keeps-a-dimension-of-the-variable'),
        ],
    )
    def test_a_bound_is_a_number_a_parameter_or_a_lookup_of_one(self, written, node, dims):
        """`upper: "at(ch, by=g[h])"` was refused as an expression, so a bound per member had to be precomputed per unit."""
        model = varied(
            SMALL_MODEL,
            **{
                'dimensions.t': {},
                'parameters.ch': {'dims': ['h']},
                'parameters.cht': {'dims': ['h', 't']},
                'variables.p': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': written}},
            },
        )
        upper = to_spec(model).program.variables['p'].upper
        assert type(upper).__name__ == node
        assert upper.dims == dims, 'a bound spans the variable dims it is read over, and no other'

    @pytest.mark.parametrize(
        ('written', 'read'),
        [
            pytest.param(MISSING_BY_H, MissingBy('g', 'h', {'north': 0, 'south': -1}, 1), id='a-value-per-label'),
            pytest.param(
                {'by': 'g[h]', 'fill': {'north': 'absent'}},
                MissingBy('g', 'h', {'north': 'absent'}),
                id='otherwise-refused',
            ),
        ],
    )
    def test_a_parameter_reads_a_missing_row_by_a_mapping(self, written, read):
        spec = small_spec(**H_LABELS, **{'parameters.c.missing': written})
        assert spec.program.parameters['c'].missing == read
        assert to_spec(spec.to_yaml()) == spec, 'the mapping form writes back the file it read'

    def test_a_parameter_reads_a_missing_row_by_one_of_several_mappings(self):
        """The column names which label a coordinate reads, so the dimension may have other mappings beside it."""
        spec = small_spec(
            **{
                'dimensions.technology': {'dtype': 'str', 'one_of': ['solar', 'wind']},
                'mappings.g.technology': {'dim': 'technology'},
                'parameters.c.missing': {'by': 'g[technology]', 'fill': {'wind': 0}},
            }
        )
        assert spec.program.parameters['c'].missing == MissingBy('g', 'technology', {'wind': 0})
        assert to_spec(spec.to_yaml()) == spec, 'the column survives a round trip through YAML'

    def test_a_bound_looked_up_through_a_mapping_takes_a_fill(self):
        program = to_spec(
            varied(
                SMALL_MODEL,
                **{'parameters.ch': {'dims': ['h']}, 'variables.p.bounds.upper': 'at(ch, by=g[h], missing=0)'},
            )
        ).program
        upper = program.variables['p'].upper
        assert isinstance(upper, Join)
        assert upper.fill == 0
        assert program.footprint.fills == {'g'}, 'a bound counts in the footprint'

    @pytest.mark.parametrize('name', ['android', 'not_before', 'x_or_y', 'true_flag', 'inflow', 'Inf', 'falsetto'])
    def test_a_name_that_only_contains_a_word_loads(self, name: str):
        assert name in to_spec(_named('parameters', name)).parameters

    def test_an_ordinary_name_still_loads(self):
        assert 'headroom_2' in small_spec(**{'parameters.headroom_2': {'dims': ['g']}}).parameters
