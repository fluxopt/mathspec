# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/piecewise.md`, Piecewise curves and SOS: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import get_args

import pytest

from mathspec import _piecewise as piecewise
from mathspec import to_spec, typeset_line
from mathspec._piecewise import expand_piecewise
from mathspec.errors import LanguageError, SchemaError
from mathspec.program import Assumption, Join, Translate, VariableReference, WindowSum, assumption_message, walk
from mathspec.spec import Curvature, Spec
from tests.fixtures import DISPATCH_MODEL, SMALL_MODEL, expanded, raw_of, spec_of, varied

NONCONVEX_YAML = """
dimensions:
  snapshot: {dtype: int, ordered: true}
  bp: {dtype: int, ordered: true}

parameters:
  load: {dims: [snapshot]}
  bp_x: {dims: [bp]}
  bp_y: {dims: [bp]}

variables:
  p:
    dims: [snapshot]
    bounds: {lower: 0, upper: 100}
  op_cost:
    dims: [snapshot]
    bounds: {lower: 0}

piecewise:
  cost_curve:
    along: bp
    dims: [snapshot]
    links:
      p: [p, bp_x]
      op_cost: [op_cost, bp_y]

constraints:
  balance:
    dims: [snapshot]
    expression: p == load

objective:
  sense: minimize
  expression: sum(op_cost, over=snapshot)
"""
"""Larger than a minimal probe on purpose: a curve that exercises adjacency
binaries and links is not something a smaller one can stand in for."""


GATED = varied(
    raw_of(NONCONVEX_YAML),
    **{'variables.u': {'dims': ['snapshot'], 'domain': 'binary'}, 'piecewise.cost_curve.activity': 'u'},
)


LP = varied(
    raw_of(NONCONVEX_YAML),
    **{
        'piecewise.cost_curve.method': 'lp',
        'piecewise.cost_curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=']},
        'variables.running': {'dims': ['snapshot'], 'domain': 'binary'},
    },
)
"""The convex curve stated as its segment lines, plus a binary the method cannot gate on."""


RAGGED = {'parameters.bp_x.missing': 0, 'parameters.bp_y.missing': 0}
"""The values tables of a curve under a ragged ``where:``, which stop where the curve stops."""


LP_MASKED = varied(LP, **RAGGED, **{'piecewise.cost_curve.where': 'bp_x'})
"""The ``lp`` curve masked by one of its own values-parameters, so every check an entry can carry is on it."""


TWO_DIM = varied(
    raw_of(NONCONVEX_YAML),
    **{
        'dimensions.generator': {'dtype': 'str'},
        'piecewise.cost_curve.dims': ['snapshot', 'generator'],
        'parameters.bp_x.dims': ['generator', 'bp'],
        'parameters.bp_y.dims': ['generator', 'bp'],
        'variables.p.dims': ['snapshot', 'generator'],
        'variables.op_cost.dims': ['snapshot', 'generator'],
        'constraints.balance.expression': 'sum(p, over=generator) == load',
        'objective.expression': 'sum(op_cost)',
    },
)
"""Two dims in the frame, so the emitted ``dims`` has an order to get wrong."""


LP_CONCAVE = varied(
    raw_of(NONCONVEX_YAML),
    **{
        'piecewise.cost_curve.method': 'lp',
        'piecewise.cost_curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '<=']},
    },
)
"""``lp`` bounded the other way: the same curve read as its lower envelope."""


CONVEX = varied(raw_of(NONCONVEX_YAML), **{'piecewise.cost_curve.method': 'convex'})
"""Both links pinned, so nothing says which way the weights are pushed."""


CONVEX_BOUNDED = varied(
    CONVEX, **{'piecewise.cost_curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=']}}
)
"""The hull bounded below, which is the same relaxation ``lp`` states as its segment lines."""


CONVEX_BOUNDED_BELOW = varied(
    CONVEX, **{'piecewise.cost_curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '<=']}}
)
"""The hull bounded above, so the binding side is the upper one."""


_CURVATURE_CASES = [
    pytest.param(raw_of(NONCONVEX_YAML), None, id='adjacency-takes-any-shape'),
    pytest.param(CONVEX, 'either', id='convex-pinned-both-ways-states-a-single-bend'),
    pytest.param(CONVEX_BOUNDED, 'convex', id='convex-bounded-above-states-a-convex-curve'),
    pytest.param(CONVEX_BOUNDED_BELOW, 'concave', id='convex-bounded-below-states-a-concave-curve'),
    pytest.param(LP, 'convex', id='lp-bounded-above-states-a-convex-curve'),
    pytest.param(LP_CONCAVE, 'concave', id='lp-bounded-below-states-a-concave-curve'),
]
"""Named so the completeness check below can read the answers back off them."""


MASKED = varied(
    TWO_DIM,
    **{'parameters.has_curve': {'dims': ['generator'], 'dtype': 'bool'}, 'piecewise.cost_curve.where': 'has_curve'},
)
"""A curve only some members have: the frame is two dims, and the mask names one of them."""


WALKED = raw_of("""
dimensions:
  snapshot: { dtype: int }
  generator: { dtype: str }
  flow: { dtype: str }
  bp: { dtype: int, ordered: true }
mappings: { flow: { generator: { dim: generator } } }
parameters: { load: { dims: [snapshot] }, bp_power: { dims: [flow, bp] }, bp_fuel: { dims: [generator, bp] } }
variables:
  power: { dims: [flow, snapshot], bounds: { lower: 0 } }
  fuel: { dims: [generator, snapshot], bounds: { lower: 0 } }
piecewise:
  coupling:
    along: bp
    dims: [generator, snapshot]
    links: { power: { expression: power, values: bp_power, by: "flow[generator]" }, fuel: [fuel, bp_fuel] }
constraints: { balance: { dims: [snapshot], expression: "sum(power, over=flow) == load" } }
objective: { sense: minimize, expression: sum(fuel) }
""")
"""fluxopt's converter: one curve per generator, tying however many flows the
mapping gives it. The link that carries `flow` walks the mapping from the
curve's `generator` to its own `flow`."""


WALKED_RAGGED = {'parameters.bp_power.missing': 0, 'parameters.bp_fuel.missing': 0}
"""The values tables of the walked curve under a ragged ``where:``, which stop where the curve stops."""


RUNNING = 'at(running, by=converter[status_entity])'
"""The status binary as the curve of each converter reads it."""


COMMITTED = {
    'dimensions': {
        'converter': {'dtype': 'str'},
        'status_entity': {'dtype': 'str'},
        'snapshot': {'dtype': 'int'},
        'bp': {'dtype': 'int', 'ordered': True},
    },
    'mappings': {'converter': {'status_entity': {'dim': 'status_entity', 'missing': 'absent'}}},
    'parameters': {'bp_p': {'dims': ['converter', 'bp']}, 'bp_fuel': {'dims': ['converter', 'bp']}},
    'variables': {
        'running': {'dims': ['status_entity', 'snapshot'], 'domain': 'binary'},
        'p': {'dims': ['converter', 'snapshot']},
        'fuel': {'dims': ['converter', 'snapshot']},
    },
    'piecewise': {
        'curve': {
            'along': 'bp',
            'dims': ['converter', 'snapshot'],
            'links': {'p': ['p', 'bp_p'], 'fuel': ['fuel', 'bp_fuel']},
            'method': 'sos2',
            'activity': RUNNING,
        }
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(fuel)'},
}
"""fluxopt's unit commitment: the on/off binary is over the entities that carry a status, and the curve over converters."""


STATUS_MASKED = {
    'parameters.committable': {'dims': ['status_entity'], 'dtype': 'bool'},
    'variables.running.where': 'committable',
}
"""The status only committable entities have."""


COMMITTABLE = STATUS_MASKED | {'variables.running.missing': 0}
"""The status only committable entities have, read as 0 elsewhere."""


CURVED = varied(
    WALKED, **{'parameters.curved': {'dims': ['generator'], 'dtype': 'bool'}, 'piecewise.coupling.where': 'curved'}
)
"""fluxopt's system: only some generators run on a curve, and the rest have none at all."""


PARTIAL = {'mappings.flow.generator': {'dim': 'generator', 'missing': 'absent'}}
"""The mapping of the walk with a flow that belongs to no generator."""


INVESTED = {
    'dimensions': {name: {'dtype': 'str'} for name in ('cost_curve', 'effect', 'flow')}
    | {'bp': {'dtype': 'int', 'ordered': True}, 'cost_of': {'over': ['flow', 'effect'], 'missing': 'refused'}},
    'mappings': {'cost_of': {'cost_curve': {'dim': 'cost_curve'}}},
    'parameters': {
        'has_cost_curve': {'dims': ['cost_curve'], 'dtype': 'bool'},
        'size_bp': {'dims': ['cost_curve', 'bp']},
        'cost_bp': {'dims': ['cost_of', 'bp']},
    },
    'variables': {'size': {'dims': ['cost_curve']}, 'invest': {'dims': ['cost_of']}},
    'piecewise': {
        'invest_curve': {
            'along': 'bp',
            'dims': ['cost_curve'],
            'where': 'has_cost_curve',
            'links': {
                'size': ['size', 'size_bp'],
                'cost': {'expression': 'invest', 'values': 'cost_bp', 'by': 'cost_of[cost_curve]'},
            },
        }
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(invest)'},
}
"""fluxopt's investment cost curve (fluxopt/fluxopt#26): each effect of a sized flow is read off its curve."""


RUNS = raw_of("""
dimensions.run: { over: [flow, snapshot], missing: refused }
mappings.run.generator: { dim: generator }
parameters.bp_run: { dims: [run, bp] }
piecewise.coupling.links.power:
  expression: "at(power, by=run[flow, snapshot])"
  values: bp_run
  by: "run[snapshot, generator]"
""")
"""A flow has a generator at each snapshot `run` lists, so the walk reads the curve at a run's generator and snapshot."""


THREE_WAY = varied(
    raw_of(NONCONVEX_YAML),
    **{'parameters.bp_z': {'dims': ['bp']}, 'variables.heat': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
)
"""Three quantities on one curve, two of them bounded rather than pinned."""


INCREMENTAL = varied(
    WALKED,
    **{
        'parameters.committable': {'dims': ['generator'], 'dtype': 'bool'},
        'variables.status': {'dims': ['generator', 'snapshot'], 'domain': 'binary', 'where': 'committable'},
        'piecewise.coupling.method': 'incremental',
        'piecewise.coupling.activity': 'status',
    },
)
"""The walked curve stated incrementally, switched by a status only committable generators have."""


FILLED = 'sum({delta} * (shift({v}, along=bp, offset=-1, edge=0) - {v}), over=bp)'
"""What every incremental link adds to its value at the first breakpoint: each segment's filled rise."""


STATUS = 'at(Link_status, by=link_output[link])'
"""PyPSA's committable link: one efficiency curve per output port, switched by the status of the link it belongs to.
The link's status as the curve of each of its output ports reads it."""


PORTED = {
    'dimensions': {
        'link': {'dtype': 'str'},
        'link_output': {'dtype': 'str'},
        'snapshot': {'dtype': 'int'},
        'bp': {'dtype': 'int', 'ordered': True},
    },
    'mappings': {'link_output': {'link': {'dim': 'link'}}},
    'parameters': {
        'bp_in': {'dims': ['link_output', 'bp']},
        'bp_out': {'dims': ['link_output', 'bp']},
        'Link_committed': {'dims': ['link', 'snapshot'], 'dtype': 'bool'},
    },
    'variables': {
        'Link_status': {'dims': ['link', 'snapshot'], 'domain': 'binary', 'where': 'Link_committed'},
        'Link_p': {'dims': ['link', 'snapshot']},
        'Link_p_out': {'dims': ['link_output', 'snapshot']},
    },
    'piecewise': {
        'efficiency': {
            'along': 'bp',
            'dims': ['link_output', 'snapshot'],
            'method': 'incremental',
            'links': {'input': ['at(Link_p, by=link_output[link])', 'bp_in'], 'output': ['Link_p_out', 'bp_out']},
            'activity': STATUS,
        }
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(Link_p)'},
}


FIRST = 'position(bp) == 0'
"""Where an incremental link row stands: its first breakpoint."""


UNITS = {
    'dimensions.unit': {'dtype': 'str'},
    'mappings.generator.unit': {'dim': 'unit'},
    'variables.status': {'dims': ['unit', 'snapshot'], 'domain': 'binary'},
    'piecewise.coupling.activity': 'at(status, by=generator[unit])',
}
"""A status per unit, which each generator reads through the unit it belongs to."""


UNIT_STATUS = 'at(at(status, by=generator[unit]), by=flow[generator])'
"""The unit's status as a flow's row reads it, through its generator."""


PICKED = varied(
    SMALL_MODEL,
    **{
        'parameters.floor': {'dims': ['g']},
        'parameters.ch': {'dims': ['h']},
        'variables.p.bounds': {'lower': 0, 'upper': 10},
        'constraints': {'used': {'dims': ['g'], 'expression': 'p <= c'}},
        'sos': {'pick': {'variable': 'p', 'along': 'g', 'type': 1}},
    },
)
"""A set over a bounded member, which is the smallest model `expand('sos')` acts on."""


CURVE = raw_of("""
dimensions: { snapshot: { dtype: int }, bp: { dtype: int, ordered: true } }
parameters: { load: { dims: [snapshot] }, bp_x: { dims: [bp] }, bp_y: { dims: [bp] } }
variables:
  p: { dims: [snapshot], bounds: { lower: 0, upper: 100 } }
  op_cost: { dims: [snapshot], bounds: { lower: 0 } }
piecewise:
  cost_curve: { along: bp, dims: [snapshot], method: sos2, links: { p: [p, bp_x], op_cost: [op_cost, bp_y] } }
constraints: { balance: { dims: [snapshot], expression: p == load } }
objective: { sense: minimize, expression: "sum(op_cost, over=snapshot)" }
""")
"""The curve of `examples/sos.yaml`, as a dict a test can vary."""


EXPANSIONS = Path(__file__).parent / 'expand'
"""One directory per rule: a `before.yaml`, and the `after.yaml` it expands to,
written by hand. A name ending in `-piecewise` or `-sos` asks for that kind
alone, and any other name asks for both."""

SMALL_CURVE = {
    'parameters.bx': {'dims': ['h']},
    'parameters.by': {'dims': ['h']},
    'variables.s': {'dims': ['g']},
    'piecewise.curve': {
        'along': 'h',
        'dims': ['g'],
        'links': {'p': ['p', 'bx'], 's': ['s', 'by']},
        'method': 'convex',
    },
}
"""`fixtures.SMALL_MODEL` plus a two-link curve over its second dimension, so an
entry's own parameters stand beside ordinary ones in one model."""

UNDER_WHERE = {'piecewise.curve.where': 'bx', 'parameters.bx.missing': 0, 'parameters.by.missing': 0}
"""A curve under a ragged `where:` names what a missing row of each values table means."""

REFUSED = {'mappings.converter.status_entity.missing': 'refused'}
"""A mapping that gives every converter a status entity."""

SHAPES = r'Write activity: <variable>, or activity: at\(<variable>, by=<subject>\[<mapping>\]\)\.'
"""What every malformed gate is refused with: the two shapes it may take."""

POWER_ONLY = {
    'piecewise.coupling.links': {'power': {'expression': 'power', 'values': 'bp_power', 'by': 'flow[generator]'}},
    'objective.expression': 'sum(power)',
}
"""The walked link alone, which the mapping gives its arity."""


class TestContract:
    @pytest.mark.parametrize(
        ('where', 'advice'),
        [
            pytest.param(None, 'declare a where: that sets how far the curve runs', id='no-where'),
            pytest.param('curved', "test 'bp' in where: 'curved' too", id='a-where-over-dims'),
            pytest.param('curved AND bp_power_on', "narrow where: 'curved AND bp_power_on'", id='a-ragged-where'),
        ],
    )
    def test_a_missing_breakpoint_names_a_rewrite_the_block_can_take(self, where, advice):
        model = varied(
            WALKED,
            **{
                'parameters.curved': {'dims': ['generator'], 'dtype': 'bool'},
                'parameters.bp_power_on': {'dims': ['generator', 'bp'], 'dtype': 'bool'},
            },
        )
        assumptions = expand_piecewise(
            spec_of(model, **WALKED_RAGGED, **{'piecewise.coupling.where': where})
        ).assumptions
        for name in ('coupling_complete', 'coupling_power_complete'):
            assert advice in assumptions[name].description, f'{name} names the rewrite for its own where'

    @pytest.mark.parametrize('suffix', ['increasing', 'curvature', 'breakpoints', 'contiguous'])
    def test_every_check_has_a_sentence(self, suffix):
        assumptions = expanded(LP_MASKED, 'piecewise').program.assumptions
        name = f'cost_curve_{suffix}'
        assert name in assumptions, 'the fixture is the entry that assumes everything'
        message = assumption_message(name, assumptions[name])
        assert message.startswith(f"assumption '{name}' does not hold for the data attached to "), (
            'the refusal names the columns a consumer has to look at before it says why'
        )
        assert ": piecewise 'cost_curve':" in message, 'and trails the sentence the method implies'

    @pytest.mark.parametrize(
        ('model', 'patch', 'match'),
        [
            pytest.param(
                GATED,
                {'variables.u': {'dims': ['snapshot'], 'bounds': {'lower': 0, 'upper': 1}}},
                "activity variable 'u' is continuous. Declare it domain: binary.",
                id='activity-must-be-binary',
            ),
            *(
                pytest.param(
                    GATED,
                    {'variables.u': {'dims': ['snapshot'], 'domain': 'integer'}, 'piecewise.cost_curve.method': method},
                    f"activity variable 'u' is integer, and method: {method} takes a binary gate only. Write "
                    "method: incremental, or declare 'u' domain: binary.",
                    id=f'an-integer-gate-under-{method}',
                )
                for method in ('adjacency', 'sos2')
            ),
        ],
    )
    def test_a_malformed_entry_is_refused(self, model, patch, match):
        with pytest.raises(LanguageError, match=match):
            expand_piecewise(spec_of(model, **patch))

    def test_a_block_builds_one_curve_per_coordinate_of_its_dims(self):
        expanded = expand_piecewise(spec_of(WALKED))
        assert expanded.variables['coupling_lam'].dims == ('bp', 'generator', 'snapshot')
        assert expanded.constraints['coupling_convexity'].dims == ('generator', 'snapshot')

    @pytest.mark.parametrize(
        ('row', 'where', 'expression'),
        [
            pytest.param(
                'coupling_fuel',
                '(position(bp) == 0) AND (status)',
                '(fuel) == bp_fuel * (status) + ' + FILLED.format(delta='coupling_delta', v='bp_fuel'),
                id='gated',
            ),
            pytest.param(
                'coupling_fuel_ungated',
                '(position(bp) == 0) AND (NOT status)',
                '(fuel) == bp_fuel + ' + FILLED.format(delta='coupling_delta', v='bp_fuel'),
                id='ungated-where-the-status-does-not-exist',
            ),
            pytest.param(
                'coupling_power',
                '(position(bp) == 0) AND (at(status, by=flow[generator]))',
                '(power) == bp_power * (at(status, by=flow[generator])) + '
                + FILLED.format(delta='at(coupling_delta, by=flow[generator])', v='bp_power'),
                id='walked',
            ),
        ],
    )
    def test_an_incremental_link_is_its_first_breakpoint_plus_each_filled_segment(self, row, where, expression):
        rows = expand_piecewise(spec_of(INCREMENTAL)).constraints
        assert 'bp' in rows[row].dims, 'one row per breakpoint'
        assert (rows[row].where, rows[row].expression) == (where, expression)

    @pytest.mark.parametrize(
        ('row', 'expression'),
        [
            pytest.param('coupling_delta_bound', 'coupling_delta <= coupling_order', id='a-segment-fills-once-ordered'),
            pytest.param(
                'coupling_fill_order',
                'coupling_delta <= shift(coupling_delta, along=bp, offset=1)',
                id='a-segment-fills-no-further-than-the-one-before',
            ),
            pytest.param(
                'coupling_binary_order',
                'coupling_order <= shift(coupling_delta, along=bp, offset=1)',
                id='a-segment-is-ordered-only-once-the-one-before-is-full',
            ),
            pytest.param('coupling_active_bound', 'coupling_delta <= status', id='the-gate-bounds-every-fill'),
        ],
    )
    def test_an_incremental_curve_orders_its_segments_as_linopy_does(self, row, expression):
        assert expand_piecewise(spec_of(INCREMENTAL)).constraints[row].expression == expression

    def test_a_walked_link_emits_one_row_per_fine_coordinate(self):
        link = expand_piecewise(spec_of(WALKED)).constraints['coupling_power']
        assert link.dims == ('flow', 'snapshot'), 'dims: with the dim the lookup reads replaced by the one it adds'
        assert link.expression == '(power) == sum(at(coupling_lam, by=flow[generator]) * bp_power, over=bp)'

    def test_a_link_that_walks_nothing_stays_on_the_blocks_dims(self):
        link = expand_piecewise(spec_of(WALKED)).constraints['coupling_fuel']
        assert link.dims == ('generator', 'snapshot')
        assert link.expression == '(fuel) == sum(coupling_lam * bp_fuel, over=bp)'

    def test_a_gate_over_fewer_dims_than_the_block_switches_each_curve_it_covers(self):
        expanded = expand_piecewise(
            spec_of(
                TWO_DIM,
                **{'variables.u': {'dims': ['generator'], 'domain': 'binary'}, 'piecewise.cost_curve.activity': 'u'},
            )
        )
        assert expanded.constraints['cost_curve_convexity'].expression == 'sum(cost_curve_lam, over=bp) == (u)'
        assert expanded.variables['cost_curve_lam'].dims == ('bp', 'generator', 'snapshot')

    def test_a_gate_read_through_a_mapping_switches_the_curves_it_maps_to(self):
        """The gate was a variable over `dims:` alone, so fluxopt declared a copy of `running` per converter."""
        rows = expand_piecewise(spec_of(COMMITTED)).constraints
        assert (rows['curve_convexity'].where, rows['curve_convexity'].expression) == (
            RUNNING,
            f'sum(curve_lam, over=bp) == ({RUNNING})',
        ), 'a converter with a status sums its weights to that status'
        assert (rows['curve_convexity_ungated'].where, rows['curve_convexity_ungated'].expression) == (
            f'NOT ({RUNNING})',
            'sum(curve_lam, over=bp) == 1',
        ), 'a converter the mapping gives no status entity is ungated'

    def test_a_gate_read_through_a_mapping_is_written_as_the_at_call_it_reads(self):
        """The walked gate was a mapping of `variable` and `by`, a second spelling of the `at()` call it is read as."""
        spec = to_spec(f"""
dimensions:
  converter: {{dtype: str}}
  status_entity: {{dtype: str}}
  snapshot: {{dtype: int}}
  bp: {{dtype: int, ordered: true}}
mappings:
  converter:
    status_entity: {{dim: status_entity}}
parameters:
  bp_p: {{dims: [converter, bp]}}
  bp_fuel: {{dims: [converter, bp]}}
variables:
  running: {{dims: [status_entity, snapshot], domain: binary}}
  p: {{dims: [converter, snapshot]}}
  fuel: {{dims: [converter, snapshot]}}
piecewise:
  curve:
    along: bp
    dims: [converter, snapshot]
    links:
      p: [p, bp_p]
      fuel: [fuel, bp_fuel]
    activity: {RUNNING}
objective:
  sense: minimize
  expression: sum(fuel)
""")
        assert spec.piecewise['curve'].activity == RUNNING, 'block YAML reads the call unquoted, as a string'
        assert to_spec(spec.to_yaml()) == spec, 'the string round-trips'
        written_out = spec.expand()
        assert to_spec(written_out.to_yaml()).program == written_out.program, 'the rows it writes load again'

    @pytest.mark.parametrize(
        ('model', 'gate'),
        [
            pytest.param(
                varied(GATED, **{'piecewise.cost_curve.method': 'incremental'}), 'u', id='a-gate-on-the-frame'
            ),
            pytest.param(INCREMENTAL, 'status', id='a-masked-gate-on-a-walked-curve'),
        ],
    )
    def test_an_integer_gate_under_incremental_writes_the_rows_a_binary_one_does(self, model: dict, gate: str):
        """PyPSA gates a curve of a modular committable unit with its integer status, which the loader refused."""
        integer = varied(model, **{f'variables.{gate}.domain': 'integer', f'variables.{gate}.bounds': {'lower': 0}})
        rows = {name: row.expression for name, row in expand_piecewise(spec_of(integer)).constraints.items()}
        assert rows == {name: row.expression for name, row in expand_piecewise(spec_of(model)).constraints.items()}, (
            'an integer gate writes every row a binary gate writes, and no other'
        )

    @pytest.mark.parametrize(('raw', 'expected'), _CURVATURE_CASES)
    def test_a_method_names_the_curvature_it_is_exact_for(self, raw, expected):
        """The consumer holding the breakpoints checks the shape; this says what to check for."""
        stated = [
            a.description for n, a in expanded(raw, 'piecewise').program.assumptions.items() if n.endswith('_curvature')
        ]
        curvatures = get_args(Curvature)
        answer = next((c for c in curvatures if stated and f'a {c} curve' in stated[0]), 'either' if stated else None)
        assert answer == expected, 'the curvature the method is exact for is the shape its sentence names'
        assert answer is None or answer in curvatures, (
            f'{answer!r} is not one of the curvatures the language names, so a consumer '
            f'pinning its table against `Curvature` would never match it'
        )

    def test_an_entry_assumes_of_its_data_what_the_method_implies(self):
        program = expanded(LP_MASKED, 'piecewise').program

        assert list(program.assumptions) == [
            'cost_curve_breakpoints',
            'cost_curve_complete',
            'cost_curve_contiguous',
            'cost_curve_curvature',
            'cost_curve_increasing',
        ], 'an lp curve with a mask assumes all five, each named after the entry that implies it, sorted by name'
        assert all(isinstance(a, Assumption) for a in program.assumptions.values()), (
            'a method states its conditions in the same language the file does, so a consumer has one kind to read'
        )
        assert program.assumptions['cost_curve_increasing'].holds.names_read == frozenset({'bp_x'}), (
            'the x-axis is what increases, and the condition reads it and nothing else'
        )

        plain = expanded(NONCONVEX_YAML, 'piecewise').program
        assert list(plain.assumptions) == ['cost_curve_complete'], (
            'adjacency is exact for a curve of any shape, so it states nothing about the shape — but every '
            'curve states that its breakpoints are there, whatever the method'
        )

    @pytest.mark.parametrize(
        'emitted',
        [
            pytest.param('cost_curve_p', id='link-p'),
            pytest.param('cost_curve_op_cost', id='link-op_cost'),
            pytest.param('cost_curve_convexity', id='convexity'),
        ],
    )
    def test_a_where_reaches_every_row_the_block_emits(self, emitted):
        expanded = expand_piecewise(spec_of(MASKED))
        assert expanded.constraints[emitted].where == 'has_curve'

    @pytest.mark.parametrize(
        ('bounds', 'rows'),
        [
            pytest.param(
                {'lower': 0, 'upper': 10},
                {'pick_nonzero': 'p <= 10.0 * (pick_seg)'},
                id='a-member-that-starts-at-zero-needs-one-row',
            ),
            pytest.param(
                {'lower': -5, 'upper': 10},
                {'pick_nonzero': 'p <= 10.0 * (pick_seg)', 'pick_nonzero_below': 'p >= -5.0 * (pick_seg)'},
                id='a-member-that-may-go-negative-is-held-from-below-too',
            ),
            pytest.param(
                {'lower': 'floor', 'upper': 'c'},
                {'pick_nonzero': 'p <= c * (pick_seg)', 'pick_nonzero_below': 'p >= floor * (pick_seg)'},
                id='a-bound-the-data-carries-is-a-coefficient-like-any-other',
            ),
            pytest.param(
                {'lower': 0, 'upper': 'at(ch, by=g[h])'},
                {'pick_nonzero': 'p <= at(ch, by=g[h]) * (pick_seg)'},
                id='a-bound-looked-up-through-a-mapping-is-a-coefficient-too',
            ),
        ],
    )
    def test_an_unpicked_member_is_held_at_zero_from_the_sides_its_bounds_state(self, bounds, rows):
        """A row multiplies by a bound rather than reading it, so a parameter needs no load-time knowledge of its value; and `x >= 0 * seg` is what the variable's own bound already says, so the second row is written only where it says more."""
        spec = spec_of(varied(PICKED, **{'variables.p.bounds': bounds}))
        expanded = spec.expand('sos')

        written = {name: c.expression for name, c in expanded.constraints.items() if name.startswith('pick_nonzero')}
        assert written == rows, 'the rows a set states, and no row that states nothing'

    @pytest.mark.parametrize(
        ('kinds', 'sets', 'curves'),
        [
            pytest.param(('piecewise',), ['cost_curve'], [], id='curves-only-leaves-the-set-it-emitted'),
            pytest.param(('sos',), [], ['cost_curve'], id='sets-only-reaches-no-set-a-curve-has-not-emitted-yet'),
            pytest.param((), [], [], id='both-writes-out-the-set-the-curve-emitted'),
        ],
    )
    def test_a_curve_emits_a_set_and_no_set_emits_a_curve(self, kinds, sets, curves):
        """Which is why the order is fixed rather than the caller's."""
        expanded = spec_of(CURVE).expand(*kinds)

        assert sorted(expanded.sos) == sets
        assert sorted(expanded.piecewise) == curves

    @pytest.mark.parametrize('missing', ['absent', 0, 1])
    def test_a_curve_parameter_takes_the_missing_it_declares(self, missing):
        """`missing:` on a curve's parameter was refused at load, so a row outside the curve could not say what it reads."""
        spec = to_spec(
            varied(
                SMALL_MODEL,
                **copy.deepcopy(SMALL_CURVE),
                **{
                    **UNDER_WHERE,
                    'constraints.cap': {'dims': ['h'], 'expression': 'r <= by'},
                    'parameters.by.missing': missing,
                },
            )
        )
        assert spec.program.parameters['by'].missing == missing
        assert spec.expand('piecewise').program.parameters['by'].missing == missing

    @pytest.mark.parametrize(
        'link',
        [
            pytest.param('p * 2', id='arithmetic'),
            pytest.param('twice(p)', id='a-macro-call'),
            pytest.param('doubled', id='a-named-expression'),
            pytest.param('twice(doubled) + 1', id='both'),
        ],
    )
    def test_any_affine_expression_is_a_legal_link(self, link):
        """A link is read as a constraint's expression is — a macro or a named expression in it expands."""
        spec = spec_of(
            NONCONVEX_YAML,
            macros={'twice': {'args': ['x'], 'template': 'x * 2'}},
            expressions={'doubled': 'p * 2'},
            **{'piecewise.cost_curve.links': {'x': [link, 'bp_x'], 'op_cost': ['op_cost', 'bp_y']}},
        )
        assert expand_piecewise(spec).constraints['cost_curve_x'].expression.startswith(f'({link}) ==')


class TestRefusals:
    def test_an_emitted_set_may_not_collide_with_a_declared_one(self):
        with pytest.raises(SchemaError, match="writes sos 'cost_curve', which this file already declares"):
            spec_of(NONCONVEX_YAML, sos={'cost_curve': {'variable': 'p', 'along': 'snapshot', 'type': 1}})

    def test_a_written_name_is_refused_once_the_rest_of_the_file_lowers(self):
        clash = {'parameters.cost_curve_lam': {'dims': ['bp']}}
        with pytest.raises(SchemaError) as first:
            spec_of(NONCONVEX_YAML, **clash, **{'constraints.balance.expression': 'p == nope'})
        assert 'nope' in str(first.value)
        assert 'writes variable' not in str(first.value), 'the clash is not listed beside a fault that stops lowering'
        with pytest.raises(SchemaError, match="writes variable 'cost_curve_lam'"):
            spec_of(NONCONVEX_YAML, **clash)

    @pytest.mark.parametrize(
        ('patch', 'match'),
        [
            pytest.param(
                {'variables.power.dims': ['flow', 'snapshot', 'period']},
                r'is over \[.period.\]',
                id='finer-than-its-row',
            ),
            pytest.param(
                {
                    'piecewise.coupling.dims': ['generator', 'snapshot', 'period'],
                    'variables.fuel.dims': ['generator', 'snapshot', 'period'],
                },
                r'is not over \[.period.\]',
                id='coarser-than-its-row',
            ),
        ],
    )
    def test_a_link_spanning_a_dimension_its_row_does_not_is_refused_both_ways(self, patch, match):
        model = varied(
            WALKED,
            **{
                'dimensions.period': {'dtype': 'int'},
                'parameters.load': {'dims': ['snapshot', 'period']},
                'constraints.balance': {'dims': ['snapshot', 'period'], 'expression': 'sum(power, over=flow) == load'},
            },
        )
        with pytest.raises(LanguageError, match=match):
            spec_of(model, **patch)

    @pytest.mark.parametrize(
        'kinds',
        [
            pytest.param(('reformulate',), id='a-verb-rather-than-a-kind'),
            pytest.param(('piecewise', 'sos1'), id='one-known-and-one-not'),
        ],
    )
    def test_a_kind_this_language_does_not_have_is_refused_naming_both(self, kinds):
        with pytest.raises(ValueError, match=re.escape("is not a formulation. Expand 'piecewise' and 'sos'")):
            spec_of(CURVE).expand(*kinds)

    @pytest.mark.parametrize(
        ('model', 'patch'),
        [
            pytest.param(NONCONVEX_YAML, {'parameters.bp_x.dtype': 'str'}, id='a-label-as-a-breakpoint'),
            pytest.param(
                LP,
                {'piecewise.cost_curve.links': {'x': ['load', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=']}},
                id='a-variable-free-x-link',
            ),
        ],
    )
    def test_an_entry_is_refused_on_the_link_the_file_wrote_and_not_on_a_row_it_would_emit(self, model, patch):
        """Both were refused only once written out, under `cost_curve_increasing` or `cost_curve_domain_lo` — rows the file never declared."""
        with pytest.raises(SchemaError) as exc:
            spec_of(model, **patch)
        assert "piecewise 'cost_curve' link '" in str(exc.value)
        assert 'cost_curve_' not in str(exc.value), (
            'the refusal names the block, not a declaration the expansion writes'
        )

    @pytest.mark.parametrize(
        ('activity', 'match'),
        [
            pytest.param(
                'at(running, by=converter)',
                r"piecewise 'curve' activity: at\(by=converter\) names the dimension and none of its columns",
                id='a-walk-naming-no-column',
            ),
            pytest.param(f'{RUNNING} * (2)', SHAPES, id='a-walk-closing-the-call-early'),
        ],
    )
    def test_a_malformed_gate_under_missing_0_is_refused_as_written(self, activity, match):
        """Under `missing: 0` the gate's where was read off its `by:` text before the read itself was resolved."""
        with pytest.raises(LanguageError, match=match):
            spec_of(COMMITTED, **COMMITTABLE, **{'piecewise.curve.activity': activity})


class TestEdgeCases:
    def test_a_program_mirrors_the_model_it_was_lowered_from(self):
        spec = spec_of(NONCONVEX_YAML)
        program, rows = spec.program, spec.expand('piecewise').program

        curve = program.piecewise['cost_curve']
        assert [link.values for link in curve.links] == ['bp_x', 'bp_y'] and curve.frame == ('snapshot',), (
            'the curve as the file states it, with its links typed and its frame decided'
        )
        assert curve.links[0].expression == VariableReference('p', dims=('snapshot',)), (
            'a link is the tree the file wrote'
        )
        assert 'cost_curve_lam' not in program.variables, 'the rows are on the expansion'
        assert not rows.piecewise and {'cost_curve_lam', 'p', 'op_cost'} <= set(rows.variables), (
            'the expansion carries the rows and no curve'
        )
        assert spec.expand().program.sos == {} and rows.sos == {}, (
            'an adjacency entry writes its own set out; a caller writes the rest out with expand()'
        )

    @pytest.mark.parametrize(
        'dims',
        [
            pytest.param(['snapshot', 'generator'], id='snapshot-first'),
            pytest.param(['generator', 'snapshot'], id='generator-first'),
        ],
    )
    def test_the_emitted_frame_is_sorted_by_name_whatever_order_dims_writes(self, dims):
        spec = spec_of(TWO_DIM, **{'piecewise.cost_curve.dims': dims})
        assert expand_piecewise(spec).variables['cost_curve_lam'].dims == ('bp', 'generator', 'snapshot'), (
            'the frame and the breakpoint dimension, sorted by name'
        )

    def test_every_named_curvature_is_one_a_method_can_ask_for(self):
        answered = {case.values[1] for case in _CURVATURE_CASES} - {None}
        assert answered == set(get_args(Curvature)), (
            f'the cases above answer {sorted(answered)} but the language names '
            f'{sorted(get_args(Curvature))} — one of the two is out of date'
        )

    @pytest.mark.parametrize(
        ('method', 'reason'),
        [
            pytest.param('adjacency', 'nonzero only on two neighbouring breakpoints', id='adjacency'),
            pytest.param('sos2', 'nonzero only on two neighbouring breakpoints', id='sos2'),
            pytest.param('convex', 'a bend across a gap goes unchecked', id='convex'),
            pytest.param('lp', 'the chord row joins a breakpoint to the one before it', id='lp'),
        ],
    )
    def test_a_gap_is_explained_by_the_rows_the_method_writes(self, method, reason):
        links = (
            {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=']}
            if method in {'convex', 'lp'}
            else {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y']}
        )
        spec = spec_of(
            NONCONVEX_YAML,
            **RAGGED,
            **{
                'piecewise.cost_curve.method': method,
                'piecewise.cost_curve.where': 'bp_x',
                'piecewise.cost_curve.links': links,
            },
        )

        assert reason in spec.expand().program.assumptions['cost_curve_contiguous'].description

    def test_the_checks_still_name_the_values_parameters_a_walked_block_ties(self):
        curve = spec_of(WALKED).program.piecewise['coupling']
        assert [link.values for link in curve.links] == ['bp_power', 'bp_fuel'], 'the values parameters, in link order'

    @pytest.mark.parametrize(
        ('patch', 'where'),
        [
            pytest.param({}, None, id='every-flow-has-a-generator'),
            pytest.param(PARTIAL | {'piecewise.coupling.method': 'adjacency'}, 'flow[generator]', id='adjacency'),
            pytest.param(PARTIAL | {'piecewise.coupling.method': 'sos2'}, 'flow[generator]', id='sos2'),
            pytest.param(
                PARTIAL | {'piecewise.coupling.method': 'incremental'},
                '(flow[generator]) AND (position(bp) == 0)',
                id='incremental',
            ),
            pytest.param(
                PARTIAL | {'parameters.curved': CURVED['parameters']['curved'], 'piecewise.coupling.where': 'curved'},
                'at(curved, by=flow[generator])',
                id='a-mask-read-through-the-mapping',
            ),
        ],
    )
    def test_a_walked_row_exists_only_where_its_mapping_gives_a_label(self, patch, where):
        expanded = spec_of(WALKED, **patch).expand()
        assert expanded.constraints['coupling_power'].where == where

    def test_a_block_mask_reaches_a_walk_into_a_dimension_with_members(self):
        """The mask is read through the walk into a dimension over two others, which a where string could not parse (#781)."""
        expanded = spec_of(INVESTED).expand()
        read = 'at(has_cost_curve, by=cost_of[cost_curve])'
        assert expanded.constraints['invest_curve_cost'].where == read, (
            'the cost row reads the mask at each flow and effect'
        )
        assert expanded.assumptions['invest_curve_cost_complete'].where == read, 'and so does its breakpoint check'
        assert to_spec(expanded.to_yaml()).program == expanded.program, 'the rows it writes load again'

    def test_a_mask_over_one_dim_the_walk_reads_at_reaches_the_walked_row_through_that_column(self):
        patch = {'parameters.season': {'dims': ['snapshot'], 'dtype': 'bool'}, 'piecewise.coupling.where': 'season'}
        expanded = expand_piecewise(spec_of(WALKED, **RUNS, **patch))
        assert expanded.constraints['coupling_power'].where == 'at(season, by=run[snapshot])'

    def test_a_period_the_curve_and_its_links_both_carry_loads(self):
        expanded = expand_piecewise(
            spec_of(
                WALKED,
                **{
                    'dimensions.period': {'dtype': 'int'},
                    'parameters.load': {'dims': ['snapshot', 'period']},
                    'constraints.balance': {
                        'dims': ['snapshot', 'period'],
                        'expression': 'sum(power, over=flow) == load',
                    },
                    'variables.power.dims': ['flow', 'snapshot', 'period'],
                    'variables.fuel.dims': ['generator', 'snapshot', 'period'],
                    'piecewise.coupling.dims': ['generator', 'snapshot', 'period'],
                },
            )
        )
        assert expanded.variables['coupling_lam'].dims == ('bp', 'generator', 'period', 'snapshot')
        assert expanded.constraints['coupling_power'].dims == ('flow', 'period', 'snapshot')

    @pytest.mark.parametrize(
        ('raw', 'patch', 'row', 'where', 'start'),
        [
            pytest.param(
                PORTED, {}, 'efficiency_output', f'({FIRST}) AND ({STATUS})', f'bp_out * ({STATUS})', id='pypsa'
            ),
            pytest.param(
                PORTED, {}, 'efficiency_output_ungated', f'({FIRST}) AND (NOT ({STATUS}))', 'bp_out', id='pypsa-ungated'
            ),
            pytest.param(
                INCREMENTAL,
                UNITS,
                'coupling_power',
                FIRST,
                f'bp_power * ({UNIT_STATUS})',
                id='a-walked-link-reads-the-read-through-its-own-mapping',
            ),
            pytest.param(
                INCREMENTAL,
                UNITS | {'mappings.generator.unit': {'dim': 'unit', 'missing': 'absent'}},
                'coupling_power',
                f'({FIRST}) AND ({UNIT_STATUS})',
                f'bp_power * ({UNIT_STATUS})',
                id='a-walked-link-reads-the-read-through-its-own-mapping-where-it-may-be-absent',
            ),
            pytest.param(
                INCREMENTAL,
                UNITS | {'mappings.flow.generator.missing': 'absent'},
                'coupling_power',
                f'(flow[generator]) AND ({FIRST})',
                f'bp_power * ({UNIT_STATUS})',
                id='a-walked-link-with-no-label-of-its-own-is-absent-whole',
            ),
            pytest.param(
                INCREMENTAL,
                {'variables.status': {'dims': ['snapshot'], 'domain': 'binary'}},
                'coupling_power',
                FIRST,
                'bp_power * (status)',
                id='a-walked-link-reads-a-gate-without-the-dim-it-drops-as-written',
            ),
            pytest.param(
                COMMITTED,
                {
                    **COMMITTABLE,
                    'piecewise.curve.method': 'incremental',
                    'dimensions.hour': {'dtype': 'int'},
                    'mappings.hour.of': {'dim': 'snapshot'},
                    'variables.heat': {'dims': ['converter', 'hour']},
                    'parameters.bp_heat': {'dims': ['converter', 'bp']},
                    'piecewise.curve.links.heat': {'expression': 'heat', 'values': 'bp_heat', 'by': 'hour[of]'},
                },
                'curve_heat',
                f'({FIRST}) AND (converter[status_entity])',
                f'bp_heat * (at({RUNNING}, by=hour[of]))',
                id='a-walked-link-reads-the-mapping-where-as-written',
            ),
        ],
    )
    def test_an_incremental_link_reads_a_gate_read_through_a_mapping(self, raw, patch, row, where, start):
        spec = spec_of(raw, **patch)
        built = expand_piecewise(spec).constraints[row]
        assert built.where == where
        assert f'== {start} + sum(' in built.expression, 'the first breakpoint is read times the gate'
        written_out = spec.expand()
        assert to_spec(written_out.to_yaml()).program == written_out.program, 'the rows it writes load again'

    def test_a_bound_looked_up_through_an_absent_mapping_is_absent_where_the_mapping_has_no_row(self):
        spec = spec_of(
            varied(PICKED, **{'mappings.g.h.missing': 'absent', 'variables.p.bounds.upper': 'at(ch, by=g[h])'})
        )
        upper = spec.program.variables['p'].upper

        assert isinstance(upper, Join) and upper.columns.table.partial == ('h',), (
            'the bound reads the mapping as declared'
        )
        assert spec.expand('sos').constraints['pick_nonzero'].expression == 'p <= at(ch, by=g[h]) * (pick_seg)'

    def test_a_coefficient_of_one_is_left_out_of_the_row_rather_than_printed(self):
        spec = spec_of(varied(PICKED, **{'variables.p': {'dims': ['g'], 'domain': 'binary'}}))

        assert spec.expand('sos').constraints['pick_nonzero'].expression == 'p <= (pick_seg)'

    def test_a_member_whose_neighbour_is_masked_keeps_its_adjacency_row(self):
        """The row read the binary of the segment before a member through `shift`, and an absent input to `shift` takes the row with it (#993)."""
        spec = spec_of(varied(PICKED, **{'variables.p.where': 'flag', 'sos.pick.type': 2}))
        row = spec.expand('sos').program.constraints['pick_adjacency']

        shifted = [node for node in walk(row.rhs) if isinstance(node, Translate)]
        windows = [node for node in walk(row.rhs) if isinstance(node, WindowSum)]
        assert not shifted, 'no read of a binary through shift, whose absent input drops the row'
        assert [(w.operand, w.along, w.width) for w in windows] == [
            (VariableReference('pick_seg', dims=('g',)), 'g', 2)
        ], 'one window over the segment of the member and the one before it'

    @pytest.mark.parametrize('case', sorted(EXPANSIONS.iterdir()), ids=lambda case: case.name)
    def test_a_model_expands_to_the_file_written_beside_it(self, case: Path):
        kinds = [kind for kind in ('piecewise', 'sos') if case.name.endswith(f'-{kind}')]
        expanded = to_spec(case / 'before.yaml').expand(*kinds)

        assert expanded.to_yaml() == to_spec(case / 'after.yaml').to_yaml()

    @pytest.mark.parametrize('kinds', [pytest.param((), id='everything'), pytest.param(('piecewise',), id='curves')])
    def test_loading_writes_no_curve_out_and_each_ask_writes_them_out_once(self, monkeypatch, kinds):
        """`expand()` called the curve expander and then asked for the curves again, so one full ask wrote them out twice."""
        loaded = spec_of(CURVE)
        asked: list[Spec] = []
        written_out = piecewise.expand_piecewise
        monkeypatch.setattr(piecewise, 'expand_piecewise', lambda spec: asked.append(spec) or written_out(spec))

        assert asked == [], 'loading a model writes no curve out'
        assert not loaded.expand(*kinds).piecewise
        assert asked == [loaded], 'one ask writes the curves out once, from this model'

    def test_a_model_with_no_formulation_expands_to_itself(self):
        spec = spec_of(DISPATCH_MODEL)

        assert spec.expand() is spec, 'nothing to write out returns the same object, not a copy'

    @pytest.mark.parametrize(
        ('where', 'method'),
        [
            pytest.param('has_curve', 'lp', id='a-mask-over-the-frame'),
            pytest.param('has_curve AND bp_x', 'lp', id='a-ragged-mask'),
            pytest.param('has_curve', 'convex', id='a-single-bend-over-the-frame'),
        ],
    )
    def test_a_model_written_out_and_read_back_asks_its_conditions_only_where_a_curve_runs(self, where, method):
        """The mask lived only on the program's declaration, so the file `to_yaml()` wrote asked every generator."""
        links = {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=' if method == 'lp' else '==']}
        model = varied(MASKED, **RAGGED, **{'piecewise.cost_curve.where': where, 'piecewise.cost_curve.method': method})
        written = spec_of(model, **{'piecewise.cost_curve.links': links}).expand('piecewise')
        read_back = to_spec(raw_of(written.to_yaml())).program

        unmasked = {
            name
            for name, assumption in read_back.assumptions.items()
            if assumption.where is None or 'has_curve' not in assumption.where.names_read
        }
        assert not unmasked, f'{sorted(unmasked)} would be asked at a generator with no curve'

    @pytest.mark.parametrize(
        ('patch', 'convexity'),
        [
            pytest.param(REFUSED, {'curve_convexity': None}, id='every-row-without-a-where'),
            pytest.param(
                REFUSED | STATUS_MASKED,
                {'curve_convexity': RUNNING, 'curve_convexity_ungated': f'NOT ({RUNNING})'},
                id='every-row-with-a-where',
            ),
            pytest.param(REFUSED | COMMITTABLE, {'curve_convexity': None}, id='every-row-with-a-where-under-missing-0'),
            pytest.param(
                {},
                {'curve_convexity': RUNNING, 'curve_convexity_ungated': f'NOT ({RUNNING})'},
                id='a-row-may-be-absent',
            ),
            pytest.param(
                STATUS_MASKED,
                {'curve_convexity': RUNNING, 'curve_convexity_ungated': f'NOT ({RUNNING})'},
                id='a-row-may-be-absent-with-a-where',
            ),
            pytest.param(
                COMMITTABLE,
                {
                    'curve_convexity': 'converter[status_entity]',
                    'curve_convexity_ungated': 'NOT (converter[status_entity])',
                },
                id='a-row-may-be-absent-with-a-where-under-missing-0',
            ),
        ],
    )
    def test_a_gate_read_through_a_mapping_is_ungated_only_where_its_read_may_be_absent(self, patch, convexity):
        """A walked gate always wrote the `_ungated` row, and the typesetter printed its `1 otherwise` branch."""
        spec = spec_of(COMMITTED, **patch)
        rows = expand_piecewise(spec).constraints
        assert {name: rows[name].where for name in rows if name.startswith('curve_convexity')} == convexity
        printed = typeset_line(spec, 'curve', 'latex')
        assert (r'\text{otherwise}' in printed) == (len(convexity) == 2), 'the 1 branch prints with the ungated row'

    def test_one_walked_link_is_a_curve_because_the_mapping_gives_it_its_arity(self):
        """A converter whose coupled quantities are all flows of one variable is one link, and it ties them all."""
        expanded = expand_piecewise(spec_of(WALKED, **POWER_ONLY))
        assert expanded.constraints['coupling_convexity'].dims == ('generator', 'snapshot'), 'one curve per generator'
        assert expanded.constraints['coupling_power'].dims == ('flow', 'snapshot'), 'one row per flow, sharing it'
        assert 'coupling_fuel' not in expanded.constraints, 'no row for a link the block does not declare'

    @pytest.mark.parametrize(
        'links',
        [
            pytest.param(
                {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>='], 'heat': ['heat', 'bp_z']},
                id='three-links-one-bounded',
            ),
            pytest.param(
                {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>='], 'heat': ['heat', 'bp_z', '<=']},
                id='two-bounded-signs-at-once',
            ),
            pytest.param(
                {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=']}, id='the-two-link-case-that-always-worked'
            ),
        ],
    )
    def test_a_curve_bounds_as_many_links_as_it_likes_while_one_pins_it(self, links):
        """Under adjacency each link is its own row against the shared weights, so a sign is per link."""
        expanded = expand_piecewise(spec_of(THREE_WAY, **{'piecewise.cost_curve.links': links}))
        for key, link in links.items():
            sign = link[2] if len(link) == 3 else '=='
            expression = expanded.constraints[f'cost_curve_{key}'].expression
            assert f') {sign} sum(' in expression, f'link on {key} carries its own {sign}'
