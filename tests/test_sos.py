# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`sos:` as a formulation: what a set is written out as, and what it may not lose."""

from __future__ import annotations

import pytest

from mathspec.errors import SchemaError
from mathspec.program import Join, Translate, VariableReference, WindowSum, walk
from tests.fixtures import SMALL_MODEL, spec_of, varied

#: A set over a bounded member, which is the smallest model `expand('sos')` acts on.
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

#: The curve of `examples/sos.yaml`, as a dict a test can vary.
CURVE = {
    'dimensions': {'snapshot': {'dtype': 'int'}, 'bp': {'dtype': 'int', 'ordered': True}},
    'parameters': {'load': {'dims': ['snapshot']}, 'bp_x': {'dims': ['bp']}, 'bp_y': {'dims': ['bp']}},
    'variables': {
        'p': {'dims': ['snapshot'], 'bounds': {'lower': 0, 'upper': 100}},
        'op_cost': {'dims': ['snapshot'], 'bounds': {'lower': 0}},
    },
    'piecewise': {
        'cost_curve': {
            'along': 'bp',
            'dims': ['snapshot'],
            'method': 'sos2',
            'links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y']},
        }
    },
    'constraints': {'balance': {'dims': ['snapshot'], 'expression': 'p == load'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(op_cost, over=snapshot)'},
}


def test_a_bound_looked_up_through_an_absent_mapping_is_absent_where_the_mapping_has_no_row():
    """`missing: absent` on `g[h]` leaves `at(ch, by=g[h])` with no value at a member `g[h]` has no row for."""
    spec = spec_of(varied(PICKED, **{'mappings.g.h.missing': 'absent', 'variables.p.bounds.upper': 'at(ch, by=g[h])'}))
    upper = spec.program.variables['p'].upper

    assert isinstance(upper, Join) and upper.columns.table.partial == ('h',), 'the bound reads the mapping as declared'
    assert spec.expand('sos').constraints['pick_nonzero'].expression == 'p <= at(ch, by=g[h]) * (pick_seg)'


def test_a_set_carries_no_coefficient_of_its_own():
    """`bound:` replaced the member's upper bound in the linking row."""
    with pytest.raises(SchemaError, match="unknown key 'bound' in a sos entry"):
        spec_of(varied(PICKED, **{'sos.pick.bound': 500}))


def test_a_coefficient_of_one_is_left_out_of_the_row_rather_than_printed():
    """A binary carries no `bounds:`, and its upper bound is 1 all the same — which multiplies nothing."""
    spec = spec_of(varied(PICKED, **{'variables.p': {'dims': ['g'], 'domain': 'binary'}}))

    assert spec.expand('sos').constraints['pick_nonzero'].expression == 'p <= (pick_seg)'


def test_a_member_whose_neighbour_is_masked_keeps_its_adjacency_row():
    """The row read the binary of the segment before a member through `shift`, and an absent input to `shift` takes the row with it (#993)."""
    spec = spec_of(varied(PICKED, **{'variables.p.where': 'flag', 'sos.pick.type': 2}))
    row = spec.expand('sos').program.constraints['pick_adjacency']

    shifted = [node for node in walk(row.rhs) if isinstance(node, Translate)]
    windows = [node for node in walk(row.rhs) if isinstance(node, WindowSum)]
    assert not shifted, 'no read of a binary through shift, whose absent input drops the row'
    assert [(w.operand, w.along, w.width) for w in windows] == [(VariableReference('pick_seg', dims=('g',)), 'g', 2)], (
        'one window over the segment of the member and the one before it'
    )
