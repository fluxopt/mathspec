# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""What `to_spec` refuses with no data attached, and how it says so."""

from __future__ import annotations

from typing import Any

import pytest

from mathspec import to_spec
from mathspec.errors import LanguageError, SchemaError
from tests.fixtures import (
    SMALL_MODEL,
    TWO_SETS,
    cased,
    raw_of,
    refusal_of,
    varied,
)


def test_the_frame_must_name_declared_dimensions():
    with pytest.raises(SchemaError, match="references undeclared dimension 'region'"):
        to_spec(cased(dims=['snapshot', 'region']))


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
