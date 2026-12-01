# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`reformulate('binary_products')`: which products it writes out, that its rows are exact, and what it refuses.

The rows are checked by value: each row is read back as a bound on the
product variable, and at every corner of the binary and across the range of
the other factor the rows and the declared bounds leave the product one value.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from mathspec.errors import SchemaError
from tests.fixtures import spec_of, varied

#: A bounded `p` and a binary `on` over `g`, and a row reading their product.
GATED: dict[str, Any] = {
    'dimensions': {'g': {'dtype': 'str'}, 't': {'dtype': 'str', 'ordered': True}},
    'parameters': {'cap': {'dims': ['g']}, 'c': {'dims': ['g']}},
    'variables': {
        'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
        'on': {'dims': ['g'], 'domain': 'binary'},
    },
    'constraints': {'gate': {'dims': ['g'], 'expression': 'p * on <= c'}},
}


def _between(rows: dict[str, str], bounds: dict[str, float], at: dict[str, float]) -> tuple[float, float]:
    """The range the product variable may take at the values *at*, read off its *rows* and declared *bounds*."""
    low, high = bounds.get('lower', -float('inf')), bounds.get('upper', float('inf'))
    for row in rows.values():
        _, sense, right = re.split(r' (<=|>=) ', row)
        value = eval(right, {}, dict(at))
        low, high = (max(low, value), high) if sense == '>=' else (low, min(high, value))
    return low, high


@pytest.mark.parametrize(
    ('lower', 'upper', 'omitted'),
    [
        pytest.param(-5, 10, set(), id='signed'),
        pytest.param(0, 10, {'p_times_on_off_lower'}, id='a-lower-bound-of-zero'),
        pytest.param(-10, 0, {'p_times_on_off_upper'}, id='an-upper-bound-of-zero'),
        pytest.param(2, 7, set(), id='above-zero'),
    ],
)
def test_the_rows_and_the_bounds_hold_the_product_to_one_value(lower, upper, omitted):
    """A row of the form ``z >= L * on`` with ``L`` at 0 says ``z >= 0``, which is the lower bound
    ``z`` declares, so it is left out; ``z <= U * on`` with ``U`` at 0 is the declared upper bound.
    The range below is read off the rows that remain and the declared bounds, so it shows that
    nothing was lost with the row."""
    expanded = spec_of(GATED, **{'variables.p.bounds': {'lower': lower, 'upper': upper}}).reformulate('binary_products')
    rows = {name: c.expression for name, c in expanded.constraints.items() if name.startswith('p_times_on_')}
    declared = expanded.variables['p_times_on'].bounds.model_dump(exclude_none=True)
    every = {f'p_times_on_{suffix}' for suffix in ('off_upper', 'off_lower', 'on_upper', 'on_lower')}

    assert set(rows) == every - omitted, 'a row is left out only where a bound of 0 makes it the declared bound'
    for on in (0, 1):
        for p in (lower, (lower + upper) / 2, upper):
            assert _between(rows, declared, {'p': p, 'on': on}) == (p * on, p * on), (
                f'at p={p}, on={on} the rows leave the product one value'
            )


def test_two_binaries_are_held_to_their_product():
    spec = spec_of(GATED, **{'variables.p.domain': 'binary', 'variables.p.bounds': {}})
    expanded = spec.reformulate('binary_products')
    rows = {name: c.expression for name, c in expanded.constraints.items() if name.startswith('on_times_p_')}
    declared = expanded.variables['on_times_p'].bounds.model_dump(exclude_none=True)

    assert set(rows) == {'on_times_p_first', 'on_times_p_second', 'on_times_p_both'}
    for on in (0, 1):
        for p in (0, 1):
            assert _between(rows, declared, {'p': p, 'on': on}) == (p * on, p * on)


def test_one_variable_stands_for_one_pair_wherever_it_is_read():
    """The pair is read in two rows and the objective, in both factor orders, and writes one variable."""
    spec = spec_of(
        GATED,
        **{
            'constraints.again': {'dims': ['g'], 'expression': 'on * p >= 0'},
            'objective': {'expression': 'sum(c * p * on, over=g)'},
        },
    )
    expanded = spec.reformulate('binary_products')

    assert [name for name in expanded.variables if name not in spec.variables] == ['p_times_on']
    assert expanded.constraints['again'].expression == 'p_times_on >= 0'
    assert expanded.objective is not None and expanded.objective.expression == 'sum(c * p_times_on, over=g)', (
        'a parameter coefficient stays outside the product'
    )


@pytest.mark.parametrize(
    'patch',
    [
        pytest.param({'constraints.gate.expression': 'p * p <= c'}, id='a-variable-squared'),
        pytest.param(
            {
                'variables.q': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}},
                'constraints.gate.expression': 'p * q <= c',
            },
            id='two-continuous-variables',
        ),
        pytest.param({'constraints.gate.expression': 'c * on <= p'}, id='a-parameter-times-a-binary'),
        pytest.param(
            {'constraints.gate.expression': 'p <= c', 'expressions.reported': 'p * on'},
            id='a-product-only-a-report-reads',
        ),
    ],
)
def test_a_model_with_no_binary_product_the_solver_reads_comes_back_as_itself(patch):
    spec = spec_of(GATED, **patch)

    assert spec.reformulate('binary_products') is spec


def test_a_binary_times_itself_is_the_binary():
    expanded = spec_of(GATED, **{'constraints.gate.expression': 'on * on <= c'}).reformulate('binary_products')

    assert expanded.constraints['gate'].expression == 'on <= c'
    assert set(expanded.variables) == {'p', 'on'}, 'a binary squared needs no new variable'


def test_a_sum_times_a_binary_is_written_out_term_by_term():
    expanded = spec_of(GATED, **{'constraints.gate.expression': '(p + 2) * on <= c'}).reformulate('binary_products')

    assert expanded.constraints['gate'].expression == 'p_times_on + (2 * on) <= c'


#: The refusals `reformulate('binary_products')` makes, each with the rewrite it names.
REFUSED = [
    pytest.param(
        {'variables.p.bounds': {'lower': 0}},
        "constraint 'gate': the product p * on multiplies 'p' by the binary 'on', and 'p' declares no upper bound",
        id='no-upper-bound',
    ),
    pytest.param(
        {'variables.p.bounds': {'upper': 'cap'}},
        "'p' declares no lower bound, so no linear row holds the product at 'p'. Declare bounds: {lower: ...} on 'p'",
        id='no-lower-bound',
    ),
    pytest.param(
        {
            'variables.p.dims': ['g', 't'],
            'constraints.gate': {'dims': ['g', 't'], 'expression': 'shift(p, along=t, offset=1) * on <= c'},
        },
        "multiplies the binary 'on' by shift(p, along=t, offset=1), which is not a variable",
        id='a-factor-under-a-shift',
    ),
    pytest.param(
        {'variables.p.dims': ['g', 't'], 'constraints.gate.expression': 'sum(p, over=t) * on <= c'},
        "multiplies the binary 'on' by sum(p, over=t), which is not a variable, so no linear row states it exactly. "
        'Declare a variable, set it equal to sum(p, over=t) in a constraint',
        id='a-sum-of-a-variable',
    ),
    pytest.param(
        {'given.expressions.inflow': {'dims': ['g']}, 'constraints.gate.expression': 'inflow * on <= c'},
        "multiplies the binary 'on' by inflow, which is not a variable",
        id='a-given-expression',
    ),
    pytest.param(
        {
            'parameters.built': {'dims': ['g'], 'dtype': 'bool'},
            'variables.p.where': 'built',
            'variables.p.missing': 3,
        },
        "reads 'p', which declares missing: 3. Outside its where: the product is 3 times the other factor",
        id='a-factor-with-a-value-outside-its-where',
    ),
    pytest.param(
        {'variables.p_times_on': {'dims': ['g']}},
        "of 'p' times 'on': its reformulation writes variable 'p_times_on', which this file already declares under "
        "'variables:'",
        id='a-variable-the-file-declares',
    ),
    pytest.param(
        {'constraints.p_times_on_on_upper': {'dims': ['g'], 'expression': 'p <= 1'}},
        "its reformulation writes constraint 'p_times_on_on_upper', which this file already declares",
        id='a-row-the-file-declares',
    ),
    pytest.param(
        {
            'variables.on_times_x': {'dims': ['g'], 'domain': 'binary'},
            'variables.p_times_on': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}},
            'variables.x': {'dims': ['g'], 'domain': 'binary'},
            'constraints.gate.expression': 'p * on_times_x + p_times_on * x <= c',
        },
        "writes the variable 'p_times_on_times_x' for 'p_times_on' times 'x', and 'p' times 'on_times_x' writes "
        'the same name',
        id='two-pairs-one-name',
    ),
]


@pytest.mark.parametrize('kinds', [('binary_products',), ()], ids=['asked-by-name', 'asked-by-no-kind'])
@pytest.mark.parametrize(('patch', 'message'), REFUSED)
def test_a_product_with_no_exact_linear_form_is_refused_naming_the_rewrite(patch, message, kinds):
    """A bare `reformulate()` rewrites every kind, so it refuses what `reformulate('binary_products')` refuses."""
    spec = spec_of(varied(GATED, **patch))

    with pytest.raises(SchemaError, match=re.escape(message)):
        spec.reformulate(*kinds)


def test_a_parameter_bound_is_assumed_finite_wherever_the_product_stands():
    spec = spec_of(
        GATED,
        **{
            'parameters.built': {'dims': ['g'], 'dtype': 'bool'},
            'variables.on.where': 'built',
            'variables.p.bounds': {'lower': 0, 'upper': 'cap'},
        },
    )
    assumed = spec.reformulate('binary_products').assumptions

    assert list(assumed) == ['p_times_on_bounded']
    assert (assumed['p_times_on_bounded'].holds, assumed['p_times_on_bounded'].where) == ('cap', 'built')


def test_a_numeric_bound_assumes_nothing():
    assert not spec_of(GATED).reformulate('binary_products').assumptions
