# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Whether a horizon may be built in windows, asked before any data is attached."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mathspec import to_spec
from mathspec.program import Reach

FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'every_program_node.yaml'

BASE: dict[str, Any] = {
    'dimensions': {
        'h': {'dtype': 'int', 'ordered': True},
        'u': {'dtype': 'str', 'ordered': True},
        'zone': {'dtype': 'str'},
        'day': {'dtype': 'int'},
    },
    'mappings': {'u': {'zone': {'dim': 'zone'}}, 'h': {'day': {'dim': 'day'}}},
    'parameters': {
        'cost': {'dims': ['u']},
        'budget': {'dims': []},
        'width': {'dims': ['u'], 'dtype': 'int'},
        'cap': {'dims': ['zone']},
    },
    'variables': {'p': {'dims': ['h', 'u'], 'bounds': {'lower': 0}}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}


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
            'grouped': {
                'dims': ['h', 'u'],
                'expression': 'p >= shift(p, along=h, offset=1, within=h[day], edge=0)',
            },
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
    """A plain `sum` over an `at` lowered to the `Sum` over a `Join` that a grouped sum lowered to."""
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
    """`position(h) == 0` fires once over a horizon and once per window, and a rolling horizon seeding its opening state means the second."""
    verdict = _verdict(**_rows('p >= 0', where='position(h) == 0'))
    assert verdict.windowable, 'a seed is a modelling intent, not a coupling'
    assert verdict.restarts == {"constraint 'k'": 'counts a position along h'}, 'the report names the entry'


def test_a_grouping_that_sums_the_axis_away_couples_it():
    program = to_spec(
        {
            **BASE,
            'constraints': {'z': {'dims': ['h', 'zone'], 'expression': 'sum(p, over=u, by=u[zone]) <= cap'}},
        }
    ).program
    verdict = program.separability['u']
    assert not verdict.windowable, 'the grouping sums u away, so a window of u is a different sum'
    assert verdict.coupled == {
        "constraint 'z'": 'groups u into zone (window that dimension instead, or cut only at the group edges)'
    }, 'the sum over the join is the grouping, reported once'
    assert not verdict.undecided, 'the join under the sum is not also a lookup waiting on the mapping'


def test_every_declared_axis_has_a_verdict_and_nothing_else_does():
    """The mapping is complete over the program's dimensions, so an axis nothing mentions is trivially windowable rather than missing, and a name that is not an axis is a `KeyError` rather than a verdict nobody should trust."""
    program = to_spec({**BASE, **_rows('p >= 0')}).program
    assert sorted(program.separability) == sorted(program.dimensions), 'every declared axis is answered for'
    assert program.separability['zone'].windowable, 'an axis no construct mentions is trivially windowable'
    with pytest.raises(KeyError):
        program.separability['hh']


@pytest.mark.parametrize('dimension', ['t', 'g', 'zone'])
def test_every_node_a_program_can_carry_is_judged_without_raising(dimension):
    """The fixture the node fence maintains carries every construct, so this is the pass meeting each of them at least once."""
    verdict = to_spec(FIXTURE).program.separability[dimension]
    assert isinstance(verdict.ahead, int), 'a verdict comes back for every axis of the widest model there is'


def test_a_reduction_over_several_axes_couples_every_one_of_them():
    """`sum(p)` with no `over=` collapses every dimension its operand carries, so the verdict for each of them has to say so — a walk that read only the first would call the rest windowable."""
    program = to_spec({**BASE, 'constraints': {'all': {'dims': [], 'expression': 'sum(p) <= budget'}}}).program
    assert not program.separability['h'].windowable, 'the reduction sums h away'
    assert not program.separability['u'].windowable, 'and u, in the same node'


#: A model with a border along `h`, and none along `u`. `built` is a column
#: every window of `h` reads, `cap` is a row one coordinate of `h` holds on its
#: own, `budget` is a row the horizon ties together, and `peak` is a row the
#: horizon does not index at all.
BORDER: dict[str, Any] = {
    'variables': {
        'p': {'dims': ['h', 'u'], 'bounds': {'lower': 0}},
        'built': {'dims': ['u'], 'bounds': {'lower': 0}},
    },
    'constraints': {
        'cap': {'dims': ['h', 'u'], 'expression': 'p <= built'},
        'budget': {'dims': ['u'], 'expression': 'sum(p, over=h) <= built'},
        'peak': {'dims': ['u'], 'expression': 'built <= budget'},
    },
}


def test_the_border_of_a_block_form_is_what_no_one_block_holds():
    """The same walk read as a set."""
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
    """The objective is one row that no cut of the axis divides, and a set names columns that already exist."""
    verdict = _verdict(**patch)
    assert label in verdict.coupled, 'the coupling is reported against the entry that carries it'
    assert verdict.linking_rows == (), 'and the one constraint here is pointwise, so the border holds no row'
