# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""What `unbounded_notes` may claim with no data."""

from __future__ import annotations

import pytest

from mathspec._boundedness import unbounded_notes
from mathspec._operators import BUILTIN_NAMES
from tests.fixtures import SMALL_MODEL, spec_of, varied

BASE = varied(
    SMALL_MODEL,
    variables={'v': {'dims': ['g']}, 'w': {'dims': ['g']}},
    objective={'sense': 'minimize', 'expression': 'sum(v, over=g)'},
)


def _advice(**patch):
    return unbounded_notes(spec_of(BASE, **patch).program)


def _notes(**patch) -> list[str]:
    return [str(a) for a in _advice(**patch)]


@pytest.mark.parametrize(
    ('objective', 'side'),
    [
        pytest.param('sum(two * v, over=g)', 'lower', id='a-named-positive-coefficient-keeps-the-sign'),
        pytest.param('sum(neg * v, over=g)', 'upper', id='a-named-negative-coefficient-flips-it'),
        pytest.param('sum(v / two, over=g)', 'lower', id='a-named-divisor-keeps-it'),
    ],
)
def test_a_named_constant_coefficient_carries_its_sign(objective, side):
    """A coefficient written as an ``expressions:`` entry reaches the pass as a ``ExpressionReference`` node over its constant."""
    notes = _notes(
        **{
            'objective.expression': objective,
            'expressions.two': {'expression': '2'},
            'expressions.neg': {'expression': '-3'},
        }
    )
    assert len(notes) == 1, 'one variable is unbounded, so one note'
    assert f'bounds.{side}' in notes[0], 'the note names the side the objective improves toward'


#: One objective per built-in, each driving a free variable through that
#: operator and nothing else. Keyed by name rather than listed, so a fifth
#: built-in arrives with a case of its own.
THROUGH_EACH_OPERATOR = {
    'sum': {'objective.expression': 'sum(v, over=g)'},
    'shift': {'objective.expression': 'sum(shift(v, along=g, offset=1), over=g)'},
    'sum_back': {'objective.expression': 'sum(sum_back(v, along=g, window=2), over=g)'},
    'at': {'variables.u': {'dims': ['h']}, 'objective.expression': 'sum(at(u, by=g[h]), over=g)'},
}

#: `dual` is refused in any objective, and boundedness walks the objective —
#: so its `Dual` leaf never reaches `_walk`, and carries no variable to hand a
#: sign to in any case. Exempt, not a missing case.
REPORTED_ONLY = {'dual'}


@pytest.mark.parametrize('builtin', sorted(BUILTIN_NAMES - REPORTED_ONLY))
def test_every_operator_hands_its_sign_to_its_operand(builtin):
    """`_record_signs` gives all four built-ins one arm, on a claim each of them has to keep."""
    assert builtin in THROUGH_EACH_OPERATOR, (
        f"the built-in '{builtin}' has no case here. Add the objective that drives a free variable "
        f'through it — or, if it does not hand its sign to its operand, split the shape-node arm of `_record_signs`.'
    )
    notes = _notes(**THROUGH_EACH_OPERATOR[builtin])
    assert len(notes) == 1, 'one variable is driven and unopposed, so one note'
    assert 'bounds.lower' in notes[0], 'a minimize objective over a +v term runs down, through the operator too'


def test_every_unopposed_variable_is_named():
    advice = _advice(**{'objective.expression': 'sum(v + w, over=g)'})
    assert [(a.kind, a.subject) for a in advice] == [('unbounded', 'v'), ('unbounded', 'w')], (
        'one piece of advice per variable, in objective order'
    )


def test_the_note_names_the_rewrite():
    (note,) = _notes()
    assert 'Give it a finite bounds.lower, or the constraint that was meant to define it.' in note
