# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT


"""`docs/reference/language/errors.md`, Errors and advice: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import pytest

from mathspec import advice, to_spec
from mathspec._boundedness import unbounded_notes
from mathspec._operators import BUILTIN_NAMES
from mathspec.program import AdviceKind
from tests.fixtures import EXAMPLES, SMALL_MODEL, raw_of, spec_of, varied

#: ``h`` is the target of ``lk`` and nothing else reaches it; ``g`` is an axis.
TARGET_ONLY = varied(
    SMALL_MODEL, variables={'p': {'dims': ['g']}}, objective={'sense': 'minimize', 'expression': 'sum(p * c)'}
)


#: The same with the mapping gone, so nothing reaches ``h`` at all.
UNREACHED = varied(TARGET_ONLY, mappings={})


#: A model with one note of each kind: nothing reaches `h`, and `p` is driven
#: down by the objective with an open lower bound and no constraint on it.
BOTH_KINDS = varied(UNREACHED, **{'objective.expression': 'sum(p)', 'variables.p.bounds': {'lower': None}})


#: A spec whose only note is the third kind: `flow` is a column this file
#: reads and whatever it is layered onto builds. `p` is bounded on both sides
#: and every dimension is indexed, so neither other pass has anything to say.
READS_A_COLUMN = {
    'dimensions': {'g': {'dtype': 'str'}},
    'given': {'variables': {'flow': {'dims': ['g']}}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}}},
    'constraints': {'tie': {'dims': ['g'], 'expression': 'p == flow'}},
}


def _written(model: dict, tmp_path: Path) -> Path:
    """The model as a file on disk — JSON is YAML."""
    path = tmp_path / 'model.yaml'
    path.write_text(json.dumps(model))
    return path


MINIMIZED = varied(
    SMALL_MODEL,
    variables={'v': {'dims': ['g']}, 'w': {'dims': ['g']}},
    objective={'sense': 'minimize', 'expression': 'sum(v, over=g)'},
)


def _advice(**patch):
    return unbounded_notes(spec_of(MINIMIZED, **patch).program)


def _notes(**patch) -> list[str]:
    return [str(a) for a in _advice(**patch)]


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


FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'every_program_node.yaml'


class TestContract:
    def test_a_column_read_and_not_built_is_in_the_advice(self):
        (note,) = advice(READS_A_COLUMN)
        assert (note.kind, note.subject) == ('given', 'flow')
        assert 'layered onto provides it' in str(note), 'the note says whose job the column is'
        assert 'merge()' in str(note), 'and names the verb that folds the reading away where a sibling builds it'

    def test_the_note_names_the_rewrite(self):
        (note,) = _notes()
        assert 'Give it a finite bounds.lower, or the constraint that was meant to define it.' in note


class TestEdgeCases:
    def test_a_dimension_nothing_reaches_is_named(self):
        (note,) = advice(UNREACHED)
        assert (note.kind, note.subject) == ('never-an-axis', 'h')
        assert str(note) == (
            "dimension 'h' is never used: nothing is indexed by it, nothing sums into it, and no mapping is declared "
            'under it or names it as its dim:. Remove it, or keep it if the entries that use it are still to be written.'
        )

    def test_every_kind_a_consumer_can_pin_against_is_produced_here(self):
        kinds = {note.kind for note in (*advice(BOTH_KINDS), *advice(READS_A_COLUMN))}
        assert kinds == set(get_args(AdviceKind)), 'every kind a consumer can pin against is one these fixtures produce'

    @pytest.mark.parametrize(
        'form',
        [
            pytest.param(_written, id='a-path'),
            pytest.param(lambda model, _: model, id='a-mapping'),
            pytest.param(lambda model, _: to_spec(model), id='a-spec'),
            pytest.param(lambda model, _: to_spec(model).program, id='a-program'),
        ],
    )
    def test_the_answer_does_not_turn_on_which_state_it_is_asked_of(self, form, tmp_path):
        """A `Program` was advised of one kind and every other input of two (#210), with no signal that a rule had been skipped."""
        assert [(n.kind, n.subject) for n in advice(form(BOTH_KINDS, tmp_path))] == [
            ('never-an-axis', 'h'),
            ('unbounded', 'p'),
        ], 'one model, one answer, whichever of the four the caller happens to hold'

    @pytest.mark.parametrize('example', ['piecewise', 'piecewise_lp', 'piecewise_ragged', 'sos'])
    def test_every_formulation_gets_the_answer_its_expansion_gets(self, example):
        raw = varied(raw_of(EXAMPLES / f'{example}.yaml'), constraints={}, **{'objective.sense': 'maximize'})
        assert [(n.kind, n.subject) for n in advice(varied(raw, piecewise={}))] == [('unbounded', 'op_cost')], (
            'without its curve nothing holds op_cost, so the answer below turns on reading the curve'
        )
        spec = to_spec(raw)
        as_written = [(n.kind, n.subject) for n in advice(spec)]
        assert as_written == [(n.kind, n.subject) for n in advice(spec.expand())] == [], (
            'one model, one answer, entry or rows'
        )

    @pytest.mark.parametrize(
        ('objective', 'side'),
        [
            pytest.param('sum(two * v, over=g)', 'lower', id='a-named-positive-coefficient-keeps-the-sign'),
            pytest.param('sum(neg * v, over=g)', 'upper', id='a-named-negative-coefficient-flips-it'),
            pytest.param('sum(v / two, over=g)', 'lower', id='a-named-divisor-keeps-it'),
        ],
    )
    def test_a_named_constant_coefficient_carries_its_sign(self, objective, side):
        notes = _notes(
            **{
                'objective.expression': objective,
                'expressions.two': {'expression': '2'},
                'expressions.neg': {'expression': '-3'},
            }
        )
        assert len(notes) == 1, 'one variable is unbounded, so one note'
        assert f'bounds.{side}' in notes[0], 'the note names the side the objective improves toward'

    @pytest.mark.parametrize('builtin', sorted(BUILTIN_NAMES - REPORTED_ONLY))
    def test_every_operator_hands_its_sign_to_its_operand(self, builtin):
        assert builtin in THROUGH_EACH_OPERATOR, (
            f"the built-in '{builtin}' has no case here. Add the objective that drives a free variable "
            f'through it — or, if it does not hand its sign to its operand, split the shape-node arm of `_record_signs`.'
        )
        notes = _notes(**THROUGH_EACH_OPERATOR[builtin])
        assert len(notes) == 1, 'one variable is driven and unopposed, so one note'
        assert 'bounds.lower' in notes[0], 'a minimize objective over a +v term runs down, through the operator too'

    def test_every_unopposed_variable_is_named(self):
        advice = _advice(**{'objective.expression': 'sum(v + w, over=g)'})
        assert [(a.kind, a.subject) for a in advice] == [('unbounded', 'v'), ('unbounded', 'w')], (
            'one piece of advice per variable, in objective order'
        )

    @pytest.mark.parametrize('dimension', ['t', 'g', 'zone'])
    def test_every_node_a_program_can_carry_gets_a_verdict_without_raising(self, dimension):
        verdict = to_spec(FIXTURE).program.separability[dimension]
        assert isinstance(verdict.ahead, int), 'a verdict comes back for every axis of the widest model there is'
