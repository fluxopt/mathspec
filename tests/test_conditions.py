# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""A named condition is written once under ``conditions:`` and read by name in any other condition (#803)."""

from __future__ import annotations

import copy
import itertools
import operator
import random
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from mathspec import advice, merge, to_spec, typeset, typeset_line
from mathspec._exclusivity import NoRow, Special, Subject, _evaluate, _Grid, overlapping
from mathspec._grammar import parse
from mathspec._resolution import Namespace, resolve_condition
from mathspec._typesetting import FORMATS
from mathspec.errors import LanguageError
from mathspec.program import (
    And,
    ConditionReference,
    DimensionComparison,
    DimensionTableComparison,
    DimensionTableDefined,
    JoinedCondition,
    Mask,
    Not,
    Or,
    ParameterComparison,
    ParameterDefined,
)
from tests.fixtures import SMALL_MODEL, varied

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mathspec.program import Condition
    from mathspec.spec import Spec


#: A unit stands in a period between its build year and its retirement, and
#: two families of rows read that test: the core's capacity and a ramp.
DIMS: dict[str, Any] = {'period': {'dtype': 'int', 'ordered': True}, 'generator': {'dtype': 'str'}}
FRAME = ['period', 'generator']
STANDS = 'build_year <= period_year AND period_year < build_year + lifetime'

CORE: dict[str, Any] = {
    'dimensions': DIMS,
    'parameters': {
        'build_year': {'dims': ['generator']},
        'lifetime': {'dims': ['generator']},
        'period_year': {'dims': ['period']},
        'p_nom': {'dims': ['generator']},
    },
    'conditions': {'stands': {'condition': STANDS, 'description': 'the unit stands in this period'}},
    'variables': {'p': {'dims': FRAME, 'where': 'stands', 'bounds': {'lower': 0}}},
    'constraints': {'cap': {'dims': FRAME, 'where': 'stands', 'expression': 'p <= p_nom'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p, over=[period, generator])'},
}

RAMPING: dict[str, Any] = {
    'dimensions': DIMS,
    'given': {'variables': {'p': {'dims': FRAME}}, 'conditions': {'stands': {'dims': FRAME}}},
    'parameters': {'ramp': {'dims': ['generator']}},
    'constraints': {
        'ramp_up': {
            'dims': FRAME,
            'where': 'stands AND shift(stands, along=period, offset=1)',
            'expression': 'p - shift(p, along=period, offset=1) <= ramp',
        }
    },
}


def test_a_named_condition_stands_where_its_name_is_written_with_its_condition_under_it():
    program = to_spec(CORE).program
    where = program.constraints['cap'].where
    assert where is not None and isinstance(where.root, ConditionReference), 'the use keeps the name the file wrote'
    assert where.root.body == program.conditions['stands'].condition.root, (
        'and carries the condition the entry declares'
    )
    assert program.conditions['stands'].dims == ('generator', 'period'), (
        'a named condition is indexed over the dims its condition reads, sorted by name'
    )
    assert where.names_read == {'build_year', 'lifetime', 'period_year'}, 'a mask reads what its condition reads'
    assert where.dims == ('generator', 'period')


@pytest.mark.parametrize(
    'patch',
    [
        pytest.param({'constraints.cap.where': 'NOT stands'}, id='under-a-connective'),
        pytest.param({'constraints.cap.where': 'stands AND shift(stands, along=period, offset=1)'}, id='in-shift'),
        pytest.param(
            {'assumptions.lives': {'holds': 'lifetime > 0', 'where': 'stands'}}, id='as-an-assumption-s-where'
        ),
        pytest.param({'assumptions.ever': 'count(stands, over=period) >= 1'}, id='in-count'),
        pytest.param(
            {
                'expressions.share': {
                    'dims': FRAME,
                    'cases': {'standing': {'when': 'stands', 'expression': 'p_nom'}},
                    'otherwise': 0,
                }
            },
            id='as-a-when',
        ),
        pytest.param(
            {'conditions.old': 'stands AND lifetime > 30', 'constraints.cap.where': 'old'}, id='in-another-mask'
        ),
        pytest.param(
            {'expressions.half': 'p_nom / 2', 'conditions.big': 'half > 10', 'constraints.cap.where': 'big'},
            id='reading-a-data-only-expression',
        ),
        pytest.param({'conditions.stands': STANDS}, id='the-one-line-form'),
    ],
)
def test_a_named_condition_is_read_wherever_a_where_string_is(patch):
    spec = to_spec(varied(CORE, **patch))
    assert to_spec(spec.to_yaml()).program == spec.program, 'the file reads back to the same program'


def test_a_named_condition_declares_no_frame():
    """A declared frame wider than the condition printed a use over an index no quantifier binds."""
    young = {
        'conditions.young': {'dims': FRAME, 'condition': 'lifetime > 10'},
        'constraints.total': {'dims': ['generator'], 'where': 'young', 'expression': 'sum(p, over=period) <= p_nom'},
    }
    with pytest.raises(LanguageError, match=r"conditions\.young: unknown key 'dims' in a condition entry"):
        to_spec(varied(CORE, **young))


def test_a_variable_that_asks_through_a_named_condition_whether_it_exists_is_refused():
    """The condition resolver refused the bare name only: a named condition is read under its own name."""
    with pytest.raises(
        LanguageError, match=r"variable 'p' asks whether it exists in its own `where:`, through a named condition"
    ):
        to_spec(varied(CORE, **{'conditions.live': 'p', 'variables.p.where': 'live'}))


@pytest.mark.parametrize(
    ('patch', 'says'),
    [
        pytest.param({'conditions': {'a': 'b', 'b': 'a'}}, 'circular condition reference: a -> b -> a', id='a-cycle'),
        pytest.param({'conditions': {'a': 'a'}}, 'circular condition reference: a -> a', id='a-mask-reading-itself'),
        pytest.param({'conditions': {'a': 'True'}}, 'folds to true, so it admits every row', id='always-true'),
        pytest.param({'conditions': {'a': 'NOT True'}}, 'folds to false, so it admits no row', id='always-false'),
        pytest.param(
            {'conditions': {'a': 'c > 0'}, 'expressions.e': 'c * a'},
            "'a' is a named condition, which is true or false where it is read, and not a number",
            id='a-mask-in-arithmetic',
        ),
        pytest.param(
            {'conditions': {'a': 'c > 0'}, 'variables.p.where': 'a == 1'},
            "'a' is a named condition, which is true or false where it is read, and not a number",
            id='a-mask-compared',
        ),
        pytest.param(
            {'given.conditions.m': {'dims': ['g']}, 'expressions.e': 'c * m'},
            "'m' is a named condition, which is true or false where it is read, and not a number",
            id='a-given-mask-in-arithmetic',
        ),
        pytest.param(
            {'given.expressions.ge': {'dims': ['g']}, 'conditions': {'a': 'ge > 0'}},
            "where references the given expression 'ge'",
            id='a-mask-reading-a-given-expression',
        ),
        pytest.param({'conditions': {'c': 'flag'}}, "Condition 'c' collides with the parameter", id='a-name-taken'),
        pytest.param({'conditions': {'a': 'nope'}}, "Condition 'a': 'nope' not found", id='an-unknown-name'),
        pytest.param(
            {'conditions': {'a': 'c > 0'}, 'variables.r.where': 'a'},
            "outside the declared dims ['h']",
            id='a-use-over-a-frame-the-condition-leaves',
        ),
    ],
)
def test_what_a_named_condition_may_not_be_is_refused_at_load(patch, says):
    with pytest.raises(LanguageError, match=None) as raised:
        to_spec(varied(SMALL_MODEL, **patch))
    assert says in str(raised.value), 'the refusal names the mask and what to write instead'


def test_cases_split_by_a_named_condition_are_proved_apart_through_its_condition():
    """The overlap check evaluates a when on a grid of the data it reads, and a mask's data is its condition's."""
    case = {
        'dims': ['g'],
        'cases': {'on': {'when': 'a', 'expression': 1}, 'off': {'when': 'flag', 'expression': 2}},
        'otherwise': 0,
    }
    with pytest.raises(LanguageError, match=r"cases 'off' and 'on' both claim the value where flag is true"):
        to_spec(varied(SMALL_MODEL, **{'conditions.a': 'flag', 'expressions.e': case}))
    apart = varied(case, **{'cases.off.when': 'NOT a'})
    assert to_spec(varied(SMALL_MODEL, **{'conditions.a': 'flag', 'expressions.e': apart}))


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_a_fragment_reads_another_file_s_named_condition_as_boolean_data():
    """#803's ramp read `active == 1` under `given: expressions:`, which a where may not read."""
    program = to_spec(RAMPING).program
    where = program.constraints['ramp_up'].where
    assert where is not None and ParameterDefined('stands', ('generator', 'period')) in where.atoms, (
        'alone, the reading is data the host provides'
    )
    assert sorted(program.given.conditions) == ['stands']


def test_check_notes_the_named_condition_a_fragment_reads():
    """Every other given kind had a note saying who provides it, and a given condition had none."""
    notes = {(note.kind, note.subject): note.text for note in advice(RAMPING)}
    assert "condition 'stands' is read here and declared elsewhere" in notes[('given', 'stands')]


@pytest.mark.parametrize(
    ('reader', 'says'),
    [
        pytest.param(
            varied(RAMPING, **{'given.conditions.stands.dims': ['generator'], 'constraints.ramp_up.where': 'stands'}),
            "reads the given condition 'stands'",
            id='a-reader-that-states-less-than-the-frame',
        ),
        pytest.param(
            varied(
                RAMPING,
                **{'given.conditions': {}, 'given.parameters.stands': {'dims': FRAME, 'dtype': 'bool'}},
            ),
            "reads 'stands' as a given parameter, where '#1' introduces it under 'conditions:'",
            id='a-mask-read-as-a-parameter',
        ),
    ],
)
def test_a_reading_the_definer_does_not_answer_is_refused(reader, says):
    with pytest.raises(LanguageError) as raised:
        merge([CORE, reader])
    assert says in str(raised.value)


def test_a_reader_that_states_a_frame_wider_than_the_named_condition_s_is_refused():
    """A reader stated a superset of the condition's dims, and the merge took it."""
    definer = varied(CORE, **{'conditions.stands': 'lifetime > 0'})
    reader = varied(RAMPING, **{'constraints.ramp_up.where': 'stands'})
    with pytest.raises(LanguageError) as raised:
        merge([definer, reader])
    assert "reads the given condition 'stands' as {'dims': ['generator', 'period']}" in str(raised.value), (
        'the refusal names the frame the reader states'
    )
    assert "introduces it over ['generator']" in str(raised.value), "and the frame the definer's condition reads"


def test_two_fragments_that_define_one_named_condition_collide():
    other = {'dimensions': DIMS, 'parameters': {'retired': {'dims': ['generator'], 'dtype': 'bool'}}}
    with pytest.raises(LanguageError, match=r"fragments '#1' and '#2' both declare the condition 'stands'"):
        merge([CORE, {**other, 'conditions': {'stands': 'NOT retired'}}])


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('fmt', sorted(FORMATS))
def test_a_given_condition_prints_in_the_legend_and_no_line_of_its_own(fmt):
    assert 'a condition another file defines' in typeset(RAMPING, fmt)
    with pytest.raises(LanguageError, match=r"'stands' is a given condition, which prints no line of its own"):
        typeset_line(RAMPING, 'stands', fmt)


def test_the_fixtures_are_never_mutated():
    before = copy.deepcopy((CORE, RAMPING))
    merge([CORE, RAMPING])
    assert before == (CORE, RAMPING)


# ---------------------------------------------------------------------------
# What the exclusivity check proves apart, what it refuses, and what it will not decide.
# ---------------------------------------------------------------------------


#: A storage model carrying one atom of every kind a `when` can be built from.
#: Every axis takes its coordinates from data, so nothing here sizes one.
STORAGE: dict[str, Any] = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'storage': {'ordered': True},
        'period': {'dtype': 'int'},
    },
    'mappings': {'snapshot': {'period': {'dim': 'period'}}},
    'parameters': {
        'cyclic': {'dims': ['storage'], 'dtype': 'bool'},
        'committable': {'dims': ['storage'], 'dtype': 'bool'},
        'kind': {'dims': ['storage'], 'dtype': 'str', 'missing': 'absent'},
        'soc_initial': {'dims': ['storage']},
        'capacity': {'dims': ['storage']},
        'age': {'dims': ['storage'], 'dtype': 'int'},
    },
    'variables': {'soc': {'dims': ['snapshot', 'storage']}},
    'constraints': {'balance': {'dims': ['snapshot', 'storage'], 'expression': 'soc == 1'}},
}


#: A line has a label at each end, or none, and each comparison on an end reads that one label.
END = {'dim': 'bus', 'missing': 'absent'}
NETWORK: dict[str, Any] = {
    'dimensions': {'line': {}, 'bus': {}},
    'mappings': {'line': {'bus0': END, 'bus1': END}},
    'variables': {'flow': {'dims': ['line']}},
    'constraints': {'c': {'dims': ['line'], 'expression': 'flow >= 0'}},
}

#: The same network with a third end, so two pairs of columns can share one.
THREE_ENDS: dict[str, Any] = varied(NETWORK, **{'mappings.line.bus2': END})

#: A unit reads `kind` at its technology, through `tech` or through `backup`, and a
#: technology reads it at its parent through `parent`, so one read can sit inside another.
#: `is_a` is one condition a case can test at a technology and read through a mapping.
SOME_TECH = {'dim': 'tech', 'missing': 'absent'}
FLEET: dict[str, Any] = {
    'dimensions': {'unit': {}, 'tech': {}},
    'conditions': {'is_a': {'condition': "kind == 'a'"}},
    'mappings': {
        'unit': {'tech': SOME_TECH, 'backup': SOME_TECH},
        'tech': {'parent': SOME_TECH},
    },
    'parameters': {'kind': {'dims': ['tech'], 'dtype': 'str', 'missing': 'absent'}, 'cap': {'dims': ['unit']}},
    'variables': {'p': {'dims': ['unit']}},
    'constraints': {'c': {'dims': ['unit'], 'expression': 'p >= 0'}},
}


@pytest.fixture(scope='module')
def spec() -> Spec:
    return to_spec(STORAGE)


def refusals(spec: Spec, cases: dict[str, str]) -> list[str]:
    """Resolve each case's `when` against *spec*, then decide every pair."""
    namespace = Namespace(spec)
    return list(
        overlapping(
            {name: _mask(when, namespace, name) for name, when in cases.items()},
            namespace.dtypes,
            namespace.defaults,
        )
    )


def _mask(text: str, namespace: Namespace, name: str) -> Condition:
    """Resolved but not folded, which is the shape a case's `when` reaches the prover in."""
    errors: list[str] = []
    mask = resolve_condition(parse(text), namespace, f"case '{name}'", errors)
    assert not errors, errors
    assert mask is not None
    return mask


_Table = dict[tuple[str, ...], Any]

_OPERATORS = {'==': operator.eq, '!=': operator.ne}


def _fleets() -> Iterator[tuple[dict[str, str], dict[str, _Table]]]:
    """Every coordinate of one unit in every fleet over t1 and t2: each label there or not, each kind a, b, c or absent."""
    techs = ('t1', 't2')
    targets = [*techs, None]
    for own, mine, backup, parents, kinds in itertools.product(
        techs,
        targets,
        targets,
        itertools.product(targets, repeat=2),
        itertools.product(['a', 'b', 'c', None], repeat=2),
    ):
        data = {
            'unit': {('u',): {'tech': mine, 'backup': backup}},
            'tech': {(tech,): {'parent': parent} for tech, parent in zip(techs, parents, strict=True)},
            'kind': {(tech,): kind for tech, kind in zip(techs, kinds, strict=True) if kind},
        }
        yield {'unit': 'u', 'tech': own}, data


def _holds(node: Condition, at: dict[str, str], data: dict[str, _Table]) -> bool:
    """Whether *node* holds at the coordinate *at*, read off *data* without the prover."""
    match node:
        case Not(operand=operand):
            return not _holds(operand, at, data)
        case And(left=left, right=right):
            return _holds(left, at, data) and _holds(right, at, data)
        case Or(left=left, right=right):
            return _holds(left, at, data) or _holds(right, at, data)
        case ConditionReference(body=body):
            return _holds(body, at, data)
        case ParameterDefined(name=name, dims=dims):
            return _key(at, dims) in data[name]
        case DimensionTableDefined(name=name, column=column, dims=dims):
            return data[name][_key(at, dims)][column] is not None
        case ParameterComparison(name=name, op=op, value=value, dims=dims):
            read = data[name].get(_key(at, dims))
            return read is not None and _OPERATORS[op](read, value)
        case DimensionTableComparison(name=name, column=column, op=op, value=value, dims=dims):
            label = data[name][_key(at, dims)][column]
            return label is not None and _OPERATORS[op](label, value)
        case DimensionComparison(name=name, op=op, value=value):
            return _OPERATORS[op](at[name], value)
        case JoinedCondition(operand=operand, columns=columns):
            row = data[columns.name][_key(at, tuple(columns.dim(role) for role in columns.table.key))]
            if None in (row[role] for role in columns.dropped):
                return False
            return _holds(operand.root, at | {columns.dim(role): row[role] for role in columns.dropped}, data)
        case _:
            msg = f'{node} is not read off a fleet'
            raise TypeError(msg)


def _key(at: dict[str, str], dims: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(at[dim] for dim in dims)


class TestProvesApart:
    @pytest.mark.parametrize(
        ('cases', 'claim'),
        [
            pytest.param(
                {
                    'first_ts': 'not cyclic and position(snapshot) == 0',
                    'all_other_ts': '(not cyclic and position(snapshot) != 0) or cyclic',
                },
                'the two regimes are exact complements, spelled as the issue spells them less '
                "`cyclic_state_of_charge == True`, which is a load error: a bool's bare name is its value",
                id='the-storage-split-from-the-issue',
            ),
            pytest.param(
                {'battery': "kind == 'battery'", 'hydrogen': "kind == 'h2'"},
                'a storage carries one kind, so two labels are apart where a propositional reading invents a '
                'storage that is both',
                id='a-category-split',
            ),
            pytest.param(
                {'first': 'position(snapshot) == 0', 'rest': 'position(snapshot) > 0'},
                'no row sits at rank 0 and past it at once, whatever order the coordinates arrive in (#32)',
                id='an-ordering-on-a-position',
            ),
            pytest.param(
                {'final_two': 'position(snapshot) >= -2', 'earlier': 'position(snapshot) < -2'},
                'a rank is inside the last two or before them: ranks run away from -1, and nothing follows it',
                id='a-band-counted-from-the-back',
            ),
            pytest.param(
                {'small': 'capacity and capacity <= 10', 'large': 'capacity and capacity > 10'},
                'a capacity is at most 10 or above it, with the absent capacity a region of its own',
                id='numeric-bands',
            ),
            pytest.param(
                {'new': 'age < 1', 'old': 'age > 0'},
                '`age` is declared int, so the bands are complements over the integers; a midpoint invented in '
                'the gap is a coordinate the subject cannot take, and the refusal it manufactures names 0.5 — '
                'a value no data produces, with a rewrite the file has already followed',
                id='an-integer-admits-no-value-between-its-bands',
            ),
        ],
    )
    def test_a_pair_that_shares_no_coordinate_is_proved_apart(self, spec: Spec, cases: dict[str, str], claim: str):
        assert refusals(spec, cases) == [], claim

    @pytest.mark.parametrize(
        'cases',
        [
            pytest.param({'boundary': 'position(snapshot) == 0'}, id='boundary'),
            pytest.param({'modular': 'cyclic'}, id='modular'),
            pytest.param(
                {'always_on': 'not committable', 'boundary': 'committable and position(snapshot) == 0'},
                id='always_on',
            ),
        ],
    )
    def test_the_ramp_regimes_from_the_issue(self, spec: Spec, cases: dict[str, str]):
        """The three quantities #2 factors a PyPSA ramp limit into, less each one's `otherwise`."""
        assert refusals(spec, cases) == [], f'{cases} claims no coordinate twice'

    def test_a_when_of_true_is_not_a_fallback(self, spec: Spec):
        """The fallback is the entry's `otherwise:`, and nothing inside `cases:` stands in for it."""
        cases = {'first': 'position(snapshot) == 0', 'everything': 'True'}
        assert refusals(spec, cases), 'a case whose `when` is True claims every coordinate'


@pytest.fixture(scope='module')
def overlap(spec: Spec) -> str:
    """The one refusal a bool against a label draws, read once for every fragment asserted on it."""
    [refusal] = refusals(spec, {'cyclic': 'cyclic', 'battery': "kind == 'battery'"})
    return refusal


class TestRefuses:
    def test_every_overlapping_pair_is_named(self, spec: Spec):
        """Not the first: a set with three problems has three sentences."""
        cases = {'a': 'cyclic', 'b': 'committable', 'c': "kind == 'battery'"}
        assert len(refusals(spec, cases)) == 3, 'each of the three pairs overlaps'

    def test_defined_is_not_non_zero(self, spec: Spec):
        """A bare name and `== 0` are different questions, so a zero capacity is in both."""
        [refusal] = refusals(spec, {'has_initial': 'soc_initial', 'zero': 'soc_initial == 0'})
        assert 'soc_initial is 0.0' in refusal


class TestWillNotDecide:
    def test_both_ends_of_one_axis(self, spec: Spec):
        """The one that matters: first and last are the same row on a one-member horizon, and how many members an axis has is data."""
        [refusal] = refusals(spec, {'first': 'position(snapshot) == 0', 'last': 'position(snapshot) == -1'})
        assert 'cannot be told apart before the data arrives' in refusal
        assert 'Count from one end only' in refusal

    def test_a_group_is_named_as_the_group_it_is(self, spec: Spec):
        """`within=` counts within each group, and the refusal says which."""
        cases = {
            'first': 'position(snapshot, within=snapshot[period]) == 0',
            'last': 'position(snapshot, within=snapshot[period]) == -1',
        }
        [refusal] = refusals(spec, cases)
        assert 'within each snapshot[period] group' in refusal

    def test_a_literal_written_first_is_named_as_the_order_it_is(self, spec: Spec):
        """The advice was to do what the author had already done."""
        [refusal] = refusals(spec, {'big': '2 < capacity', 'small': '2 >= capacity'})
        assert "cases 'big' and 'small'" in refusal, 'the pair is refused once, not each case on its own'
        assert 'the literal is on the left' in refusal
        assert 'capacity > 2.0' not in refusal, 'the rewrite quotes the number as the file wrote it'
        assert 'capacity > 2' in refusal, 'the rewrite is the same test written the other way round'

    @pytest.mark.parametrize(
        ('when', 'rewrite'),
        [
            pytest.param('-2 < capacity', 'capacity > -2', id='a-signed-literal'),
            pytest.param('2.5 >= capacity', 'capacity <= 2.5', id='a-fraction-and-a-flipped-comparator'),
            pytest.param('0 != age', 'age != 0', id='a-comparator-that-is-its-own-mirror'),
            pytest.param('123456789 < capacity', 'capacity > 123456789', id='a-literal-longer-than-six-digits'),
        ],
    )
    def test_the_rewrite_is_the_same_test_with_the_sides_swapped(self, spec: Spec, when: str, rewrite: str):
        """The literal is quoted as the file wrote it: rounded to six digits, `123456789` became `1.23457e+08`, a different test."""
        [refusal] = refusals(spec, {'one': when, 'two': 'cyclic'})
        assert rewrite in refusal

    def test_a_comparison_of_real_expressions_keeps_the_general_refusal(self, spec: Spec):
        """Only the plain shape is named; anything else is still the data's to decide."""
        [refusal] = refusals(spec, {'over': 'capacity > soc_initial', 'under': 'capacity <= soc_initial'})
        assert 'it compares expressions, whose values only the data decides' in refusal

    def test_a_bool_compared_to_a_number(self, spec: Spec):
        """Resolution admits it, and truth is not a magnitude to put in order."""
        [refusal] = refusals(spec, {'on': 'cyclic == 1', 'off': 'not cyclic'})
        assert 'Write the bare name, or `not cyclic`' in refusal


class TestSoundness:
    """A pair proved apart must stay apart on a grid finer than the cells it reasoned on."""

    ATOMS: ClassVar[tuple[str, ...]] = (
        'capacity',
        'capacity > 0',
        'capacity <= 10',
        'capacity == 0',
        'cyclic',
        'kind',
        "kind == 'battery'",
        "kind != 'h2'",
        'position(storage) == 0',
        'position(storage) != 0',
        'position(storage) == -1',
        'position(storage) > 0',
    )

    #: Finer than the cells: two points inside bands the masks cannot tell
    #: apart, absence, and labels no mask names.
    GRID: ClassVar[dict[str, list[Any]]] = {
        'capacity': [Special.NULL, -1e9, -5.0, -0.5, 0.0, 0.5, 9.5, 10.0, 10.5, 1e9],
        'cyclic': [Special.NULL, True, False],
        'kind': [Special.NULL, 'battery', 'h2', 'coal', 'nuclear'],
        'storage': [0, 1, 2],
    }

    #: What a missing row reads as, drawn per pair: one of these as a plain
    #: `missing:`, up to two as a reading per label, or none, which has no
    #: value. A value sits on a literal, between two, or past them. `absent`
    #: has no value, and under `refused` the data has the row.
    READINGS: ClassVar[dict[str, list[Any]]] = {
        'capacity': [0.0, 7.0, 10.0, 1e9, 'absent', 'refused'],
        'cyclic': [True, False, 'absent', 'refused'],
    }

    def _drawn(self, rng: random.Random, values: list[Any]) -> Any:
        """A plain value, a reading per label, or `None` for no value."""
        form = rng.choice(['none', 'plain', 'by'])
        if form == 'plain':
            return rng.choice([v for v in values if not isinstance(v, str)])
        return tuple(rng.sample(values, rng.randint(1, 2))) if form == 'by' else None

    @staticmethod
    def _no_row(default: Any) -> list[Any]:
        """The points where the parameter has no row: one per reading of a reading per label."""
        if not isinstance(default, tuple):
            return [Special.NULL]
        values = [r if isinstance(r, bool) else NoRow(r) for r in default if not isinstance(r, str)]
        return [Special.NULL] * ('absent' in default) + values

    def _random_mask(self, rng: random.Random, atoms: list[Any], depth: int = 0) -> Any:
        if depth >= 2 or rng.random() < 0.45:
            atom = rng.choice(atoms)
            return Not(atom) if rng.random() < 0.25 else atom
        left = self._random_mask(rng, atoms, depth + 1)
        right = self._random_mask(rng, atoms, depth + 1)
        node = And(left, right) if rng.random() < 0.5 else Or(left, right)
        return Not(node) if rng.random() < 0.15 else node

    @pytest.mark.parametrize('seed', [1, 7])
    def test_a_pair_proved_apart_stays_apart_on_a_finer_grid(self, spec: Spec, seed: int):
        namespace = Namespace(spec)
        atoms = [_mask(text, namespace, 'a probe') for text in self.ATOMS]
        subjects = {
            'capacity': Subject('param', 'capacity'),
            'cyclic': Subject('param', 'cyclic'),
            'kind': Subject('param', 'kind'),
            'storage': Subject('rank', 'storage'),
        }
        rng = random.Random(seed)
        dtypes = namespace.dtypes
        proved = 0
        for _ in range(2000):
            first, second = self._random_mask(rng, atoms), self._random_mask(rng, atoms)
            drawn = {name: self._drawn(rng, values) for name, values in self.READINGS.items()}
            defaults = {name: value for name, value in drawn.items() if value is not None}
            if list(overlapping({'a': first, 'b': second}, dtypes, defaults)):
                continue
            proved += 1
            cells = _Grid.of([Mask(first), Mask(second)], dtypes, defaults)
            points = {
                name: [v for v in values if v is not Special.NULL] + self._no_row(defaults.get(name))
                if name in self.READINGS
                else values
                for name, values in self.GRID.items()
            }
            for combination in itertools.product(*points.values()):
                point = {subjects[name]: value for name, value in zip(points, combination, strict=True)}
                both = _evaluate(first, point, cells) and _evaluate(second, point, cells)
                assert not both, f'both cases claim {point} under {defaults} — the cells hid a witness'
        assert proved > 150, f'only {proved} pairs proved apart; the fuzz is not exercising the check'

    MAPPING_ATOMS: ClassVar[tuple[str, ...]] = (
        'line[bus0]',
        'line[bus2]',
        "line[bus0] == 'north'",
        "line[bus0] != 'north'",
        "line[bus1] == 'south'",
        'line[bus0] == line[bus1]',
        'line[bus0] != line[bus1]',
        'line[bus0] != line[bus2]',
        'line[bus2] == line[bus1]',
    )

    @pytest.mark.parametrize('seed', [1, 7])
    def test_mappings_proved_apart_stay_apart_on_every_row(self, seed: int):
        """The same walk over the mappings of a line: each holds no label, or one the masks name or never name."""
        namespace = Namespace(to_spec(THREE_ENDS))
        atoms = [_mask(text, namespace, 'a probe') for text in self.MAPPING_ATOMS]
        columns = ('bus0', 'bus1', 'bus2')
        pairs = list(itertools.combinations(columns, 2))
        grid = [
            {
                **{Subject('table', 'line', column): label for column, label in zip(columns, labels, strict=True)},
                **{
                    Subject('table_pair', 'line', 'line', pair): labels[columns.index(pair[0])]
                    == labels[columns.index(pair[1])]
                    for pair in pairs
                },
            }
            for labels in itertools.product(['north', 'south', 'east', Special.NULL], repeat=len(columns))
        ]

        rng = random.Random(seed)
        proved = 0
        for _ in range(2000):
            first, second = self._random_mask(rng, atoms), self._random_mask(rng, atoms)
            if list(overlapping({'a': first, 'b': second}, namespace.dtypes, namespace.defaults)):
                continue
            proved += 1
            cells = _Grid.of([Mask(first), Mask(second)], namespace.dtypes, namespace.defaults)
            for point in grid:
                both = _evaluate(first, point, cells) and _evaluate(second, point, cells)
                assert not both, f'both cases claim {point} — the cells hid a witness'
        assert proved > 150, f'only {proved} pairs proved apart; the fuzz is not exercising the check'

    JOINED_ATOMS: ClassVar[tuple[str, ...]] = (
        'unit[tech]',
        'kind',
        "kind == 'a'",
        "kind != 'b'",
        'is_a',
        "tech == 't1'",
        "unit[tech] == 't1'",
        'at(kind, by=unit[tech])',
        "at(kind == 'a', by=unit[tech])",
        "at(kind != 'b', by=unit[tech])",
        'at(is_a, by=unit[tech])',
        "at(tech == 't1', by=unit[tech])",
        "at(kind == 'b', by=unit[backup])",
        "at(kind == 'a', by=tech[parent])",
        'at(not is_a, by=tech[parent])',
        "at(tech[parent] and kind == 'b', by=unit[tech])",
        "at(at(kind == 'a', by=tech[parent]), by=unit[tech])",
    )

    @pytest.mark.parametrize('seed', [1, 7])
    def test_a_read_through_a_mapping_proved_apart_stays_apart_in_every_fleet(self, seed: int):
        """The same walk, with each atom read straight off every fleet of one unit and two technologies."""
        namespace = Namespace(to_spec(FLEET))
        atoms = [_mask(text, namespace, 'a probe') for text in self.JOINED_ATOMS]
        fleets = list(_fleets())
        everywhere = (1 << len(fleets)) - 1
        held = {
            id(atom): sum(1 << i for i, (at, data) in enumerate(fleets) if _holds(atom, at, data)) for atom in atoms
        }

        def claimed(node: Condition) -> int:
            match node:
                case Not(operand=operand):
                    return everywhere & ~claimed(operand)
                case And(left=left, right=right):
                    return claimed(left) & claimed(right)
                case Or(left=left, right=right):
                    return claimed(left) | claimed(right)
                case _:
                    return held[id(node)]

        rng = random.Random(seed)
        proved = 0
        for _ in range(2000):
            first, second = self._random_mask(rng, atoms), self._random_mask(rng, atoms)
            if list(overlapping({'a': first, 'b': second}, namespace.dtypes, namespace.defaults)):
                continue
            proved += 1
            both = claimed(first) & claimed(second)
            assert not both, f'both cases claim {fleets[both.bit_length() - 1]}'
        assert proved > 150, f'only {proved} pairs proved apart; the fuzz is not exercising the check'


class TestAMissingRow:
    CASES: ClassVar[dict[str, str]] = {'lossless': 'efficiency == 1', 'not_given': 'not efficiency'}

    def test_a_missing_row_compares_as_the_value_it_reads_as(self):
        """Both cases claim a storage with no `efficiency` row: it is not given, and it reads 1."""
        spec = to_spec(varied(STORAGE, **{'parameters.efficiency': {'dims': ['storage'], 'missing': 1}}))
        [refusal] = refusals(spec, self.CASES)
        assert 'efficiency has no row' in refusal, 'the witness is the missing row'
        assert 'absent' not in refusal, 'the witness does not use the name of a reading for a missing row'


class TestAMappingWithNoLabel:
    """A comparison on a mapping is false where the mapping gives no label, whatever its operator."""

    @pytest.mark.parametrize(
        'cases',
        [
            pytest.param(
                {'same': 'not line[bus0] == line[bus1]', 'different': 'not line[bus0] != line[bus1]'},
                id='two-columns',
            ),
            pytest.param(
                {'north': "not line[bus0] == 'north'", 'elsewhere': "not line[bus0] != 'north'"},
                id='a-column-and-a-label',
            ),
        ],
    )
    def test_the_negations_of_two_complements_both_claim_a_missing_label(self, cases: dict[str, str]):
        """Both cases claim a line with no `bus0`: `==` and `!=` are both false there."""
        [refusal] = refusals(to_spec(NETWORK), cases)
        assert 'has no label' in refusal, 'the witness is a missing label'

    @pytest.mark.parametrize(
        ('cases', 'model'),
        [
            pytest.param({'kept': "line[bus0] != 'north'", 'left_out': 'not line[bus0]'}, NETWORK, id='a-label'),
            pytest.param({'kept': 'line[bus0] != line[bus1]', 'left_out': 'not line[bus0]'}, NETWORK, id='two-columns'),
            pytest.param(
                {'later': 'snapshot[period] != 2030', 'left_out': 'not snapshot[period]'},
                varied(STORAGE, **{'mappings.snapshot.period.missing': 'absent'}),
                id='a-number',
            ),
        ],
    )
    def test_a_comparison_and_the_missing_label_are_apart(self, cases: dict[str, str], model: dict[str, Any]):
        """A comparison is true only where the mapping gives a label, so `not` of the bare read excludes it."""
        assert refusals(to_spec(model), cases) == [], 'no line both has a label and has none'

    @pytest.mark.parametrize(
        ('cases', 'witness'),
        [
            pytest.param(
                {'loop': 'line[bus0] == line[bus1]', 'north': "line[bus0] == 'north'"},
                "where line[bus0] is 'north', line[bus0] vs line[bus1] is equal.",
                id='a-column-value-says-the-label-exists',
            ),
            pytest.param(
                {'listed': 'line[bus0]', 'again': 'line[bus0]'},
                'where line[bus0] has a label.',
                id='the-bare-read-says-it',
            ),
        ],
    )
    def test_a_label_both_cases_read_is_still_found(self, cases: dict[str, str], witness: str):
        """The mirror: the label is there for both cases, and the witness says so once."""
        [refusal] = refusals(to_spec(NETWORK), cases)
        assert witness in refusal


class TestTwoPairsOfColumns:
    """Each pair of columns is its own fact: a line can have `bus0 == bus1` and `bus0 != bus2` at once."""

    def test_two_pairs_that_share_a_column_both_claim_a_line(self):
        """Both cases claim a line whose `bus0` is its `bus1` but not its `bus2`."""
        [refusal] = refusals(to_spec(THREE_ENDS), {'a': 'line[bus0] == line[bus1]', 'b': 'line[bus0] != line[bus2]'})
        assert 'line[bus0] vs line[bus1] is equal' in refusal, 'the witness names the columns of each pair'
        assert 'line[bus0] vs line[bus2] is different' in refusal, 'the witness names the columns of each pair'


class TestAConditionReadThroughAMapping:
    """`at(<condition>, by=d[c])` reads one row of `d`, so two reads through one `by=` reach one label."""

    @pytest.mark.parametrize(
        ('cases', 'witness'),
        [
            pytest.param(
                {'a': "at(kind == 'a', by=unit[tech])", 'not_b': "at(kind != 'b', by=unit[tech])"},
                "where kind through unit[tech] is 'a'.",
                id='overlapping-reads-through-one-row',
            ),
            pytest.param(
                {'a': "at(kind == 'a', by=unit[tech])", 'b': "at(kind == 'b', by=unit[backup])"},
                "where kind through unit[tech] is 'a', kind through unit[backup] is 'b'.",
                id='reads-through-two-mappings',
            ),
            pytest.param(
                {'a': "at(kind == 'a', by=unit[tech])", 'b': "kind == 'b'"},
                "where kind through unit[tech] is 'a', kind is 'b'.",
                id='a-read-and-the-same-parameter-at-the-coordinate',
            ),
            pytest.param(
                {'own': 'not is_a', 'read': 'at(is_a, by=unit[tech])'},
                "where kind is anything else, kind through unit[tech] is 'a'.",
                id='one-condition-at-the-coordinate-and-through-a-row',
            ),
            pytest.param(
                {'a': "at(at(kind == 'a', by=tech[parent]), by=unit[tech])", 'b': "at(kind == 'b', by=tech[parent])"},
                "where kind through tech[parent] through unit[tech] is 'a', kind through tech[parent] is 'b'.",
                id='a-read-inside-another-and-the-inner-read-alone',
            ),
        ],
    )
    def test_reads_that_can_reach_two_labels_still_overlap(self, cases: dict[str, str], witness: str):
        """A unit is claimed by both where its reads reach labels both cases admit."""
        [refusal] = refusals(to_spec(FLEET), cases)
        assert witness in refusal


def test_the_one_line_form_writes_back_as_written():
    spec = to_spec(varied(CORE, **{'conditions.stands': STANDS}))
    assert spec.to_dict()['conditions'] == {'stands': STANDS}, 'a mask with no words is one where string'
