# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/named.md`, Named expressions, conditions and macros: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import copy
import itertools
import operator
import random
from dataclasses import fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any

import pytest

from mathspec import advice, merge, override, to_markdown, to_spec, typeset, typeset_line
from mathspec._canonical import canonical_yaml
from mathspec._exclusivity import CELL_BUDGET, NoRow, Special, Subject, _evaluate, _Grid, overlapping
from mathspec._grammar import parse
from mathspec._operators import BUILTIN_NAMES, OPERATOR_NAMES
from mathspec._resolution import Namespace, resolve_condition
from mathspec._typesetting import FORMATS
from mathspec.errors import DimensionError, LanguageError, SchemaError
from mathspec.program import (
    And,
    Axis,
    ConditionReference,
    DimensionComparison,
    DimensionTableComparison,
    DimensionTableDefined,
    ExpressionReference,
    JoinedCondition,
    Mask,
    Multiply,
    Not,
    Or,
    ParameterComparison,
    ParameterDefined,
    ParameterReference,
    Sum,
    Translate,
    VariableDefined,
    VariableReference,
)
from tests.fixtures import (
    BALANCE,
    BUS_DIMS,
    BUS_FRAME,
    DEMAND,
    DISPATCH_MODEL,
    FLEET,
    H_LABELS,
    INJECTION,
    MISSING_BY_H,
    SMALL_MODEL,
    UP,
    cased,
    comparison_of,
    expression_of,
    raw_of,
    refusal_of,
    section,
    sets_reversed,
    small_spec,
    spec_of,
    up_model,
    varied,
    where_of,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mathspec._typesetting import FormatName
    from mathspec.program import Condition
    from mathspec.spec import Spec


DIMS: dict[str, Any] = {'period': {'dtype': 'int', 'ordered': True}, 'generator': {'dtype': 'str'}}
"""A unit stands in a period between its build year and its retirement, and
two families of rows read that test: the core's capacity and a ramp."""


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


STORAGE_ATOMS = raw_of("""
dimensions: { snapshot: { dtype: int, ordered: true }, storage: { ordered: true }, period: { dtype: int } }
mappings: { snapshot: { period: { dim: period } } }
parameters:
  cyclic: { dims: [storage], dtype: bool }
  committable: { dims: [storage], dtype: bool }
  kind: { dims: [storage], dtype: str, missing: absent }
  soc_initial: { dims: [storage] }
  capacity: { dims: [storage] }
  age: { dims: [storage], dtype: int }
variables: { soc: { dims: [snapshot, storage] } }
constraints: { balance: { dims: [snapshot, storage], expression: soc == 1 } }
""")
"""A storage model carrying one atom of every kind a `when` can be built from.
Every axis takes its coordinates from data, so nothing here sizes one."""


END = {'dim': 'bus', 'missing': 'absent'}
"""A line has a label at each end, or none, and each comparison on an end reads that one label."""


NETWORK: dict[str, Any] = {
    'dimensions': {'line': {}, 'bus': {}},
    'mappings': {'line': {'bus0': END, 'bus1': END}},
    'variables': {'flow': {'dims': ['line']}},
    'constraints': {'c': {'dims': ['line'], 'expression': 'flow >= 0'}},
}


THREE_ENDS: dict[str, Any] = varied(NETWORK, **{'mappings.line.bus2': END})
"""The same network with a third end, so two pairs of columns can share one."""


SOME_TECH = {'dim': 'tech', 'missing': 'absent'}
"""A unit reads `kind` at its technology, through `tech` or through `backup`, and a
technology reads it at its parent through `parent`, so one read can sit inside another.
`is_a` is one condition a case can test at a technology and read through a mapping."""


TECHNOLOGIES: dict[str, Any] = {
    'dimensions': {'unit': {}, 'tech': {}},
    'conditions': {'is_a': {'condition': "kind == 'a'"}},
    'mappings': {'unit': {'tech': SOME_TECH, 'backup': SOME_TECH}, 'tech': {'parent': SOME_TECH}},
    'parameters': {'kind': {'dims': ['tech'], 'dtype': 'str', 'missing': 'absent'}, 'cap': {'dims': ['unit']}},
    'variables': {'p': {'dims': ['unit']}},
    'constraints': {'c': {'dims': ['unit'], 'expression': 'p >= 0'}},
}


@pytest.fixture(scope='module')
def spec() -> Spec:
    return to_spec(STORAGE_ATOMS)


def refusals(spec: Spec, cases: dict[str, str]) -> list[str]:
    """Resolve each case's `when` against *spec*, then decide every pair."""
    namespace = Namespace(spec)
    return list(
        overlapping(
            {name: _mask(when, namespace, name) for name, when in cases.items()}, namespace.dtypes, namespace.defaults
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


ATOMS: tuple[str, ...] = (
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


GRID: dict[str, list[Any]] = {
    'capacity': [Special.NULL, -1e9, -5.0, -0.5, 0.0, 0.5, 9.5, 10.0, 10.5, 1e9],
    'cyclic': [Special.NULL, True, False],
    'kind': [Special.NULL, 'battery', 'h2', 'coal', 'nuclear'],
    'storage': [0, 1, 2],
}
"""Finer than the cells: two points inside bands the masks cannot tell
apart, absence, and labels no mask names."""


READINGS: dict[str, list[Any]] = {
    'capacity': [0.0, 7.0, 10.0, 1e9, 'absent', 'refused'],
    'cyclic': [True, False, 'absent', 'refused'],
}
"""What a missing row reads as, drawn per pair: one of these as a plain
`missing:`, up to two as a reading per label, or none, which has no
value. A value sits on a literal, between two, or past them. `absent`
has no value, and under `refused` the data has the row."""


def _drawn(rng: random.Random, values: list[Any]) -> Any:
    """A plain value, a reading per label, or `None` for no value."""
    form = rng.choice(['none', 'plain', 'by'])
    if form == 'plain':
        return rng.choice([v for v in values if not isinstance(v, str)])
    return tuple(rng.sample(values, rng.randint(1, 2))) if form == 'by' else None


def _no_row(default: Any) -> list[Any]:
    """The points where the parameter has no row: one per reading of a reading per label."""
    if not isinstance(default, tuple):
        return [Special.NULL]
    values = [r if isinstance(r, bool) else NoRow(r) for r in default if not isinstance(r, str)]
    return [Special.NULL] * ('absent' in default) + values


def _random_mask(rng: random.Random, atoms: list[Any], depth: int = 0) -> Any:
    if depth >= 2 or rng.random() < 0.45:
        atom = rng.choice(atoms)
        return Not(atom) if rng.random() < 0.25 else atom
    left = _random_mask(rng, atoms, depth + 1)
    right = _random_mask(rng, atoms, depth + 1)
    node = And(left, right) if rng.random() < 0.5 else Or(left, right)
    return Not(node) if rng.random() < 0.15 else node


MAPPING_ATOMS: tuple[str, ...] = (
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


JOINED_ATOMS: tuple[str, ...] = (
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


CASES: dict[str, str] = {'lossless': 'efficiency == 1', 'not_given': 'not efficiency'}


WEIGHTED_SUM = {'args': ['array', 'weights'], 'kwargs': ['over'], 'template': 'sum(array * weights, over=over)'}


def _resolved(text, ns):
    """*text* as its program tree, or as its two sides and the sense between them where it compares."""
    if any(op in text for op in ('<=', '>=', '==')):
        return comparison_of(text, ns, 'expression')
    return expression_of(text, ns, 'expression')


def _bodies(resolved):
    """*resolved* with every named expression's body standing bare where its name was."""
    if isinstance(resolved, ExpressionReference):
        return _bodies(resolved.body)
    if isinstance(resolved, tuple):
        return tuple(_bodies(part) for part in resolved)
    if is_dataclass(resolved) and not isinstance(resolved, type):
        return replace(resolved, **{f.name: _bodies(getattr(resolved, f.name)) for f in fields(resolved) if f.init})
    return resolved


GROUPED_MODEL = {
    'dimensions': {'generator': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
    'mappings': {'generator': {'bus': {'dim': 'bus'}}},
    'parameters': {'cap': {'dims': ['bus']}},
    'variables': {'p': {'dims': ['generator']}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
}


STORAGE = {
    'dimensions': {**BUS_DIMS, 'store': {'dtype': 'str'}},
    'mappings': {'store': {'bus': {'dim': 'bus'}}},
    'variables': {'store_p': {'dims': ['snapshot', 'store']}},
    'given': {'expressions': {'injection': {'dims': BUS_FRAME}}},
    'expressions': {
        'store_injection': {'expression': 'sum(store_p, over=store, by=store[bus])', 'adds_to': 'injection'}
    },
}
"""A store, added in a second merge."""


SLACKED = {
    'dimensions': BUS_DIMS,
    'variables': {'slack': {'dims': BUS_FRAME}},
    'expressions': {'injection': {'expression': 'slack', 'description': 'the slack, and what the components add'}},
    'constraints': {'balance': {'dims': BUS_FRAME, 'expression': 'injection == 0'}},
}
"""A network that defines the injection with a body of its own, its slack, and reads it."""


SLACK_TERM = {
    'dimensions': BUS_DIMS,
    'variables': {'slack': {'dims': BUS_FRAME}},
    'given': {'expressions': {'injection': {'dims': BUS_FRAME, 'description': INJECTION}}},
    'expressions': {'slack_injection': {'expression': 'slack', 'adds_to': 'injection'}},
    'constraints': {'balance': {'dims': BUS_FRAME, 'expression': 'injection == 0'}},
}
"""The same network with its slack written as a term of the injection it reads."""


CAPPED = {**FLEET, 'constraints': {'capped': {'dims': BUS_FRAME, 'expression': 'injection <= 10'}}}
"""A fleet that adds to the injection and caps it in its own math."""


def _demand(target: str = 'injection', body: object = '-load', dims: list[str] = BUS_FRAME) -> dict[str, object]:
    """A demand whose `demand_injection` is *body* and adds to *target*, reading `injection` over *dims*."""
    term = {**body, 'adds_to': target} if isinstance(body, dict) else {'expression': body, 'adds_to': target}
    return {
        **DEMAND,
        'given': {'expressions': {'injection': {'dims': dims}}},
        'expressions': {'demand_injection': term},
    }


DOUBLED = {**BALANCE, 'expressions': {'doubled': {'expression': 'injection * 2'}}}
"""A file that reads the injection and defines a name from it."""


FEEDBACK = {
    'dimensions': BUS_DIMS,
    'given': {'expressions': {'injection': {'dims': BUS_FRAME}, 'doubled': {'dims': BUS_FRAME}}},
    'expressions': {'feedback': {'expression': 'doubled', 'adds_to': 'injection'}},
}
"""A term that reads what the injection reads."""


def _adding(term: str, body: str, target: str, reads: str) -> dict[str, object]:
    """A file whose *term* is *body* and adds to *target*, reading *target* and *reads*."""
    return {
        'dimensions': BUS_DIMS,
        'given': {'expressions': {target: {'dims': BUS_FRAME}, reads: {'dims': BUS_FRAME}}},
        'expressions': {term: {'expression': body, 'adds_to': target}},
    }


def _read_beside(other: str) -> dict[str, Any]:
    """A case on `at(r, by=g[h])` beside a case on *other*, over `g`."""
    return {
        'expressions': {
            'pick': {
                'dims': ['g'],
                'cases': {
                    'mapped': {'when': 'at(r, by=g[h])', 'expression': '1'},
                    'other': {'when': other, 'expression': '2'},
                },
                'otherwise': '0',
            }
        },
        'constraints': {'cap': {'dims': ['g'], 'expression': 'p <= pick'}},
    }


def _chain(n: int, *, deepest_first: bool) -> dict[str, str]:
    """*n* named expressions, each reading the one before; the body of `e{n-1}` resolves `2n - 1` deep with every entry written in."""
    entries = {'e0': 'load'} | {f'e{i}': f'e{i - 1} + 1' for i in range(1, n)}
    return dict(reversed(list(entries.items()))) if deepest_first else entries


_NOT_ABOVE_NOR_BELOW = raw_of("""
expressions.level:
  dims: [g]
  cases: { low: { when: NOT c > -1, expression: 1 }, high: { when: NOT c < 1, expression: 2 } }
  otherwise: 0
""")
"""`c` reads a missing row by the label the mapping `h` gives its `g`."""


@pytest.fixture(scope='module')
def overlap(spec: Spec) -> str:
    """The one refusal a bool against a label draws, read once for every fragment asserted on it."""
    [refusal] = refusals(spec, {'cyclic': 'cyclic', 'battery': "kind == 'battery'"})
    return refusal


class TestContract:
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
    def test_a_named_condition_is_read_wherever_a_where_string_is(self, patch):
        spec = to_spec(varied(CORE, **patch))
        assert to_spec(spec.to_yaml()).program == spec.program, 'the file reads back to the same program'

    @pytest.mark.parametrize('fmt', sorted(FORMATS))
    def test_a_given_condition_prints_in_the_legend_and_no_line_of_its_own(self, fmt):
        assert 'a condition another file defines' in typeset(RAMPING, fmt)
        with pytest.raises(LanguageError, match=r"'stands' is a given condition, which prints no line of its own"):
            typeset_line(RAMPING, 'stands', fmt)

    def test_cases_at_both_ends_of_one_axis_are_not_told_apart(self, spec: Spec):
        [refusal] = refusals(spec, {'first': 'position(snapshot) == 0', 'last': 'position(snapshot) == -1'})
        assert 'cannot be told apart before the data arrives' in refusal
        assert 'Count from one end only' in refusal

    def test_a_comparison_of_real_expressions_keeps_the_plain_refusal(self, spec: Spec):
        [refusal] = refusals(spec, {'over': 'capacity > soc_initial', 'under': 'capacity <= soc_initial'})
        assert 'it compares expressions, whose values only the data decides' in refusal

    @pytest.mark.parametrize(
        ('cases', 'model'),
        [
            pytest.param({'kept': "line[bus0] != 'north'", 'left_out': 'not line[bus0]'}, NETWORK, id='a-label'),
            pytest.param({'kept': 'line[bus0] != line[bus1]', 'left_out': 'not line[bus0]'}, NETWORK, id='two-columns'),
            pytest.param(
                {'later': 'snapshot[period] != 2030', 'left_out': 'not snapshot[period]'},
                varied(STORAGE_ATOMS, **{'mappings.snapshot.period.missing': 'absent'}),
                id='a-number',
            ),
        ],
    )
    def test_a_comparison_and_the_missing_label_are_apart(self, cases: dict[str, str], model: dict[str, Any]):
        assert refusals(to_spec(model), cases) == [], 'no line both has a label and has none'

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
        """`at(<condition>, by=d[c])` reads one row of `d`, so two reads through one `by=` reach one label."""
        [refusal] = refusals(to_spec(TECHNOLOGIES), cases)
        assert witness in refusal

    @pytest.mark.parametrize(
        ('expressions', 'macros', 'call', 'expected'),
        [
            pytest.param(
                {'gen_cost': 'p * cost'},
                {},
                'sum(gen_cost, over=generator)',
                'sum(p * cost, over=generator)',
                id='a-named-expression-splices',
            ),
            pytest.param(
                {'gen_cost': 'p * cost', 'total_cost': 'sum(gen_cost, over=generator)'},
                {},
                'total_cost + 1',
                'sum(p * cost, over=generator) + 1',
                id='named-expressions-nest',
            ),
            pytest.param(
                {'total_gen': 'sum(p, over=generator)'},
                {},
                'total_gen == load',
                'sum(p, over=generator) == load',
                id='a-comparison-at-the-top',
            ),
            pytest.param(
                {},
                {'weighted_sum': WEIGHTED_SUM},
                'weighted_sum(p, cost, over=generator)',
                'sum(p * cost, over=generator)',
                id='a-macro-expands',
            ),
            pytest.param(
                {},
                {'double': {'args': ['load'], 'template': 'load + load'}},
                'double(p)',
                'p + p',
                id='a-formal-shadows-the-model-name-it-shares',
            ),
            pytest.param(
                {'gen_cost': 'p * cost'},
                {'twice': {'args': ['x'], 'template': 'x + x'}},
                'twice(gen_cost)',
                '(p * cost) + (p * cost)',
                id='a-macro-argument-may-be-a-named-expression',
            ),
            pytest.param(
                {},
                {
                    'total': {'args': ['x'], 'template': 'sum(x, over=generator)'},
                    'total_cost': {'template': 'total(p * cost)'},
                },
                'total_cost()',
                'sum(p * cost, over=generator)',
                id='a-macro-body-may-call-a-macro',
            ),
            pytest.param(
                {'sc': 'm(p)'},
                {'m': {'args': ['sc'], 'template': 'sc + 1'}},
                'sc',
                'p + 1',
                id='a-formal-shadows-a-named-expression-so-it-is-not-a-cycle',
            ),
            pytest.param(
                {},
                {'tot': {'args': ['x'], 'kwargs': ['d'], 'template': 'sum(x, over=[d, snapshot])'}},
                'tot(p, d=generator)',
                'sum(p, over=[generator, snapshot])',
                id='a-formal-inside-a-list-takes-the-name-bound-to-it',
            ),
            pytest.param(
                {},
                {'tot': {'args': ['x'], 'kwargs': ['d'], 'template': 'sum(x, over=[d])'}},
                'tot(p, d=[snapshot, generator])',
                'sum(p, over=[snapshot, generator])',
                id='a-list-bound-to-a-formal-inside-a-list-is-spliced-in',
            ),
            pytest.param(
                {f'e{i}': f'e{i + 1} + 1' for i in range(80)} | {'e80': 'p'},
                {},
                'e0',
                ' + '.join(['p', *['1'] * 80]),
                id='a-long-acyclic-chain-expands',
            ),
        ],
    )
    def test_a_call_expands_to_core_ast(self, expressions, macros, call, expected):
        ns = Namespace(spec_of(DISPATCH_MODEL, expressions=expressions, macros=macros))
        assert _bodies(_resolved(call, ns)) == _resolved(expected, ns)

    @pytest.mark.parametrize(
        ('call', 'match'),
        [
            pytest.param(
                'tot(p, d=1)',
                r"macro 'tot' writes its formal 'd' in the list \[d, snapshot\], and the call binds it to 1",
                id='a-number',
            ),
            pytest.param('tot(p, d=snapshot)', "names 'snapshot' twice", id='a-name-the-list-already-holds'),
        ],
    )
    def test_a_formal_inside_a_list_binds_a_name_or_a_list_of_names(self, call, match):
        macros = {'tot': {'args': ['x'], 'kwargs': ['d'], 'template': 'sum(x, over=[d, snapshot])'}}
        with pytest.raises(LanguageError, match=match):
            expression_of(call, Namespace(spec_of(DISPATCH_MODEL, macros=macros)), 'expression')

    def test_merge_adds_the_terms_by_name_in_the_order_given_and_keeps_them(self):
        composed = merge([FLEET, DEMAND, BALANCE])
        assert composed.expressions['injection'].expression == 'generator_injection + demand_injection'
        assert composed.expressions['demand_injection'].expression == '-load', 'each term stays a named expression'
        assert composed.expressions['demand_injection'].adds_to is None, 'the body now says what the term adds to'
        assert composed.program.expressions['generator_injection'].description == 'what the generators put in'
        assert not composed.given, 'every reading is folded into the definition, so the spec is fully defined'

    def test_a_step_where_no_other_file_reads_the_sum_is_refused(self):
        with pytest.raises(LanguageError, match=r"add a term to 'injection', and no other fragment reads it"):
            merge([merge([FLEET, DEMAND]), BALANCE])

    def test_a_file_adds_its_own_part_as_a_term_of_what_it_reads(self):
        composed = merge([SLACK_TERM, FLEET, DEMAND])
        assert (
            composed.expressions['injection'].expression == 'slack_injection + generator_injection + demand_injection'
        )
        assert composed.expressions['injection'].description == INJECTION

    def test_a_cased_term_is_added_like_any_other(self):
        cased = _demand(
            body={'dims': BUS_FRAME, 'cases': {'peak': {'when': 'load > 5', 'expression': '-load'}}, 'otherwise': '0'}
        )
        composed = merge([BALANCE, cased, FLEET])
        assert composed.expressions['injection'].expression == 'demand_injection + generator_injection'
        assert composed.program.expressions['demand_injection'].in_math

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

    def test_a_when_of_true_is_not_a_fallback(self, spec: Spec):
        cases = {'first': 'position(snapshot) == 0', 'everything': 'True'}
        assert refusals(spec, cases), 'a case whose `when` is True claims every coordinate'

    @pytest.mark.parametrize(
        ('call', 'match'),
        [
            pytest.param('ws(p, over=generator)', 'expects 2 positional', id='too-few-positionals'),
            pytest.param('ws(p, cost)', 'keyword argument', id='a-missing-keyword'),
        ],
    )
    def test_a_macro_called_with_the_wrong_number_of_arguments_is_refused(self, call, match):
        with pytest.raises(LanguageError, match=match):
            expression_of(call, Namespace(spec_of(DISPATCH_MODEL, macros={'ws': WEIGHTED_SUM})), 'expression')

    def test_two_cases_may_not_claim_one_coordinate(self):
        cases = {
            'gas': {'when': "generator == 'gas'", 'expression': 'p_max'},
            'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max * 2'},
        }
        with pytest.raises(SchemaError, match="cases 'gas' and 'opening' both claim the value where"):
            to_spec(cased(cases))

    @pytest.mark.parametrize(
        'cases',
        [
            pytest.param(
                {'a': "at(kind == 'a', by=unit[tech])", 'b': "at(kind == 'b', by=unit[tech])"},
                id='two-labels-through-one-row',
            ),
            pytest.param(
                {'a': "at(kind == 'a', by=unit[tech])", 'rest': "not at(kind == 'a', by=unit[tech])"},
                id='a-read-and-its-negation',
            ),
            pytest.param(
                {'a': "at(kind == 'a', by=unit[tech])", 'left_out': 'not unit[tech]'},
                id='a-read-and-the-missing-label',
            ),
            pytest.param(
                {'a': "at(kind == 'a', by=unit[tech]) and cap > 1", 'b': "at(kind == 'b', by=unit[tech])"},
                id='a-read-beside-an-atom-of-the-unit',
            ),
            pytest.param(
                {
                    'a': "at(at(kind == 'a', by=tech[parent]), by=unit[tech])",
                    'b': "at(at(kind == 'b', by=tech[parent]), by=unit[tech])",
                },
                id='one-read-inside-another-on-both-sides',
            ),
        ],
    )
    def test_reads_through_one_row_are_told_apart_by_what_they_read(self, cases: dict[str, str]):
        """A unit's technology has one kind, so the two cases claim no unit together."""
        assert refusals(to_spec(TECHNOLOGIES), cases) == [], 'one row of unit[tech] reaches one kind'

    def test_a_pair_that_cannot_be_decided_is_refused_as_an_overlap_is(self):
        """`snapshot` declares no `values:`, so 0 and -1 are one row on a one-member axis."""
        cases = {
            'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max'},
            'closing': {'when': 'position(snapshot) == -1', 'expression': 'p_max * 2'},
        }
        with pytest.raises(SchemaError, match='cannot be told apart before the data arrives'):
            to_spec(cased(cases))

    def test_an_unknown_name_in_a_case_is_a_load_error(self):
        with pytest.raises(SchemaError, match="case 'opening'"):
            to_spec(cased({'opening': {'when': 'position(snapshot) == 0', 'expression': 'nonexistent'}}))

    def test_a_case_may_not_compare(self):
        cases = {'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max >= 0'}}
        with pytest.raises(SchemaError, match='the expression holds a comparison operator'):
            to_spec(cased(cases))

    @pytest.mark.parametrize(
        'fragment',
        [
            pytest.param("cases 'cyclic' and 'battery' both claim the value where", id='both-cases'),
            pytest.param('cyclic is true', id='a-witness'),
            pytest.param('Narrow one of the two `when:` strings by the negation of the other', id='the-rewrite'),
        ],
    )
    def test_an_overlap_names_both_cases_a_witness_and_the_rewrite(self, overlap: str, fragment: str):
        assert fragment in overlap

    def test_the_fallback_is_written_as_the_bare_value(self):
        """`otherwise:` carries nothing but its value, so a mapping around it would be ceremony."""
        written = to_spec(cased()).to_dict()['expressions']['headroom']
        assert written['cases'] == {'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max'}}, (
            'a case goes back out as the mapping it came in as'
        )
        assert written['otherwise'] == '0'

    def test_a_case_may_name_another_expression(self):
        model = cased({'opening': {'when': 'position(snapshot) == 0', 'expression': 'spare'}})
        model['expressions']['spare'] = 'p_max * 2'
        model['constraints'] = {'cap': {'dims': ['snapshot', 'generator'], 'expression': 'p <= headroom'}}
        to_spec(model)

    @pytest.mark.parametrize(
        'cases',
        [
            pytest.param({'boundary': 'position(snapshot) == 0'}, id='boundary'),
            pytest.param({'modular': 'cyclic'}, id='modular'),
            pytest.param(
                {'always_on': 'not committable', 'boundary': 'committable and position(snapshot) == 0'}, id='always_on'
            ),
        ],
    )
    def test_the_ramp_regimes_from_the_issue(self, spec: Spec, cases: dict[str, str]):
        """The three quantities #2 factors a PyPSA ramp limit into, less each one's `otherwise`."""
        assert refusals(spec, cases) == [], f'{cases} claims no coordinate twice'


class TestRefusals:
    def test_cases_split_by_a_named_condition_are_proved_apart_through_its_condition(self):
        case = {
            'dims': ['g'],
            'cases': {'on': {'when': 'a', 'expression': 1}, 'off': {'when': 'flag', 'expression': 2}},
            'otherwise': 0,
        }
        with pytest.raises(LanguageError, match=r"cases 'off' and 'on' both claim the value where flag is true"):
            to_spec(varied(SMALL_MODEL, **{'conditions.a': 'flag', 'expressions.e': case}))
        apart = varied(case, **{'cases.off.when': 'NOT a'})
        assert to_spec(varied(SMALL_MODEL, **{'conditions.a': 'flag', 'expressions.e': apart}))

    @pytest.mark.parametrize(
        ('reader', 'says'),
        [
            pytest.param(
                varied(
                    RAMPING, **{'given.conditions.stands.dims': ['generator'], 'constraints.ramp_up.where': 'stands'}
                ),
                "reads the given condition 'stands'",
                id='a-reader-that-states-less-than-the-frame',
            ),
            pytest.param(
                varied(
                    RAMPING, **{'given.conditions': {}, 'given.parameters.stands': {'dims': FRAME, 'dtype': 'bool'}}
                ),
                "reads 'stands' as a given parameter, where '#1' introduces it under 'conditions:'",
                id='a-mask-read-as-a-parameter',
            ),
        ],
    )
    def test_a_reading_the_definer_does_not_answer_is_refused(self, reader, says):
        with pytest.raises(LanguageError) as raised:
            merge([CORE, reader])
        assert says in str(raised.value)

    def test_a_reader_that_states_a_frame_wider_than_the_named_condition_s_is_refused(self):
        definer = varied(CORE, **{'conditions.stands': 'lifetime > 0'})
        reader = varied(RAMPING, **{'constraints.ramp_up.where': 'stands'})
        with pytest.raises(LanguageError) as raised:
            merge([definer, reader])
        assert "reads the given condition 'stands' as {'dims': ['generator', 'period']}" in str(raised.value), (
            'the refusal names the frame the reader states'
        )
        assert "introduces it over ['generator']" in str(raised.value), "and the frame the definer's condition reads"

    def test_two_fragments_that_define_one_named_condition_collide(self):
        other = {'dimensions': DIMS, 'parameters': {'retired': {'dims': ['generator'], 'dtype': 'bool'}}}
        with pytest.raises(LanguageError, match=r"fragments '#1' and '#2' both declare the condition 'stands'"):
            merge([CORE, {**other, 'conditions': {'stands': 'NOT retired'}}])

    def test_every_overlapping_pair_is_named(self, spec: Spec):
        cases = {'a': 'cyclic', 'b': 'committable', 'c': "kind == 'battery'"}
        assert len(refusals(spec, cases)) == 3, 'each of the three pairs overlaps'

    def test_defined_is_not_non_zero(self, spec: Spec):
        [refusal] = refusals(spec, {'has_initial': 'soc_initial', 'zero': 'soc_initial == 0'})
        assert 'soc_initial is 0.0' in refusal

    def test_a_literal_written_first_is_named_as_the_order_it_is(self, spec: Spec):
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
        [refusal] = refusals(spec, {'one': when, 'two': 'cyclic'})
        assert rewrite in refusal

    def test_a_bool_compared_to_a_number(self, spec: Spec):
        [refusal] = refusals(spec, {'on': 'cyclic == 1', 'off': 'not cyclic'})
        assert 'Write the bare name, or `not cyclic`' in refusal

    def test_a_missing_row_compares_as_the_value_it_reads_as(self):
        spec = to_spec(varied(STORAGE_ATOMS, **{'parameters.efficiency': {'dims': ['storage'], 'missing': 1}}))
        [refusal] = refusals(spec, CASES)
        assert 'efficiency has no row' in refusal, 'the witness is the missing row'
        assert 'absent' not in refusal, 'the witness does not use the name of a reading for a missing row'

    @pytest.mark.parametrize(
        'cases',
        [
            pytest.param(
                {'same': 'not line[bus0] == line[bus1]', 'different': 'not line[bus0] != line[bus1]'}, id='two-columns'
            ),
            pytest.param(
                {'north': "not line[bus0] == 'north'", 'elsewhere': "not line[bus0] != 'north'"},
                id='a-column-and-a-label',
            ),
        ],
    )
    def test_the_negations_of_two_cases_that_cover_every_label_both_claim_a_missing_label(self, cases: dict[str, str]):
        [refusal] = refusals(to_spec(NETWORK), cases)
        assert 'has no label' in refusal, 'the witness is a missing label'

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
        [refusal] = refusals(to_spec(NETWORK), cases)
        assert witness in refusal

    def test_two_pairs_that_share_a_column_both_claim_a_line(self):
        """Each pair of columns is its own fact: a line can have `bus0 == bus1` and `bus0 != bus2` at once."""
        [refusal] = refusals(to_spec(THREE_ENDS), {'a': 'line[bus0] == line[bus1]', 'b': 'line[bus0] != line[bus2]'})
        assert 'line[bus0] vs line[bus1] is equal' in refusal, 'the witness names the columns of each pair'
        assert 'line[bus0] vs line[bus2] is different' in refusal, 'the witness names the columns of each pair'

    @pytest.mark.parametrize(
        ('expressions', 'macros', 'chain'),
        [
            pytest.param({'a': 'b + 1', 'b': 'a + 1'}, {}, 'a -> b -> a', id='through-an-entry'),
            pytest.param(
                {'a': 'm(load)'}, {'m': {'args': ['x'], 'template': 'x + a'}}, 'a -> m -> a', id='through-a-macro'
            ),
            pytest.param(
                {'a': 'b + 1', 'b': 'm(1)'},
                {'m': {'args': ['x'], 'template': 'x + a'}},
                'a -> b -> m -> a',
                id='through-an-entry-and-a-macro',
            ),
            pytest.param(
                {
                    'a': {'dims': ['snapshot'], 'cases': {'x': {'when': 'b > 0', 'expression': '1'}}, 'otherwise': '2'},
                    'b': 'a + 1',
                },
                {},
                'a -> b -> a',
                id='through-the-when-of-a-case',
            ),
        ],
    )
    def test_a_cycle_is_reported_with_the_chain_that_closes_it(self, expressions, macros, chain):
        with pytest.raises(
            LanguageError, match=rf'circular expression reference: {chain}\. Remove one reference\.$'
        ) as exc:
            spec_of(DISPATCH_MODEL, expressions=expressions, macros=macros)
        assert str(exc.value).count('circular') == 1, 'the cycle is reported once, where it closes'

    def test_a_refusal_names_its_context_once(self):
        with pytest.raises(LanguageError) as exc:
            spec_of(DISPATCH_MODEL, expressions={'a': 'a + 1'})
        assert str(exc.value).count("Named expression 'a'") == 1, 'the context is prefixed once, not once per pass'

    def test_a_use_of_a_refused_named_expression_names_it_rather_than_repeating_its_fault(self):
        with pytest.raises(LanguageError) as exc:
            spec_of(DISPATCH_MODEL, expressions={'a': 'b + 1', 'b': 'nope'})
        message = str(exc.value)
        assert message.count("'nope' not found") == 1, 'the fault is the entry that holds it'
        assert "Named expression 'a': named expression 'b' does not load" in message

    @pytest.mark.parametrize(
        ('spec', 'message'),
        [
            pytest.param(
                _demand(dims=['bus']),
                r"Named expression 'demand_injection': it adds to 'injection' over \['snapshot'\], which the given "
                r"entry's dims \['bus'\] do not name",
                id='a-term-wider-than-the-entry',
            ),
            pytest.param(
                _demand(body='injection - load'),
                r"Named expression 'demand_injection': it reads 'injection', the sum it adds to",
                id='a-term-reading-the-sum',
            ),
            pytest.param(
                _demand(target='injecton'),
                r"it adds to 'injecton', which this file does not read under 'given: expressions:'.*"
                r"Did you mean 'injection'\?",
                id='a-mistyped-target',
            ),
            pytest.param(
                {
                    **DEMAND,
                    'given': {'expressions': {'injection': {'dims': BUS_FRAME}, 'withdrawal': {'dims': BUS_FRAME}}},
                    'expressions': {
                        'demand_injection': {'expression': 'withdrawal - load', 'adds_to': 'injection'},
                        'demand_withdrawal': {'expression': 'injection + load', 'adds_to': 'withdrawal'},
                    },
                },
                r"Named expression 'demand_injection': it reads 'injection', the sum it adds to, through 'withdrawal'",
                id='two-terms-reading-each-other-s-sum',
            ),
            pytest.param(
                {
                    **_demand(target='total'),
                    'expressions': {**_demand(target='total')['expressions'], 'total': '-load'},
                },
                r"it adds to 'total', which this file defines\. Write the term into the body of 'total'",
                id='a-target-this-file-defines',
            ),
            pytest.param(
                {
                    **FLEET,
                    'expressions': {
                        'generator_injection': {
                            'expression': 'sum(gen_p * gen_p * gen_p, over=generator)',
                            'adds_to': 'injection',
                        }
                    },
                },
                r"'generator_injection'.*degree",
                id='a-term-of-degree-three',
            ),
            pytest.param(
                {**DEMAND, 'expressions': {**DEMAND['expressions'], 'injection': '0'}},
                r"Given expression 'injection' collides with the named expression",
                id='a-reading-beside-a-definition',
            ),
        ],
    )
    def test_what_a_term_may_not_be_is_refused_at_load(self, spec, message):
        with pytest.raises(LanguageError, match=message):
            to_spec(spec)

    def test_a_term_on_a_cased_definition_is_refused(self):
        cased = {
            **SLACKED,
            'parameters': {'on': {'dims': BUS_FRAME, 'dtype': 'bool'}},
            'expressions': {
                'injection': {
                    'dims': BUS_FRAME,
                    'cases': {'on': {'when': 'on', 'expression': 'slack'}},
                    'otherwise': '0',
                }
            },
        }
        with pytest.raises(
            LanguageError,
            match=r"fragment '#1' defines 'injection' as `cases:`, and fragment '#2' adds a term to it\. "
            r".*Declare the cased body as an expression of its own, and define 'injection' as that name\.",
        ):
            merge([cased, STORAGE])

    def test_a_reader_that_states_less_than_the_definer_is_refused(self):
        narrow = {
            **DEMAND,
            'parameters': {'load': {'dims': ['bus']}},
            'given': {'expressions': {'injection': {'dims': ['bus']}}},
        }
        with pytest.raises(
            LanguageError, match=r"fragment '#2' reads the given expression 'injection'.*over \['bus', 'snapshot'\]"
        ):
            merge([SLACKED, narrow])

    @pytest.mark.parametrize(
        ('fragments', 'message'),
        [
            pytest.param(
                [DOUBLED, FEEDBACK],
                r"fragment '#2' adds 'feedback' to 'injection', and 'feedback' reads 'injection' back through "
                r"'doubled' of '#1', so the sum would define itself\. .*define 'doubled' without 'injection'\.",
                id='through-a-definition',
            ),
            pytest.param(
                [
                    BALANCE,
                    _adding('outflow', 'withdrawal', 'injection', 'withdrawal'),
                    _adding('inflow', 'injection', 'withdrawal', 'injection'),
                ],
                r"fragment '#2' adds 'outflow' to 'injection', and 'outflow' reads 'injection' back through "
                r"the sum 'withdrawal', 'inflow' of '#3'",
                id='through-another-sum',
            ),
        ],
    )
    def test_a_term_that_reads_its_sum_through_another_fragment_is_refused(self, fragments, message):
        with pytest.raises(LanguageError, match=message):
            merge(fragments)

    @pytest.mark.parametrize(
        ('fragments', 'message'),
        [
            pytest.param(
                [FLEET, DEMAND],
                r"fragments '#1' and '#2' add a term to 'injection', and no other fragment reads it\. .*"
                r"or fix the spelling under 'given:'\.$",
                id='terms-and-nothing-else-with-no-near-miss',
            ),
            pytest.param(
                [
                    BALANCE,
                    {
                        **FLEET,
                        'given': {'expressions': {'injecton': {'dims': BUS_FRAME}}},
                        'expressions': {
                            'generator_injection': {
                                **FLEET['expressions']['generator_injection'],
                                'adds_to': 'injecton',
                            }
                        },
                    },
                ],
                r"fragment '#2' adds a term to 'injecton', and no other fragment reads it.*Did you mean 'injection'\?",
                id='a-misspelt-given-entry',
            ),
            pytest.param(
                [
                    BALANCE,
                    {
                        **FLEET,
                        'given': {'expressions': {'injecton': {'dims': BUS_FRAME}}},
                        'expressions': {
                            'generator_injection': {
                                **FLEET['expressions']['generator_injection'],
                                'adds_to': 'injecton',
                            },
                            'twice': 'injecton * 2',
                        },
                    },
                ],
                r"fragment '#2' adds a term to 'injecton', and no other fragment reads it.*Did you mean 'injection'\?",
                id='a-misspelt-given-entry-the-same-file-reports',
            ),
            pytest.param(
                [
                    BALANCE,
                    {
                        **CAPPED,
                        'given': {'expressions': {'injecton': {'dims': BUS_FRAME}}},
                        'expressions': {
                            'generator_injection': {
                                **FLEET['expressions']['generator_injection'],
                                'adds_to': 'injecton',
                            }
                        },
                        'constraints': {'capped': {'dims': BUS_FRAME, 'expression': 'injecton <= 10'}},
                    },
                ],
                r"fragment '#2' adds a term to 'injecton', and no other fragment reads it.*Did you mean 'injection'\?",
                id='a-misspelt-given-entry-the-same-file-caps',
            ),
        ],
    )
    def test_terms_only_their_own_files_read_are_refused(self, fragments, message):
        with pytest.raises(LanguageError, match=message):
            merge(fragments)

    def test_a_sum_a_sibling_declares_as_another_kind_names_that_kind(self):
        network = {
            'dimensions': BUS_DIMS,
            'variables': {'injection': {'dims': BUS_FRAME}},
            'constraints': {'balance': {'dims': BUS_FRAME, 'expression': 'injection == 0'}},
        }
        with pytest.raises(
            LanguageError,
            match=r"fragment '#1' declares 'injection' as a variable, and fragment '#2' adds a term to it\. "
            r'Give the sum a name of its own',
        ):
            merge([network, DEMAND])

    def test_a_composed_sum_is_indexed_only_over_dims_a_term_is_indexed_over(self):
        fixed = {
            'dimensions': BUS_DIMS,
            'variables': {'fixed_injection': {'dims': ['bus']}},
            'given': {'expressions': {'injection': {'dims': BUS_FRAME}}},
            'expressions': {'fixed': {'expression': 'fixed_injection', 'adds_to': 'injection'}},
        }
        with pytest.raises(DimensionError, match=r"Constraint 'balance': the expression does not carry \['snapshot'\]"):
            merge([BALANCE, fixed])

    def test_two_definitions_collide_and_the_message_names_adds_to(self):
        other = {
            'dimensions': BUS_DIMS,
            'variables': {'other_slack': {'dims': BUS_FRAME}},
            'expressions': {'injection': 'other_slack'},
            'constraints': {'other_balance': {'dims': BUS_FRAME, 'expression': 'injection == 0'}},
        }
        with pytest.raises(LanguageError) as raised:
            merge([SLACKED, other])
        message = str(raised.value)
        assert "both declare the expression 'injection'" in message
        assert "At most one fragment defines a sum: the others read it under 'given: expressions:'" in message

    def test_two_terms_of_one_name_collide(self):
        copy = {**FLEET, 'expressions': {'demand_injection': FLEET['expressions']['generator_injection']}}
        with pytest.raises(
            LanguageError,
            match=r"both declare the expression 'demand_injection', which a fragment adds to 'injection' as a term\. "
            r"Give each fragment's term a name of its own",
        ):
            merge([BALANCE, DEMAND, copy])

    def test_two_readers_that_disagree_about_the_frame_are_refused(self):
        narrow = {**BALANCE, 'given': {'expressions': {'injection': {'dims': ['bus']}}}}
        narrow = {**narrow, 'constraints': {'balance': {'dims': ['bus'], 'expression': 'injection == 0'}}}
        with pytest.raises(LanguageError, match=r"say different things about the given expression 'injection'"):
            merge([narrow, FLEET])

    @pytest.mark.parametrize('spec', [BALANCE, FLEET], ids=['a-reader', 'a-contributor'])
    def test_a_given_expression_prints_no_line_of_its_own(self, spec):
        with pytest.raises(LanguageError, match=r"'injection' is a given expression, which prints no line of its own"):
            typeset_line(spec, 'injection', 'latex')

    @pytest.mark.parametrize('deepest_first', [True, False], ids=['declared-deepest-first', 'declared-deepest-last'])
    def test_a_chain_of_named_expressions_is_held_to_the_resolved_depth_and_costs_no_stack(self, deepest_first):
        chain = _chain(150, deepest_first=deepest_first)
        constraint = {'dims': ['snapshot'], 'expression': 'sum(p, over=generator) <= e149'}
        spec = to_spec(varied(DISPATCH_MODEL, expressions=chain, **{'constraints.c': constraint}))
        to_markdown(spec.program and spec)

        with pytest.raises(
            LanguageError, match='nests 301 levels deep, with its named expressions written in'
        ) as caught:
            to_spec(varied(DISPATCH_MODEL, expressions=_chain(151, deepest_first=deepest_first)))
        assert 'the limit is 300' in str(caught.value)
        assert "Named expression 'e150'" in str(caught.value), 'refused at the first entry past the depth, by name'

        with pytest.raises(LanguageError, match='the limit is 300'):
            to_spec(varied(DISPATCH_MODEL, expressions=_chain(400, deepest_first=deepest_first)))

    @pytest.mark.parametrize(
        ('fill', 'otherwise'), [pytest.param({'x': 0}, 1, id='per-label'), pytest.param(None, 0, id='plain')]
    )
    def test_cases_over_the_budget_without_the_readings_get_the_plain_message(self, fill, otherwise):
        names = ['q0', 'q1', 'q2', 'q3']
        when = ' and '.join(f'{n} != {v}' for n in names for v in range(5))
        cases = {
            'a': {'when': f'{when} and cap > 0.5', 'expression': 1},
            'b': {'when': f'{when} and cap < 0.5', 'expression': 2},
        }
        missing = otherwise if fill is None else {'by': 'tech[kind]', 'fill': fill, 'otherwise': otherwise}
        message = refusal_of(
            UP,
            **{
                'parameters': {**{n: {'dims': ['tech']} for n in names}, 'cap': {'dims': ['tech'], 'missing': missing}},
                'expressions.e': {'dims': ['tech'], 'cases': cases, 'otherwise': 0},
            },
        )
        assert f'exceeds the budget of {CELL_BUDGET}. Split this into fewer, wider cases' in message, (
            'the plain message'
        )

    def test_cases_that_an_absent_reading_lets_both_claim_are_refused(self):
        missing = {'by': 'g[h]', 'fill': {'north': 0, 'south': 'absent'}, 'otherwise': 1}
        message = refusal_of(**H_LABELS, **_NOT_ABOVE_NOR_BELOW, **{'parameters.c.missing': missing})
        assert "cases 'high' and 'low' both claim the value where c has no row" in message

    def test_a_magnitude_still_admits_one(self, spec: Spec):
        """The mirror: `capacity` is a float, so 0.5 is a coordinate it can take."""
        cases = {'small': 'capacity < 1', 'large': 'capacity > 0'}
        assert refusals(spec, cases), 'a float between the two bands is claimed by both'

    def test_a_pair_with_more_regions_than_the_budget(self):
        """Cells multiply across subjects, and a pair wide enough to blow the budget is several expressions wearing one name."""
        bands = ' or '.join(f'p{axis} == {value}' for axis in range(4) for value in range(8))
        model = {
            'dimensions': {'generator': {}},
            'parameters': {f'p{axis}': {'dims': ['generator']} for axis in range(4)},
            'variables': {'x': {'dims': ['generator']}},
            'constraints': {'c': {'dims': ['generator'], 'expression': 'x >= 0'}},
        }
        [refusal] = refusals(to_spec(model), {'wide': bands, 'rest': 'not (' + bands + ')'})
        assert f'exceeds the budget of {CELL_BUDGET}' in refusal

    @pytest.mark.parametrize('reading', ['refused', 'absent'])
    def test_under_a_reading_a_missing_row_compares_false(self, reading: str):
        spec = to_spec(varied(STORAGE_ATOMS, **{'parameters.efficiency': {'dims': ['storage'], 'missing': reading}}))
        assert refusals(spec, CASES) == [], 'a missing row with no value is in neither case'

    @pytest.mark.parametrize(
        'swapped',
        [
            pytest.param('line[bus1] != line[bus0]', id='the-columns-swapped'),
            pytest.param('not line[bus1] == line[bus0]', id='the-columns-swapped-and-negated'),
        ],
    )
    def test_one_pair_written_either_way_round_is_one_fact(self, swapped: str):
        """`line[bus1] != line[bus0]` is the negation of `line[bus0] == line[bus1]`, so the two are apart."""
        assert refusals(to_spec(THREE_ENDS), {'same': 'line[bus0] == line[bus1]', 'other': swapped}) == [], (
            'a line has its two columns equal or different, not both'
        )

    def test_an_unknown_operator_names_no_construct_the_language_lacks(self):
        """The refusal told the author to "use a declared escape", and the schema has no `escape:` key."""
        with pytest.raises(LanguageError) as exc:
            spec_of(
                DISPATCH_MODEL, constraints={'c': {'dims': ['snapshot'], 'expression': 'my_python_helper(p) <= load'}}
            )
        assert 'escape' not in str(exc.value), 'the message points at a key the closed schema refuses'


class TestEdgeCases:
    def test_a_named_condition_stands_where_its_name_is_written_with_its_condition_under_it(self):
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

    def test_a_fragment_reads_another_file_s_named_condition_as_boolean_data(self):
        """#803's ramp read `active == 1` under `given: expressions:`, which a where may not read."""
        program = to_spec(RAMPING).program
        where = program.constraints['ramp_up'].where
        assert where is not None and ParameterDefined('stands', ('generator', 'period')) in where.atoms, (
            'alone, the reading is data the host provides'
        )
        assert sorted(program.given.conditions) == ['stands']

    def test_check_notes_the_named_condition_a_fragment_reads(self):
        notes = {(note.kind, note.subject): note.text for note in advice(RAMPING)}
        assert "condition 'stands' is read here and declared elsewhere" in notes[('given', 'stands')]

    def test_merging_a_condition_into_its_reader_changes_neither_file(self):
        before = copy.deepcopy((CORE, RAMPING))
        merge([CORE, RAMPING])
        assert before == (CORE, RAMPING), 'a composed spec is a new spec, and the definer and the reader are untouched'

    @pytest.mark.parametrize('seed', [1, 7])
    def test_a_pair_proved_apart_stays_apart_on_a_finer_grid(self, spec: Spec, seed: int):
        namespace = Namespace(spec)
        atoms = [_mask(text, namespace, 'a probe') for text in ATOMS]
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
            first, second = _random_mask(rng, atoms), _random_mask(rng, atoms)
            drawn = {name: _drawn(rng, values) for name, values in READINGS.items()}
            defaults = {name: value for name, value in drawn.items() if value is not None}
            if list(overlapping({'a': first, 'b': second}, dtypes, defaults)):
                continue
            proved += 1
            cells = _Grid.of([Mask(first), Mask(second)], dtypes, defaults)
            points = {
                name: [v for v in values if v is not Special.NULL] + _no_row(defaults.get(name))
                if name in READINGS
                else values
                for name, values in GRID.items()
            }
            for combination in itertools.product(*points.values()):
                point = {subjects[name]: value for name, value in zip(points, combination, strict=True)}
                both = _evaluate(first, point, cells) and _evaluate(second, point, cells)
                assert not both, f'both cases claim {point} under {defaults} — the cells hid a witness'
        assert proved > 150, f'only {proved} pairs proved apart; the fuzz is not exercising the check'

    @pytest.mark.parametrize('seed', [1, 7])
    def test_mappings_proved_apart_stay_apart_on_every_row(self, seed: int):
        namespace = Namespace(to_spec(THREE_ENDS))
        atoms = [_mask(text, namespace, 'a probe') for text in MAPPING_ATOMS]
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
            first, second = _random_mask(rng, atoms), _random_mask(rng, atoms)
            if list(overlapping({'a': first, 'b': second}, namespace.dtypes, namespace.defaults)):
                continue
            proved += 1
            cells = _Grid.of([Mask(first), Mask(second)], namespace.dtypes, namespace.defaults)
            for point in grid:
                both = _evaluate(first, point, cells) and _evaluate(second, point, cells)
                assert not both, f'both cases claim {point} — the cells hid a witness'
        assert proved > 150, f'only {proved} pairs proved apart; the fuzz is not exercising the check'

    @pytest.mark.parametrize('seed', [1, 7])
    def test_a_read_through_a_mapping_proved_apart_stays_apart_in_every_fleet(self, seed: int):
        namespace = Namespace(to_spec(TECHNOLOGIES))
        atoms = [_mask(text, namespace, 'a probe') for text in JOINED_ATOMS]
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
            first, second = _random_mask(rng, atoms), _random_mask(rng, atoms)
            if list(overlapping({'a': first, 'b': second}, namespace.dtypes, namespace.defaults)):
                continue
            proved += 1
            both = claimed(first) & claimed(second)
            assert not both, f'both cases claim {fleets[both.bit_length() - 1]}'
        assert proved > 150, f'only {proved} pairs proved apart; the fuzz is not exercising the check'

    def test_the_one_line_form_writes_back_as_written(self):
        spec = to_spec(varied(CORE, **{'conditions.stands': STANDS}))
        assert spec.to_dict()['conditions'] == {'stands': STANDS}, 'a mask with no words is one where string'

    def test_a_named_expression_arrives_under_the_node_carrying_its_name(self):
        ns = Namespace(spec_of(DISPATCH_MODEL, expressions={'gen_cost': 'p * cost'}))
        resolved = expression_of('sum(gen_cost, over=generator)', ns, 'e')
        frame = ('generator', 'snapshot')
        body = Multiply(VariableReference('p', dims=frame), ParameterReference('cost', dims=('generator',)), dims=frame)
        assert resolved == Sum(
            ExpressionReference('gen_cost', body, dims=frame), (Axis('generator'),), dims=('snapshot',)
        ), 'the body is inlined resolved and the name kept, for the typesetter to define it once'
        assert isinstance(resolved, Sum)
        assert resolved.operand is expression_of('gen_cost', ns, 'another use'), 'every use reads the one node'

    @pytest.mark.parametrize(
        'patch',
        [
            pytest.param(
                {
                    'macros': {'pick': {'args': ['d'], 'template': 'd'}},
                    'objective': {'expression': 'sum(p, over=pick(g))'},
                },
                id='a-dimension',
            ),
            pytest.param(
                {
                    'macros': {'one': {'args': [], 'template': '1'}},
                    'constraints': {
                        'cap': {'dims': ['g'], 'expression': "shift(p, along=g, offset=-one(), edge='wrap') <= c"}
                    },
                },
                id='a-signed-offset',
            ),
            pytest.param(
                {
                    'macros': {'pick': {'args': ['d'], 'template': 'd'}},
                    'constraints': {'cap': {'dims': ['g'], 'expression': 'p <= c'}},
                    'expressions': {'price': 'dual(pick(cap))'},
                },
                id='the-constraint-of-a-dual',
            ),
        ],
    )
    def test_a_call_stands_wherever_its_expansion_may(self, patch):
        assert spec_of(SMALL_MODEL, **patch).program is not None, 'the spec loads, each call read as what it expands to'

    @pytest.mark.parametrize('name', sorted(OPERATOR_NAMES))
    def test_no_macro_is_named_after_an_operator(self, name):
        """A macro named `count` loaded, and a where string that called it read the operator (#1057)."""
        with pytest.raises(LanguageError, match=f"Macro '{name}' collides with the built-in operator '{name}'"):
            spec_of(DISPATCH_MODEL, macros={name: {'args': ['x'], 'template': 'x * 2'}})

    @pytest.mark.parametrize(
        ('name', 'where'),
        [
            pytest.param('count', 'count(flag, over=g) >= 1', id='count'),
            pytest.param('position', 'position(g) == 0', id='position'),
        ],
    )
    def test_an_operator_only_a_where_string_calls_is_a_taken_name(self, name, where):
        assert where_of(where, Namespace(spec_of(SMALL_MODEL)), 'probe') is not None, (
            'the where string calls the operator'
        )
        assert name in OPERATOR_NAMES - BUILTIN_NAMES, 'which no expression calls, and no entry is named after'

    @pytest.mark.parametrize(
        ('formals', 'template'),
        [
            pytest.param(['x', 'e'], 'shift(x, along=g, offset=1, edge=e)', id='an-edge'),
            pytest.param(['row'], 'dual(row)', id='a-constraint'),
            pytest.param(['x', 'rel', 'a', 'b'], 'sum(x, over=a, by=rel[b])', id='a-mapping-and-its-columns'),
            pytest.param(['x', 'a', 'b'], 'sum(x, over=a, by=g[b])', id='the-columns-of-a-declared-mapping'),
            pytest.param(
                ['x', 'd'], 'shift(x, along=d, offset=1, within=g[h])', id='the-dimension-a-partition-steps-along'
            ),
            pytest.param(
                ['x', 'd'], 'sum_back(x, along=d, window=2, within=g[h])', id='the-dimension-a-window-runs-along'
            ),
        ],
    )
    def test_a_formal_stands_where_a_call_site_will_bind_it(self, formals, template):
        assert (
            spec_of(SMALL_MODEL, macros={'m': {'args': formals, 'template': template}}).macros['m'].template == template
        )

    def test_a_named_expression_is_resolved_once_however_many_uses(self, monkeypatch):
        from mathspec import _resolution as resolution

        resolved: list[str] = []
        named = resolution._named

        def counted(name, *args):
            resolved.append(name)
            return named(name, *args)

        monkeypatch.setattr(resolution, '_named', counted)
        spec_of(
            DISPATCH_MODEL,
            expressions={
                'gen_cost': 'p * cost',
                'total': 'sum(gen_cost, over=generator) + sum(gen_cost, over=generator)',
            },
            constraints={'balance': {'dims': ['snapshot'], 'expression': 'sum(gen_cost, over=generator) >= load'}},
        )
        assert sorted(resolved) == ['gen_cost', 'total'], 'three uses of gen_cost, one resolution'

    @pytest.mark.parametrize(
        ('template', 'call'),
        [
            pytest.param('sum(x, over=d, by=rel[col])', 'grouped(p, d=generator, rel=generator, col=bus)', id='names'),
            pytest.param('sum(x, over=d, by=cols)', 'grouped(p, d=generator, cols=generator[bus])', id='a-selection'),
        ],
    )
    def test_a_call_site_binds_the_mapping_and_its_columns(self, template, call):
        kwargs = [k for k in ('d', 'rel', 'col', 'cols') if f'{k}=' in call]
        model = GROUPED_MODEL | {
            'macros': {'grouped': {'args': ['x'], 'kwargs': kwargs, 'template': template}},
            'constraints': {'k': {'dims': ['bus'], 'expression': f'{call} <= cap'}},
        }
        written = GROUPED_MODEL | {
            'constraints': {'k': {'dims': ['bus'], 'expression': 'sum(p, over=generator, by=generator[bus]) <= cap'}}
        }
        assert to_spec(model).program.constraints['k'] == to_spec(written).program.constraints['k'], (
            'the macro expands to the call written out'
        )

    def test_a_term_reads_back_with_what_it_adds_to(self):
        written = to_spec(DEMAND).to_dict()['expressions']['demand_injection']
        assert written == {'expression': '-load', 'adds_to': 'injection'}, 'a term is written as a mapping to carry it'
        assert to_spec(to_spec(DEMAND).to_yaml()) == to_spec(DEMAND)

    def test_the_advice_says_the_file_adds_a_term(self):
        (note,) = [note for note in advice(DEMAND) if note.kind == 'given']
        assert note.subject == 'injection'
        assert 'adds a term to it' in note.text
        assert 'merge()' in note.text, 'merge completes it, not a host model'

    @pytest.mark.parametrize(
        ('definer', 'body'),
        [
            pytest.param(SLACKED, 'slack + store_injection', id='a-definition-a-file-writes'),
            pytest.param(
                merge([BALANCE, DEMAND, FLEET]),
                'demand_injection + generator_injection + store_injection',
                id='a-sum-a-merge-wrote',
            ),
        ],
    )
    def test_a_term_follows_the_body_a_fragment_defines(self, definer, body):
        composed = merge([definer, STORAGE])
        assert composed.expressions['injection'].expression == body
        assert composed.expressions['store_injection'].adds_to is None

    @pytest.mark.parametrize(
        ('stepped', 'flat', 'body'),
        [
            pytest.param(
                merge([merge([BALANCE, DEMAND, FLEET]), STORAGE]),
                merge([BALANCE, DEMAND, FLEET, STORAGE]),
                'demand_injection + generator_injection + store_injection',
                id='the-last-file-later',
            ),
            pytest.param(
                merge([merge([BALANCE]), DEMAND, FLEET, STORAGE]),
                merge([BALANCE, DEMAND, FLEET, STORAGE]),
                'demand_injection + generator_injection + store_injection',
                id='the-reader-alone-first',
            ),
            pytest.param(
                merge([merge([merge([BALANCE, FLEET]), DEMAND]), STORAGE]),
                merge([BALANCE, FLEET, DEMAND, STORAGE]),
                'generator_injection + demand_injection + store_injection',
                id='three-steps',
            ),
            pytest.param(
                merge([merge([SLACKED, FLEET]), STORAGE]),
                merge([SLACKED, FLEET, STORAGE]),
                'slack + generator_injection + store_injection',
                id='a-body-a-file-defines',
            ),
        ],
    )
    def test_a_sum_merged_in_steps_is_the_sum_merged_in_one(self, stepped, flat, body):
        assert stepped.expressions['injection'].expression == body
        assert flat.expressions['injection'].expression == body
        assert canonical_yaml(stepped) == canonical_yaml(flat)

    def test_a_term_adds_to_the_expression_a_constraint_shares_its_name_with(self):
        """Whether the term landed hung on the order of the sections on `Spec` (#848)."""
        shared = {**SLACKED, 'constraints': {'injection': {'dims': BUS_FRAME, 'expression': 'injection == 0'}}}
        composed = merge([shared, STORAGE])
        assert composed.expressions['injection'].expression == 'slack + store_injection'

    def test_the_composed_sum_is_read_over_the_readers_frame(self):
        assert merge([BALANCE, FLEET, DEMAND]).expressions['injection'].dims == tuple(sorted(BUS_FRAME)), (
            'sorted by name'
        )

    @pytest.mark.parametrize(
        'body', [pytest.param({'expression': '-2 * load'}, id='a-mapping'), pytest.param('-2 * load', id='one-line')]
    )
    def test_a_patch_changes_a_term_s_body_and_keeps_what_it_adds_to(self, body):
        doubled = override(DEMAND, [{'expressions': {'demand_injection': body}}])
        assert doubled.expressions['demand_injection'].expression == '-2 * load'
        assert doubled.expressions['demand_injection'].adds_to == 'injection'

    def test_the_legend_names_the_term_the_file_adds(self):
        given = section(to_markdown(DEMAND), 'Given')
        assert 'an expression this file adds `demand_injection` to' in given

    def test_inlining_keeps_the_definition_of_a_term(self):
        inlined = to_markdown(DEMAND, inline_expressions=True)
        assert '#### Definitions' in inlined, 'the term is the one definition the file has'
        assert '`demand_injection` over' in inlined.split('#### Definitions')[1], (
            'the term prints under its own name, as the legend says it does'
        )

    def test_the_composed_sum_prints_its_terms_by_name(self):
        composed = merge([FLEET, DEMAND, BALANCE])
        assert typeset_line(composed, 'injection', 'typst', inline_expressions=False) == (
            'italic("injection")_(b,t) = italic("generator_injection")_(b,t) + upright("demand_injection")_(b,t) '
            'quad forall b in cal(B), t in cal(T)'
        ), 'every index prints sorted by name'

    @pytest.mark.parametrize('fmt', sorted(FORMATS))
    def test_a_fragment_that_adds_a_term_and_a_composition_print_in_every_format(self, fmt):
        assert typeset(DEMAND, fmt), f'{fmt} rendered nothing for the contributor'
        assert typeset(merge([FLEET, DEMAND, BALANCE]), fmt), f'{fmt}: the composition'

    @pytest.mark.parametrize('fmt', sorted(FORMATS))
    def test_a_lone_case_comparing_expressions_loads(self, fmt: FormatName):
        """A `cases:` with one case that compared expressions was refused as if it could overlap its `otherwise` (#794)."""
        spec = to_spec(
            varied(
                SMALL_MODEL,
                expressions={
                    'e': {'dims': ['g'], 'cases': {'wide': {'when': 'c > 2 * k', 'expression': 'c'}}, 'otherwise': 0}
                },
            )
        )
        assert to_spec(spec.to_yaml()).program == spec.program, 'the when string reads back to the same mask'
        printed = typeset_line(spec, 'e', fmt).replace('\\_', '_')
        assert '> 2' in printed and 'otherwise' in printed, f'{fmt} prints the comparison and its otherwise'

    @pytest.mark.parametrize(
        ('where', 'plain'),
        [
            pytest.param("tag == ('north')", "tag == 'north'", id='parentheses-around-a-label'),
            pytest.param("(g[h]) == 'north'", "g[h] == 'north'", id='parentheses-around-a-column'),
            pytest.param(
                'shift(along=g, offset=1, flag)', 'shift(flag, along=g, offset=1)', id='a-keyword-before-the-condition'
            ),
        ],
    )
    def test_a_spelling_the_grammar_reads_is_the_condition_it_spells(self, where, plain):
        """The grammar reads a term wherever a term may stand, and what a place does not take is refused here."""
        ns = Namespace(small_spec())
        assert where_of(where, ns, 'probe') == where_of(plain, ns, 'probe'), 'the same mask as the plain spelling'

    def test_a_read_through_a_mapping_and_its_negation_load_in_a_case_when(self):
        assert small_spec(**_read_beside('not at(r, by=g[h])')).expressions['pick'].cases, 'the two cases load'

    def test_a_cased_expression_round_trips(self):
        spec = to_spec(cased(description='what is spare'))
        assert to_spec(spec.to_dict()).to_yaml() == spec.to_yaml()

    def test_cases_spelled_apart_load(self):
        cases = {
            'gas': {'when': "generator == 'gas'", 'expression': 'p_max'},
            'opening': {'when': "generator != 'gas' and position(snapshot) == 0", 'expression': 'p_max * 2'},
        }
        assert list(to_spec(cased(cases)).expressions['headroom'].cases) == ['gas', 'opening'], (
            'both cases load, in the order the file wrote them'
        )

    @pytest.mark.parametrize(
        'missing',
        [
            pytest.param(MISSING_BY_H, id='a-value-per-label'),
            pytest.param({'by': 'g[h]', 'fill': {'north': 2}, 'otherwise': 1}, id='a-value-at-a-label-and-otherwise'),
            pytest.param({'by': 'g[h]', 'fill': {'north': 2}}, id='refused-otherwise'),
        ],
    )
    def test_cases_apart_under_every_reading_of_a_missing_row_load(self, missing):
        small_spec(**H_LABELS, **_NOT_ABOVE_NOR_BELOW, **{'parameters.c.missing': missing})

    @pytest.mark.parametrize(
        ('a', 'b'),
        [
            pytest.param(
                'at(not cap and cap == 0, by=tech[parent])',
                'at(not cap and cap == 1, by=tech[parent])',
                id='one-parent',
            ),
            pytest.param(
                'at(not cap, by=tech[parent]) and at(cap == 0, by=tech[parent])',
                'at(not cap, by=tech[parent]) and at(cap == 1, by=tech[parent])',
                id='one-parent-read-twice',
            ),
        ],
    )
    def test_cases_apart_at_one_other_coordinate_load(self, a, b):
        to_spec(up_model({'x': 0}, 1, a, b))

    def test_cases_apart_under_readings_of_several_parameters_load(self):
        by = 'gen[carrier]'
        parameters = {
            'p_nom_max': {'by': by, 'fill': {'solar': 100, 'wind': 200, 'gas': 'absent'}, 'otherwise': 0},
            'p_nom_min': {'by': by, 'fill': {'solar': 0, 'wind': 0}, 'otherwise': 'absent'},
            'cost': {'by': by, 'fill': {'solar': 0, 'wind': 0, 'gas': 50}},
        }
        cases = {
            'a': {'when': 'p_nom_max > 0 and p_nom_max < 1000 and p_nom_min > 0 and cost < 10', 'expression': 1},
            'b': {'when': 'p_nom_max > 0 and p_nom_min > 0 and p_nom_min < 5 and cost >= 10', 'expression': 2},
        }
        to_spec(
            {
                'dimensions': {'carrier': {'one_of': ['solar', 'wind', 'gas', 'hydro']}, 'gen': {}},
                'mappings': {'gen': {'carrier': {'dim': 'carrier'}}},
                'parameters': {name: {'dims': ['gen'], 'missing': missing} for name, missing in parameters.items()},
                'expressions': {'e': {'dims': ['gen'], 'cases': cases, 'otherwise': 0}},
            }
        )

    def test_a_named_condition_may_ask_whether_another_variable_exists(self):
        spec = to_spec(varied(CORE, **{'conditions.dispatched': 'p', 'constraints.cap.where': 'dispatched'}))
        where = spec.program.constraints['cap'].where
        assert where is not None and VariableDefined('p', ('generator', 'period')) in where.atoms

    @pytest.mark.parametrize(
        'fragments',
        [
            pytest.param([CORE, RAMPING], id='the-definer-first'),
            pytest.param([RAMPING, CORE], id='the-reader-first'),
        ],
    )
    def test_merge_folds_the_reading_into_the_named_condition_another_fragment_defines(self, fragments):
        program = merge(fragments).program
        assert not program.given, 'the reading is spent once the definer is in the composition'
        where = program.constraints['ramp_up'].where
        assert where is not None and isinstance(where.conjuncts[0], ConditionReference), (
            'the composed row reads the mask by name'
        )

    def test_a_patch_rewrites_a_named_condition_s_condition(self):
        laid = override(CORE, [{'conditions': {'stands': {'condition': 'lifetime > 0'}}}])
        assert laid.conditions['stands'].condition == 'lifetime > 0'
        assert laid.conditions['stands'].description == 'the unit stands in this period', (
            'a patch says only what it changes'
        )

    @pytest.mark.parametrize('fmt', sorted(FORMATS))
    def test_a_named_condition_prints_its_symbol_where_it_is_read_and_its_condition_once(self, fmt):
        printed = typeset(CORE, fmt)
        defined = typeset_line(CORE, 'stands', fmt)
        assert printed.count(FORMATS[fmt].operators['iff']) == 1, 'the condition prints once, as the definition'
        assert defined.split()[0].replace('\\_', '_').count('stands') == 1, 'the definition opens with the symbol'
        assert FORMATS[fmt].operators['iff'] in defined, 'a condition is defined with iff, not equated'
        assert 'the unit stands in this period' in printed, 'the legend carries its words'

    def test_a_named_condition_with_no_declared_frame_takes_the_dims_its_condition_reads(self):
        spec = to_spec(varied(SMALL_MODEL, **{'conditions.a': 'c > 0 AND flag'}))
        assert spec.program.conditions['a'].dims == ('g',)
        assert spec.program.conditions['a'].condition == Mask(spec.program.conditions['a'].condition.root), (
            'the condition is folded'
        )

    def test_a_call_binding_the_dimension_a_partition_steps_along_builds_it(self):
        """The call site is where the formal gets its kind, so the partition is built there."""
        template = 'shift(x, along=d, offset=1, within=g[h])'
        ns = Namespace(spec_of(SMALL_MODEL, macros={'m': {'args': ['x', 'd'], 'template': template}}))
        node = expression_of('m(p, g)', ns, 'expression')
        assert isinstance(node, Translate) and node.along == 'g'
        assert node.partition is not None and node.partition.name == 'g', (
            'the dimension table is read once along= is bound'
        )

    def test_a_contributor_loads_alone_and_its_term_is_its_named_expression(self):
        program = to_spec(DEMAND).program
        assert program.expressions['demand_injection'].adds_to == 'injection'
        assert program.given.expressions['injection'].dims == ('bus', 'snapshot'), 'the file reads what it adds to'

    def test_a_term_is_read_by_the_math(self):
        """A sum it lands in is read by a constraint somewhere, so it is held to what the math admits."""
        assert to_spec(FLEET).program.expressions['generator_injection'].in_math

    def test_a_contributor_reads_the_name_as_the_whole_sum(self):
        """Alone and composed the file reads one thing, so nothing has to refuse a file that adds and reads."""
        assert to_spec(CAPPED).program.constraints['capped'].dims == ('bus', 'snapshot'), 'the dims sorted by name'
        composed = merge([BALANCE, CAPPED, DEMAND])
        assert composed.constraints['capped'].expression == 'injection <= 10'
        assert composed.program.expressions['injection'].in_math, 'composed, the cap reads the sum of every term'

    def test_a_term_may_read_another_sum_its_file_adds_to(self):
        """A read of another sum makes no loop until that sum's term reads back."""
        spec = {
            **DEMAND,
            'given': {'expressions': {'injection': {'dims': BUS_FRAME}, 'withdrawal': {'dims': BUS_FRAME}}},
            'expressions': {
                'demand_injection': {'expression': 'withdrawal - load', 'adds_to': 'injection'},
                'demand_withdrawal': {'expression': 'load', 'adds_to': 'withdrawal'},
            },
        }
        assert to_spec(spec).program.expressions['demand_injection'].adds_to == 'injection'

    def test_a_term_may_be_quadratic(self):
        """A term is held to what an objective or a constraint admits, since one of them reads the sum."""
        square = {
            **FLEET,
            'expressions': {
                'generator_injection': {'expression': 'sum(gen_p * gen_p, over=generator)', 'adds_to': 'injection'}
            },
        }
        assert to_spec(square).program.expressions['generator_injection'].adds_to == 'injection'

    def test_the_order_the_fragments_are_given_in_reaches_no_canonical_text(self):
        """The order sorts the terms of the sum, and the canonical form sorts them again."""
        one = merge([FLEET, DEMAND, BALANCE])
        other = merge([BALANCE, DEMAND, FLEET])
        assert canonical_yaml(one) == canonical_yaml(other)

    def test_the_definer_keeps_its_description(self):
        assert (
            merge([SLACKED, STORAGE]).expressions['injection'].description
            == SLACKED['expressions']['injection']['description']
        )

    def test_the_sum_takes_the_readers_description(self):
        composed = merge([FLEET, DEMAND, BALANCE])
        assert composed.program.expressions['injection'].description == INJECTION

    def test_two_readers_that_word_the_sum_apart_give_it_the_first_wording(self):
        capped = {**CAPPED, 'given': {'expressions': {'injection': {'dims': BUS_FRAME, 'description': 'a cap'}}}}
        assert merge([capped, BALANCE]).expressions['injection'].description == 'a cap'
        assert merge([BALANCE, capped]).expressions['injection'].description == INJECTION

    @pytest.mark.parametrize(
        ('reader', 'contributor'),
        [
            pytest.param(BALANCE, FLEET, id='a-fragment-that-reads-and-adds-nothing'),
            pytest.param(SLACK_TERM, DEMAND, id='a-contributor-whose-math-reads-it'),
            pytest.param(CAPPED, DEMAND, id='a-contributor-whose-own-constraint-reads-it'),
        ],
    )
    def test_a_fragment_that_reads_the_sum_for_more_than_adding_lets_the_terms_land(self, reader, contributor):
        assert merge([reader, contributor]).program.expressions['injection'].in_math

    def test_readers_that_list_the_frame_in_two_orders_compose_one_sum(self):
        """Two readers of one sum that wrote its dims in two orders were refused, because the first reader's order reached the canonical text."""
        assert canonical_yaml(merge([sets_reversed(BALANCE), FLEET])) == canonical_yaml(merge([BALANCE, FLEET])), (
            'the order a reader lists the dims in reaches no canonical text'
        )

    def test_one_term_alone_is_its_name(self):
        composed = merge([BALANCE, STORAGE])
        assert composed.expressions['injection'].expression == 'store_injection'

    def test_a_term_over_fewer_dimensions_merges_where_another_carries_the_rest(self):
        flat = {**DEMAND, 'parameters': {'load': {'dims': ['bus']}}}
        composed = merge([BALANCE, flat, FLEET])
        assert composed.program.expressions['injection'].dims == ('bus', 'snapshot'), 'the dims sorted by name'

    def test_a_one_line_patch_replaces_a_cased_body(self):
        cased = _demand(
            body={'dims': BUS_FRAME, 'cases': {'peak': {'when': 'load > 5', 'expression': '-load'}}, 'otherwise': '0'}
        )
        laid = override(cased, [{'expressions': {'demand_injection': '-load'}}])
        assert laid.expressions['demand_injection'].cases == {}, 'the one-line body replaces the cases and the default'
        assert laid.expressions['demand_injection'].otherwise is None
        assert laid.expressions['demand_injection'].adds_to == 'injection'

    def test_a_patch_drops_what_a_term_adds_to_with_null(self):
        reader = override(DEMAND, [{'expressions': {'demand_injection': {'adds_to': None}}}])
        assert reader.expressions['demand_injection'].adds_to is None, 'the entry is a plain named expression again'

    def test_a_cased_expression_loads(self):
        entry = to_spec(cased()).expressions['headroom']
        assert list(entry.cases) == ['opening'], 'the one case, under the name the file gave it'
        assert entry.otherwise == '0'

    def test_a_macro_may_name_one(self):
        model = cased()
        model['macros'] = {'twice': {'args': ['x'], 'template': 'x * 2'}}
        model['constraints'] = {'cap': {'dims': ['snapshot', 'generator'], 'expression': 'p <= twice(headroom)'}}
        to_spec(model)

    def test_a_group_is_named_as_the_group_it_is(self, spec: Spec):
        cases = {
            'first': 'position(snapshot, within=snapshot[period]) == 0',
            'last': 'position(snapshot, within=snapshot[period]) == -1',
        }
        [refusal] = refusals(spec, cases)
        assert 'within each snapshot[period] group' in refusal
