# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""What a condition holds on, read off the data without the prover, and the random masks and readings the prover is checked against."""

from __future__ import annotations

import itertools
import operator
from typing import TYPE_CHECKING, Any

from mathspec._exclusivity import NoRow, Special
from mathspec.program import (
    And,
    ConditionReference,
    DimensionComparison,
    DimensionTableComparison,
    DimensionTableDefined,
    JoinedCondition,
    Not,
    Or,
    ParameterComparison,
    ParameterDefined,
)

if TYPE_CHECKING:
    import random
    from collections.abc import Iterator

    from mathspec.program import Condition

_Table = dict[tuple[str, ...], Any]


_OPERATORS = {'==': operator.eq, '!=': operator.ne}


def every_fleet() -> Iterator[tuple[dict[str, str], dict[str, _Table]]]:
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


def holds(node: Condition, at: dict[str, str], data: dict[str, _Table]) -> bool:
    """Whether *node* holds at the coordinate *at*, read off *data* without the prover."""
    match node:
        case Not(operand=operand):
            return not holds(operand, at, data)
        case And(left=left, right=right):
            return holds(left, at, data) and holds(right, at, data)
        case Or(left=left, right=right):
            return holds(left, at, data) or holds(right, at, data)
        case ConditionReference(body=body):
            return holds(body, at, data)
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
            return holds(operand.root, at | {columns.dim(role): row[role] for role in columns.dropped}, data)
        case _:
            msg = f'{node} is not read off a fleet'
            raise TypeError(msg)


def _key(at: dict[str, str], dims: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(at[dim] for dim in dims)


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


def draw_reading(rng: random.Random, values: list[Any]) -> Any:
    """A plain value, a reading per label, or `None` for no value."""
    form = rng.choice(['none', 'plain', 'by'])
    if form == 'plain':
        return rng.choice([v for v in values if not isinstance(v, str)])
    return tuple(rng.sample(values, rng.randint(1, 2))) if form == 'by' else None


def no_row(default: Any) -> list[Any]:
    """The points where the parameter has no row: one per reading of a reading per label."""
    if not isinstance(default, tuple):
        return [Special.NULL]
    values = [r if isinstance(r, bool) else NoRow(r) for r in default if not isinstance(r, str)]
    return [Special.NULL] * ('absent' in default) + values


def random_mask(rng: random.Random, atoms: list[Any], depth: int = 0) -> Any:
    if depth >= 2 or rng.random() < 0.45:
        atom = rng.choice(atoms)
        return Not(atom) if rng.random() < 0.25 else atom
    left = random_mask(rng, atoms, depth + 1)
    right = random_mask(rng, atoms, depth + 1)
    node = And(left, right) if rng.random() < 0.5 else Or(left, right)
    return Not(node) if rng.random() < 0.15 else node
