# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""The dims of an expression by the rules of the language reference, and the walks that find every expression and every `dims` a program holds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING, cast, get_args

from mathspec.program import (
    Cases,
    Constant,
    DimensionTable,
    Dual,
    Expression,
    ExpressionReference,
    Join,
    Mask,
    ParameterReference,
    Sum,
    Translate,
    VariableReference,
    WindowSum,
    children,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mathspec.spec import Spec

EXPRESSION_NODES = get_args(Expression)
"""Every class an expression node is an instance of."""


def dims_by_the_rules(node: Expression, spec: Spec) -> frozenset[str]:
    """The dims of *node* by the rules of the language reference, derived from the spec without reading ``dims``."""
    if isinstance(node, Constant):
        return frozenset()
    if isinstance(node, ParameterReference):
        return frozenset({**spec.parameters, **spec.given.parameters}[node.name].dims)
    if isinstance(node, VariableReference):
        return frozenset({**spec.variables, **spec.given.variables, **spec.given.expressions}[node.name].dims or ())
    if isinstance(node, Dual):
        return frozenset({**spec.constraints, **spec.given.constraints}[node.constraint].dims)
    if isinstance(node, ExpressionReference):
        return dims_by_the_rules(node.body, spec)
    if isinstance(node, Cases):
        return frozenset().union(*(dims_by_the_rules(r.value, spec) | frozenset(r.when.dims) for r in node.regions))
    if isinstance(node, Join):
        joined = dims_by_the_rules(node.operand, spec) - set(node.columns.joined_dims)
        return joined | set(node.columns.grouped_dims)
    if isinstance(node, Sum):
        return dims_by_the_rules(node.operand, spec) - {axis.dimension for axis in node.over if axis.column is None}
    if isinstance(node, Translate | WindowSum):
        return dims_by_the_rules(node.operand, spec)
    return frozenset().union(*(dims_by_the_rules(child, spec) for child in children(node)))


def expressions_in(root: object) -> Iterator[Expression]:
    """Every expression node reachable from *root*, a program or any part of one, each once."""
    seen: set[int] = set()
    stack = [root]
    while stack:
        item = stack.pop()
        if id(item) in seen or isinstance(item, str | int | float | bool | None):
            continue
        seen.add(id(item))
        if isinstance(item, EXPRESSION_NODES):
            yield cast('Expression', item)
        if isinstance(item, Mapping):
            stack.extend(item.values())
        elif isinstance(item, tuple | list | frozenset):
            stack.extend(item)
        elif is_dataclass(item):
            stack.extend(getattr(item, f.name) for f in fields(item))


def dims_tuples(root: object) -> Iterator[tuple[str, tuple[str, ...]]]:
    """Every ``dims`` and ``frame`` a program holds, at any depth, under the name of the class that holds it."""
    seen: set[int] = set()
    stack = [root]
    while stack:
        item = stack.pop()
        if id(item) in seen or isinstance(item, str | int | float | bool | None):
            continue
        seen.add(id(item))
        if isinstance(item, Mask | DimensionTable):
            yield type(item).__name__, item.dims
        if isinstance(item, Mapping):
            stack.extend(item.values())
        elif isinstance(item, tuple | list | frozenset):
            stack.extend(item)
        elif is_dataclass(item) and not isinstance(item, type):
            for f in fields(item):
                value = getattr(item, f.name)
                if f.name in ('dims', 'frame') and isinstance(value, tuple):
                    yield type(item).__name__, value
                else:
                    stack.append(value)
