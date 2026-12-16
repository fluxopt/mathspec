# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""The walk that finds every `dims` and `frame` a program holds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING

from mathspec.program import (
    DimensionTable,
    Mask,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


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
