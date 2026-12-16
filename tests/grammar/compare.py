# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Where the package and the frozen pyparsing grammars read a string differently, and which differences are deliberate.

Where pyparsing built a tree, the package builds the same one. The package
has one grammar and one parser where pyparsing had two of each, and it
decides less: what a term may be where it stands is resolution's to say. So
a string pyparsing refused is refused here, or is one `rearranged` finds no
new token in: parentheses around a term pyparsing read only bare, a keyword
written before the condition a call reads, or a term of a kind its place
does not take, such as a label in a sum or ``<`` in a constraint, which
resolution refuses.

Three more differences are deliberate, and `excused` names each:

- a number written against a name is refused, as ``1.AND`` and ``٣AND``,
  which pyparsing read where it refused ``0AND``;
- a string pyparsing ran out of stack on is read, and held to the depth cap
  (#1041);
- a string that uses ``AND``, ``OR``, ``NOT``, ``True`` or ``False``, in any
  case, as a name reads it as the word, since those words are reserved
  (#1040) and no entry has one as its name (#1054).
"""

from __future__ import annotations

import dataclasses
import itertools
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING

from mathspec._grammar import NAME, RESERVED, _parser, parse
from mathspec.errors import SchemaError
from tests.grammar.generate import TOKEN
from tests.grammar.oracle import Refused, oracle

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tests.grammar.oracle import Grammar

NAME_FIELDS = frozenset({'name', 'table', 'columns', 'names'})


NUMBER = re.compile(r'[0-9]+\.?[0-9]*(?:[eE][+-]?[0-9]+)?')


WORD = re.compile(NAME)


def package(text: str) -> object:
    """What the package's parser makes of *text*, past its memo, in the oracle's terms."""
    try:
        return parse.__wrapped__(text)
    except SchemaError as error:
        return Refused('too deep' if 'levels the language admits' in str(error) else 'syntax')


def shape(node: object) -> object:
    """*node* as nested tuples of type names and values, so a keyword's order and a number's type count too."""
    if isinstance(node, Refused):
        return ('refused', 'too deep' if node.why == 'out of stack' else node.why)
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return (type(node).__name__, *(shape(getattr(node, field.name)) for field in dataclasses.fields(node)))
    if isinstance(node, Mapping):
        return tuple((key, shape(value)) for key, value in node.items())
    if isinstance(node, tuple):
        return tuple(shape(item) for item in node)
    return (type(node).__name__, repr(node))


def names_in(node: object) -> Iterator[str]:
    """Every name *node* holds: of an entry, a callee, a keyword, a dimension table or a column."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            yield key
            yield from names_in(value)
    elif isinstance(node, tuple):
        for item in node:
            yield from names_in(item)
    elif dataclasses.is_dataclass(node) and not isinstance(node, type):
        for field in dataclasses.fields(node):
            value = getattr(node, field.name)
            if field.name in NAME_FIELDS and isinstance(value, str):
                yield value
            elif field.name in NAME_FIELDS and isinstance(value, tuple):
                yield from value
            else:
                yield from names_in(value)


def rearranged(grammar: Grammar, text: str) -> bool:
    """Whether the package read *text*, which the oracle refuses, out of tokens the oracle knows."""
    tokens = _parser().lex(text)
    return isinstance(oracle(grammar, ' '.join(text[token.start_pos : token.end_pos] for token in tokens)), Refused)


def against_a_name(text: str) -> bool:
    """Whether *text* writes a number directly before a name, by the generator's own tokens."""
    tokens = TOKEN.findall(text)
    return any(NUMBER.fullmatch(left) and WORD.fullmatch(right) for left, right in itertools.pairwise(tokens))


def excused(grammar: Grammar, text: str, old: object, new: object) -> bool:
    """Whether the two part in one of the ways the module docstring names."""
    if isinstance(old, Refused) and old.why == 'out of stack':
        return True
    if old == Refused('syntax') and not isinstance(new, Refused):
        return rearranged(grammar, text)
    if isinstance(old, Refused) or new == Refused('too deep'):
        return False
    if new == Refused('syntax') and against_a_name(text):
        return True
    return any(name.upper() in {word.upper() for word in RESERVED} for name in names_in(old))


def disagreement(grammar: Grammar, text: str) -> str | None:
    """Where the package and the oracle part on *text*, outside the excused differences, as a line to print."""
    old, new = oracle(grammar, text), package(text)
    if shape(old) == shape(new) or excused(grammar, text, old, new):
        return None
    return f'{grammar} {text!r}\n    oracle:  {old!r}\n    package: {new!r}'


def report(found: list[str]) -> str:
    shown = '\n'.join(found[:12])
    return f'{len(found)} strings read differently, the first {min(len(found), 12)}:\n{shown}'
