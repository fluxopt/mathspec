# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Write each product of a binary and a bounded variable out as a variable and the linear rows that pin it.

A product of two variables is a quadratic row, and it loads and prints as
written. [`reformulate_products`][] is the exact rewrite for a solver that takes
no quadratic row: ``x * b``, with ``b`` binary and ``x`` bounded on both
sides, becomes one new variable ``z`` and four rows that hold ``z`` at 0
where ``b`` is 0 and at ``x`` where ``b`` is 1. The rewrite is exact; it
never relaxes. A product it cannot write out exactly is refused, and any
product without a binary in it is left as written. What it emits is tabled
in ``docs/reference/language/binary-products.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mathspec._expansion import parse_and_expand
from mathspec._expression_parser import (
    ArithmeticNode,
    BinaryOperatorNode,
    ComparisonNode,
    NameNode,
    NumberNode,
    ParsedNode,
    UnaryOperatorNode,
    children,
    with_children,
)
from mathspec._resolution import Namespace
from mathspec._sos import section
from mathspec._validation import collision_errors
from mathspec.errors import SchemaError
from mathspec.spec import AssumptionSpec, Spec

if TYPE_CHECKING:
    from collections.abc import Iterator

#: What joins the factor names into the name of their product variable.
JOIN = '_times_'


@dataclass(frozen=True)
class _Factor:
    """What the rows of a product read off one of its variables."""

    dims: tuple[str, ...]
    where: str | None
    binary: bool
    lower: float | str | None
    upper: float | str | None
    missing: object


@dataclass
class _Term:
    """One monomial of a product: a sign, the factors free of variables, the divisors, and the variables."""

    sign: int = 1
    coefficients: list[ArithmeticNode] = field(default_factory=list)
    divisors: list[ArithmeticNode] = field(default_factory=list)
    variables: list[ArithmeticNode] = field(default_factory=list)

    def times(self, other: _Term) -> _Term:
        return _Term(
            self.sign * other.sign,
            [*self.coefficients, *other.coefficients],
            [*self.divisors, *other.divisors],
            [*self.variables, *other.variables],
        )

    def negated(self) -> _Term:
        return _Term(-self.sign, self.coefficients, self.divisors, self.variables)


def reformulate_products(spec: Spec) -> Spec:
    """*spec* with every product of a binary and a bounded variable that the solver reads written out as linear rows.

    *spec* itself comes back where no row it builds holds such a product.

    Raises:
        SchemaError: A product holds a binary and cannot be written out
            exactly, or a name the reformulation writes is already declared.
    """
    raw = spec.model_dump()
    rewrite = _Rewrite(spec, raw)
    changed = False
    for path, context, text in _solved(spec):
        written = rewrite.text(text, context)
        if written != text:
            _put(raw, path, written)
            changed = True
    if not changed:
        return spec
    rewrite.check_names()
    return Spec.model_validate(raw)


def _solved(spec: Spec) -> Iterator[tuple[tuple[str | int, ...], str, str]]:
    """Each expression text the solver reads: its place in the dumped spec, the context an error names, the text.

    A named expression is read when a constraint, the objective, or another
    read entry names it, and when it adds a term to a given sum, which a row
    of another file reads. One that only a report reads is left out, since
    nothing solves it. A bound and a curve's link are held to degree 1, so
    neither holds a product.
    """
    ns = Namespace(spec)
    roots: list[tuple[tuple[str | int, ...], str, str]] = [
        *(
            (('constraints', name, 'expression'), f"constraint '{name}'", c.expression)
            for name, c in spec.constraints.items()
        ),
        *([(('objective', 'expression'), 'objective', spec.objective.expression)] if spec.objective else []),
    ]
    read = [name for name, entry in spec.expressions.items() if entry.adds_to is not None]
    for _, context, text in roots:
        read.extend(_named(parse_and_expand(text, ns, context), spec))
    seen: dict[str, None] = {}
    while read:
        name = read.pop()
        if name in seen:
            continue
        seen[name] = None
        for _, context, text in _bodies(spec, name):
            read.extend(_named(parse_and_expand(text, ns, context), spec))
    yield from roots
    for name in seen:
        yield from _bodies(spec, name)


def _bodies(spec: Spec, name: str) -> Iterator[tuple[tuple[str | int, ...], str, str]]:
    """Each arithmetic text of the named expression *name*, with its place in the dumped spec."""
    entry = spec.expressions[name]
    context = f"expression '{name}'"
    if entry.expression is not None:
        yield ('expressions', name, 'expression'), context, entry.expression
    for case, arm in entry.cases.items():
        yield ('expressions', name, 'cases', case, 'expression'), f'{context} case {case!r}', arm.expression
    if entry.otherwise is not None:
        yield ('expressions', name, 'otherwise'), f'{context} otherwise', entry.otherwise


def _named(node: ParsedNode, spec: Spec) -> Iterator[str]:
    """Every named expression of *spec* that *node* names."""
    if isinstance(node, NameNode) and node.name in spec.expressions:
        yield node.name
    for child in children(node):
        yield from _named(child, spec)


def _put(raw: dict[str, object], path: tuple[str | int, ...], text: str) -> None:
    """Write *text* at *path* in the dumped spec, where a named expression may be dumped as its bare text."""
    *parents, last = path
    at: object = raw
    for step in parents:
        assert isinstance(at, dict), 'a dumped spec nests mappings down to each expression'
        if isinstance(at[step], str):
            at[step] = {'expression': at[step]}
        at = at[step]
    assert isinstance(at, dict), 'a dumped spec nests mappings down to each expression'
    at[last] = text


class _Rewrite:
    """One reformulation: the factors the file declares, and the product variables written so far, by name."""

    def __init__(self, spec: Spec, raw: dict[str, object]) -> None:
        self.spec = spec
        self.raw = raw
        self.ns = Namespace(spec)
        self.factors: dict[str, _Factor] = {
            **{
                name: _Factor(g.dims, None, g.domain == 'binary', None, None, 'absent')
                for name, g in spec.given.variables.items()
            },
            **{
                name: _Factor(v.dims, v.where, v.domain == 'binary', v.bounds.lower, v.bounds.upper, v.missing)
                for name, v in spec.variables.items()
            },
        }
        self.products: dict[str, tuple[str, str]] = {}
        self.emitted: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {}
        self._carries: dict[str, bool] = {}

    # -- walking ---------------------------------------------------------------

    def text(self, text: str, context: str) -> str:
        """*text* with each binary product written out, or *text* itself where it holds none.

        The macros of a row that holds one are written out too, since a
        product may be spelled across a macro and its call.
        """
        parsed = parse_and_expand(text, self.ns, context)
        if isinstance(parsed, ComparisonNode):
            written: ParsedNode = ComparisonNode(
                parsed.op, self.node(parsed.left, context), self.node(parsed.right, context)
            )
        else:
            written = self.node(parsed, context)
        return text if written == parsed else str(written)

    def node(self, node: ArithmeticNode, context: str) -> ArithmeticNode:
        """*node* with every product under it that holds a binary written out."""
        if (
            isinstance(node, BinaryOperatorNode)
            and node.op == '*'
            and self.carries(node.left)
            and self.carries(node.right)
        ):
            return self.product(node, context)
        return with_children(node, lambda child: self.node(child, context))

    def carries(self, node: ArithmeticNode) -> bool:
        """Whether a variable stands anywhere under *node*, through the named expressions it reads."""
        if isinstance(node, NameNode):
            if node.name in self.factors or node.name in self.spec.given.expressions:
                return True
            if node.name in self.spec.expressions:
                if node.name not in self._carries:
                    bodies = _bodies(self.spec, node.name)
                    self._carries[node.name] = any(
                        self.carries_parsed(parse_and_expand(text, self.ns, context)) for _, context, text in bodies
                    )
                return self._carries[node.name]
        return any(self.carries(child) for child in children(node))

    def carries_parsed(self, node: ParsedNode) -> bool:
        if isinstance(node, ComparisonNode):
            return self.carries(node.left) or self.carries(node.right)
        return self.carries(node)

    def terms(self, node: ArithmeticNode, context: str) -> list[_Term]:
        """*node* as a sum of monomials; a part that is no sum, product or quotient of variables stays one factor.

        A named expression with one ``expression:`` is read through, so a
        product spelled across the entry and the row that reads it is found.
        """
        if not self.carries(node):
            return [_Term(coefficients=[node])]
        if isinstance(node, NameNode):
            entry = self.spec.expressions.get(node.name)
            if entry is not None and entry.expression is not None:
                body = parse_and_expand(entry.expression, self.ns, context)
                assert not isinstance(body, ComparisonNode), 'a named expression is arithmetic, which its load checks'
                return self.terms(body, context)
            return [_Term(variables=[node])]
        if isinstance(node, UnaryOperatorNode):
            inner = self.terms(node.operand, context)
            return [t.negated() for t in inner] if node.op == '-' else inner
        if isinstance(node, BinaryOperatorNode):
            if node.op in ('+', '-'):
                right = self.terms(node.right, context)
                return [*self.terms(node.left, context), *([t.negated() for t in right] if node.op == '-' else right)]
            if node.op == '*':
                return [a.times(b) for a in self.terms(node.left, context) for b in self.terms(node.right, context)]
            if node.op == '/' and not self.carries(node.right):
                return [
                    _Term(t.sign, t.coefficients, [*t.divisors, node.right], t.variables)
                    for t in self.terms(node.left, context)
                ]
        return [_Term(variables=[self.node(node, context)])]

    def product(self, node: BinaryOperatorNode, context: str) -> ArithmeticNode:
        """*node* with its binary products written out, or with only its parts rewritten where it holds none."""
        terms = self.terms(node, context)
        if not any(self.is_binary_product(t) for t in terms):
            return with_children(node, lambda child: self.node(child, context))
        written = [self.term(t, node, context) for t in terms]
        total = written[0][1] if written[0][0] > 0 else UnaryOperatorNode('-', written[0][1])
        for sign, term in written[1:]:
            total = BinaryOperatorNode('+' if sign > 0 else '-', total, term)
        return total

    def is_binary_product(self, term: _Term) -> bool:
        """Whether *term* multiplies a binary by at least one more variable."""
        return len(term.variables) > 1 and any(self.binary(v) for v in term.variables)

    def binary(self, node: ArithmeticNode) -> bool:
        return isinstance(node, NameNode) and node.name in self.factors and self.factors[node.name].binary

    # -- one monomial ------------------------------------------------------------

    def term(self, term: _Term, product: ArithmeticNode, context: str) -> tuple[int, ArithmeticNode]:
        """*term* as a node, its variables reduced to one product variable where a binary is among them."""
        variables = term.variables
        if self.is_binary_product(term):
            variables = [NameNode(self.reduce(term.variables, product, context))]
        parts = [*term.coefficients, *variables] or [NumberNode(1.0)]
        built = parts[0]
        for part in parts[1:]:
            built = BinaryOperatorNode('*', built, part)
        for divisor in term.divisors:
            built = BinaryOperatorNode('/', built, divisor)
        return term.sign, built

    def reduce(self, variables: list[ArithmeticNode], product: ArithmeticNode, context: str) -> str:
        """The one variable that stands for the product of *variables*, written out on first use.

        A load holds a row to degree 2, so *variables* is two factors with a
        binary among them. A binary times itself is itself.
        """
        binaries = sorted({v.name for v in variables if isinstance(v, NameNode) and self.binary(v)})
        others = [v for v in variables if not self.binary(v)]
        assert len(binaries) + len(others) <= 2, 'a load refuses a product above degree 2'
        first = binaries[0]
        for name in binaries:
            self.no_value_outside(name, product, context)
        if len(binaries) == 2:
            return self.both(binaries[0], binaries[1], product)
        if not others:
            return first
        if not (isinstance(other := others[0], NameNode) and other.name in self.factors):
            msg = (
                f"{context}: the product {product} multiplies the binary '{first}' by {other}, which is not a "
                f'variable, so no linear row states it exactly. Declare a variable, set it equal to {other} in a '
                f"constraint, and multiply '{first}' by that variable."
            )
            raise SchemaError(msg)
        return self.scaled(other.name, first, product, context)

    def no_value_outside(self, name: str, product: ArithmeticNode, context: str) -> None:
        """Refuse a factor that reads a number outside its ``where:``, which a product variable under that mask drops."""
        missing = self.factors[name].missing
        if missing != 'absent':
            msg = (
                f"{context}: the product {product} reads '{name}', which declares missing: {missing:g}. Outside "
                f'its where: the product is {missing:g} times the other factor, and the variable the reformulation '
                f"writes does not exist there. Delete missing: on '{name}', or call reformulate('piecewise', 'sos') "
                f'to leave the products as written.'
            )
            raise SchemaError(msg)

    def declare(self, name: str, pair: tuple[str, str], product: ArithmeticNode, entry: dict[str, object]) -> bool:
        """Record *name* as the product of *pair*; whether it is new, refusing a name two pairs write."""
        if (owner := self.products.get(name)) is not None:
            if owner != pair:
                msg = (
                    f"The product {product} writes the variable '{name}' for '{pair[0]}' times '{pair[1]}', and "
                    f"'{owner[0]}' times '{owner[1]}' writes the same name. Rename one of these variables."
                )
                raise SchemaError(msg)
            return False
        self.products[name] = pair
        section(self.raw, 'variables')[name] = entry
        return True

    def frame(self, left: str, right: str) -> tuple[list[str], str | None]:
        """The dims and ``where:`` of the product of *left* and *right*: the union of theirs, and both masks."""
        a, b = self.factors[left], self.factors[right]
        masks = [w for w in dict.fromkeys((a.where, b.where)) if w]
        where = masks[0] if len(masks) == 1 else ' AND '.join(f'({w})' for w in masks) if masks else None
        return sorted({*a.dims, *b.dims}), where

    def both(self, left: str, right: str, product: ArithmeticNode) -> str:
        """The product variable of two binaries, and its three rows."""
        name = f'{left}{JOIN}{right}'
        dims, where = self.frame(left, right)
        entry: dict[str, object] = {
            'dims': dims,
            **({'where': where} if where else {}),
            'bounds': {'lower': 0.0, 'upper': 1.0},
            'description': f"'{left}' times '{right}', 1 where both are 1",
        }
        if self.declare(name, (left, right), product, entry):
            self.rows(
                name,
                dims,
                where,
                {
                    'first': f'{name} <= {left}',
                    'second': f'{name} <= {right}',
                    'both': f'{name} >= {left} + {right} - 1',
                },
            )
        return name

    def scaled(self, x: str, b: str, product: ArithmeticNode, context: str) -> str:
        """The product variable of the bounded *x* and the binary *b*, its rows, and what it assumes of the bounds.

        ``z`` lies between ``L*b`` and ``U*b``, which holds it at 0 where ``b``
        is 0, and between ``x - U*(1-b)`` and ``x - L*(1-b)``, which holds it
        at ``x`` where ``b`` is 1. A bound of 0 makes its first row the bound
        ``z`` declares, so that row is left out.
        """
        factor = self.factors[x]
        self.no_value_outside(x, product, context)
        for side, bound in (('lower', factor.lower), ('upper', factor.upper)):
            if bound is None:
                msg = (
                    f"{context}: the product {product} multiplies '{x}' by the binary '{b}', and '{x}' declares no "
                    f"{side} bound, so no linear row holds the product at '{x}'. Declare bounds: {{{side}: ...}} on "
                    f"'{x}', a number or a parameter."
                )
                raise SchemaError(msg)
        lower, upper = factor.lower, factor.upper
        assert lower is not None and upper is not None, 'an open side was refused above'
        name = f'{x}{JOIN}{b}'
        dims, where = self.frame(x, b)
        bounds = {
            **({'lower': min(lower, 0.0)} if isinstance(lower, float) else {}),
            **({'upper': max(upper, 0.0)} if isinstance(upper, float) else {}),
        }
        entry: dict[str, object] = {
            'dims': dims,
            **({'where': where} if where else {}),
            **({'bounds': bounds} if bounds else {}),
            'description': f"'{x}' times the binary '{b}'",
        }
        if not self.declare(name, (x, b), product, entry):
            return name
        rows = {
            'off_upper': None if upper == 0.0 else f'{name} <= {_times(upper, b)}',
            'off_lower': None if lower == 0.0 else f'{name} >= {_times(lower, b)}',
            'on_upper': f'{name} <= {_less(x, lower, b)}',
            'on_lower': f'{name} >= {_less(x, upper, b)}',
        }
        assumed: tuple[str, ...] = ()
        if named := [bound for bound in dict.fromkeys((upper, lower)) if isinstance(bound, str)]:
            assumed = (f'{name}_bounded',)
            quoted = ' and '.join(f"'{bound}'" for bound in named)
            section(self.raw, 'assumptions')[assumed[0]] = AssumptionSpec(
                holds=' AND '.join(named),
                where=where,
                description=f"The rows of '{name}' multiply the binary '{b}' by {quoted}, so each needs a finite "
                f'value at every coordinate of the product. Attach a finite bound, or leave the coordinate out with '
                f"a where: on '{x}'.",
            ).model_dump(exclude_none=True)
        self.rows(name, dims, where, {suffix: row for suffix, row in rows.items() if row is not None}, assumed)
        return name

    def rows(
        self, name: str, dims: list[str], where: str | None, rows: dict[str, str], assumed: tuple[str, ...] = ()
    ) -> None:
        """Write the rows of the product variable *name*, and record each name it writes by kind."""
        constraints = section(self.raw, 'constraints')
        for suffix, expression in rows.items():
            constraints[f'{name}_{suffix}'] = {
                'dims': dims,
                **({'where': where} if where else {}),
                'expression': expression,
            }
        self.emitted[name] = (
            ('variable', (name,)),
            ('constraint', tuple(f'{name}_{suffix}' for suffix in rows)),
            ('assumption', assumed),
        )

    # -- names -----------------------------------------------------------------

    def check_names(self) -> None:
        """Refuse a product whose variable, rows or assumption the file already declares."""
        errors = [
            error
            for name, (left, right) in self.products.items()
            for error in collision_errors(
                self.spec, f"reformulate('binary_products') of '{left}' times '{right}'", self.emitted[name]
            )
        ]
        if errors:
            raise SchemaError('\n'.join(errors))


def _times(bound: float | str, b: str) -> str:
    """*b* times *bound*, a factor of 1 left out."""
    return b if bound == 1.0 else f'{_number(bound)} * {b}'


def _less(x: str, bound: float | str, b: str) -> str:
    """*x* less *bound* times ``1 - b``: the term left out where the bound is 0, and added where it is below 0."""
    if bound == 0.0:
        return x
    if isinstance(bound, float) and bound < 0:
        return f'{x} + {_number(-bound)} * (1 - {b})'
    return f'{x} - {_number(bound)} * (1 - {b})'


def _number(bound: float | str) -> str:
    """A bound as an expression writes it: a whole number without its fraction."""
    return bound if isinstance(bound, str) else str(NumberNode(bound))
