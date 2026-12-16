# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""The spec the tests build from, and the helpers that vary it."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mathspec._grammar import parse
from mathspec._resolution import Namespace, mask_of, resolve_condition_text, resolve_expression
from mathspec._syntax import ComparisonNode
from mathspec._validation import to_spec
from mathspec._yaml import parse_yaml, read_yaml
from mathspec.spec import Spec

if TYPE_CHECKING:
    from mathspec.program import Expression, Mask
import pytest

from mathspec.errors import LanguageError

EXAMPLES = Path(__file__).resolve().parent.parent / 'examples'

OPERATOR_PROBES = sorted((EXAMPLES / 'operators').glob('*.yaml'))
"""One construct per file; `tools/spec_math.py` renders the operator reference
from the same directory, so a probe added for the page is swept here too."""

SPECS = [path for path in sorted(EXAMPLES.rglob('*.yaml')) if not {'symbols', 'variants'} & set(path.parts)]
"""Every spec in the repository, the operator probes included. The symbol
tables under `examples/symbols/` and the patches under a `variants/` folder
are not specs and do not load as one."""

DISPATCH_MODEL: dict[str, Any] = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'generator': {'dtype': 'str'}},
    'parameters': {'p_max': {'dims': ['generator']}, 'cost': {'dims': ['generator']}, 'load': {'dims': ['snapshot']}},
    'variables': {'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {'balance': {'dims': ['snapshot'], 'expression': 'sum(p, over=generator) == load'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}
"""The shape of ``examples/dispatch.yaml`` as a dict a test can vary with
:func:`varied`: no ``where:``, the constraint named ``balance``, and short
names, so a test that prints it asserts on the math rather than on the
example's own vocabulary."""

SMALL_MODEL: dict[str, Any] = parse_yaml("""
dimensions: { g: { dtype: str, ordered: true }, h: { dtype: str, ordered: true } }
mappings: { g: { h: { dim: h } } }
parameters: { c: { dims: [g] }, k: { dims: [] }, flag: { dims: [g], dtype: bool }, tag: { dims: [g], dtype: str } }
variables: { p: { dims: [g] }, q: { dims: [g, h] }, r: { dims: [h] } }
""")
"""Two dimensions, a mapping between them, a numeric, a scalar, a boolean and a
label parameter, a variable on each frame — one entry of every kind
a rule can name, and no objective, so a test adds what it judges. `p` and `r`
share no dimension, which is what a rule about *different* dims needs."""

BUS_DIMS: dict[str, Any] = {'snapshot': {'dtype': 'int'}, 'bus': {'dtype': 'str'}}
"""The frame a bus balance runs over, and the balance itself: a fragment that
reads `injection` under `given:` and defines none of the injections."""
BUS_FRAME = ['snapshot', 'bus']
INJECTION = 'what the components put into a bus'
BALANCE: dict[str, Any] = {
    'dimensions': BUS_DIMS,
    'given': {'expressions': {'injection': {'dims': BUS_FRAME, 'description': INJECTION}}},
    'constraints': {'balance': {'dims': BUS_FRAME, 'expression': 'injection == 0'}},
}


def varied(base: dict[str, Any], **patch: Any) -> dict[str, Any]:
    """A deep copy of ``base`` with dotted paths replaced, missing parents created."""
    raw = copy.deepcopy(base)
    for path, value in patch.items():
        node = raw
        *parents, leaf = path.split('.')
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return raw


def sets_reversed(data: Any) -> Any:
    """*data* with every list or mapping that names a set reversed, at any depth."""
    if isinstance(data, list):
        return [sets_reversed(item) for item in data]
    if not isinstance(data, dict):
        return data
    return {key: _reversed_under(key, value) for key, value in data.items()}


def _reversed_under(key: str, value: Any) -> Any:
    """*value* reversed where *key* names a set, else searched on."""
    if key in ('dims', 'one_of', 'kwargs'):
        return _reversed(value)
    return sets_reversed(value)


def entries_reversed(data: dict[str, Any]) -> dict[str, Any]:
    """*data* with the entries of every section, and of each kind under ``given:``, in reverse order."""

    def backwards(section: Any) -> Any:
        return dict(reversed(section.items())) if isinstance(section, dict) else section

    return {
        key: {kind: backwards(entries) for kind, entries in value.items()} if key == 'given' else backwards(value)
        for key, value in data.items()
    }


def _reversed(value: Any) -> Any:
    """A list or a mapping in reverse order, and anything else as it is."""
    if isinstance(value, list):
        return value[::-1]
    if isinstance(value, dict):
        return dict(reversed(value.items()))
    return value


def section(markdown: str, title: str) -> str:
    """The body under ``#### title``, up to the next heading of that level."""
    _, found, after = markdown.partition(f'#### {title}\n')
    assert found, f'no section {title!r} printed'
    return after.split('\n#### ', 1)[0]


def spec_of(source: str | Path | dict[str, Any], **patch: Any) -> Spec:
    """A ``Spec`` from a YAML path, YAML text, or a raw dict, ``**patch`` applied by :func:`varied`."""
    raw = raw_of(source)
    return to_spec(varied(raw, **patch) if patch else raw)


def expanded(source: str | Path | dict[str, Any] | Spec, *kinds: Any, **patch: Any) -> Spec:
    """:func:`spec_of` with its formulations written out — what a consumer building rows reads from a model with a curve."""
    spec = source if isinstance(source, Spec) else spec_of(source, **patch)
    return spec.expand(*kinds)


def raw_of(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """The parsed mapping behind a path / YAML text / dict, unvalidated."""
    if isinstance(source, dict):
        return source
    return read_yaml(source) if isinstance(source, Path) else parse_yaml(source)


def expression_of(text: str, ns: Namespace, context: str) -> Expression:
    """Parse, expand and resolve one expression into its program tree, raising every problem at once as `to_spec` would."""
    errors: list[str] = []
    ast = parse(text)
    assert not isinstance(ast, ComparisonNode), 'a comparison is a constraint, which comparison_of reads'
    resolved = resolve_expression(ast, ns, context, errors)
    if errors:
        raise ns.error(errors)
    assert resolved is not None
    return resolved


def comparison_of(text: str, ns: Namespace, context: str) -> tuple[Expression, str, Expression]:
    """Parse, expand and resolve one comparison into its two program trees and the sense between them."""
    errors: list[str] = []
    ast = parse(text)
    assert isinstance(ast, ComparisonNode), 'a value is an expression, which expression_of reads'
    left, right = (resolve_expression(side, ns, context, errors) for side in (ast.left, ast.right))
    if errors:
        raise ns.error(errors)
    assert left is not None and right is not None
    return left, ast.op, right


def where_of(text: str | None, ns: Namespace, context: str, self_variable: str | None = None) -> Mask | None:
    """Parse and resolve one where string into the mask an entry carries, raising every problem at once."""
    errors: list[str] = []
    resolved = resolve_condition_text(text, ns, context, errors, self_variable)
    if errors:
        raise ns.error(errors)
    return mask_of(resolved)


BASE = raw_of("""
dimensions:
  snapshot: { dtype: int, ordered: true }
  generator: { dtype: str, ordered: true }
  bus: { dtype: str }
  zone: { dtype: str }
  gen_zone: { over: [generator, snapshot], missing: refused }
mappings:
  generator:
    bus: { dim: bus }
    gen_bz_bus: { dim: bus }
    zone: { dim: zone }
    b0: { dim: bus }
    b1: { dim: bus }
  snapshot: { bus: { dim: bus }, rep: { dim: snapshot } }
  gen_zone: { zone: { dim: zone } }
parameters:
  p_max: { dims: [generator] }
  cost: { dims: [generator] }
  load: { dims: [snapshot, bus] }
  zone_cap: { dims: [zone] }
  zone_load: { dims: [snapshot, zone] }
  bz: { dims: [bus, zone] }
  spinup: { dims: [generator], dtype: int }
  horizon: { dims: [snapshot], dtype: int }
  bus_lead: { dims: [bus], dtype: int }
variables: { p: { dims: [snapshot, generator], bounds: { lower: 0, upper: p_max } } }
constraints: { balance: { dims: [snapshot, bus], expression: "sum(p, over=generator, by=generator[bus]) == load" } }
objective: { sense: minimize, expression: sum(p * cost) }
""")
"""`fixtures.DISPATCH_MODEL` plus buses: a dim rule is mostly about an
expression carrying a dim its frame does not, which needs three dims to
state. `snap_bus` is over `snapshot` so it can partition the axis the
translations step along; `spinup` and `horizon` are the named amount that
obeys the position rules and the one that spans that axis; `bus_lead` is
over a dim `p` does not carry, so it is readable only through a `by=`."""


def base_spec(**overrides) -> Spec:
    return spec_of(BASE, **overrides)


def dims_of(expr: str) -> frozenset[str]:
    s = base_spec()
    return frozenset(expression_of(expr, Namespace(s), 't').dims)


def dims_with(expr: str, **overrides) -> frozenset[str]:
    s = base_spec(**overrides)
    return frozenset(expression_of(expr, Namespace(s), 't').dims)


MODEL = raw_of("""
dimensions:
  unit: {}
  port: {}
  bus: {}
  region: {}
  snapshot: { dtype: int, ordered: true }
  period: { dtype: int, ordered: true }
  connection: { over: [unit, port] }
  from_region: { alias: region }
  trade: { over: [from_region, region] }
  active: { over: [unit, period], missing: absent }
mappings: { connection: { bus: { dim: bus } } }
parameters:
  capacity: { dims: [unit] }
  rating: { dims: [unit, port] }
  tariff: { dims: [region] }
  load: { dims: [bus, snapshot] }
variables:
  flow: { dims: [connection, snapshot], bounds: { lower: 0 } }
  shipped: { dims: [trade], bounds: { lower: 0 } }
constraints:
  limit: { dims: [connection, snapshot], expression: "flow <= at(capacity, by=connection[unit])" }
  balance: { dims: [bus, snapshot], expression: "sum(flow, over=connection, by=connection[bus]) == load" }
""")
"""The example of #1011: `connection` lists (unit, port) pairs, `trade` lists
two regions through an alias, and `active` is a sparse set with an ordered member."""


FRAGMENT: dict[str, Any] = {
    'dimensions': {'unit': {}, 'port': {}, 'connection': {'over': ['unit', 'port']}},
    'variables': {'flow': {'dims': ['connection']}},
}


SHARED_MEMBER: dict[str, Any] = {
    'dimensions.assignment': {'over': ['unit', 'period']},
    'mappings.connection.spare': {'dim': 'unit'},
    'variables.sent': {'dims': ['connection']},
    'variables.on': {'dims': ['assignment']},
}
"""A second tuple dimension that shares `unit` with `connection`, and an entry over each."""


PAIRED: dict[str, Any] = varied(
    FRAGMENT,
    **{
        'dimensions.bus': {},
        'dimensions.period': {'dtype': 'int', 'ordered': True},
        'dimensions.snapshot': {'dtype': 'int', 'ordered': True},
        'dimensions.assignment': {'over': ['unit', 'period']},
        'mappings.snapshot.unit': {'dim': 'unit'},
        'variables.on': {'dims': ['assignment']},
        'variables.f': {'dims': ['connection', 'snapshot']},
    },
)
"""`connection` and `assignment` share `unit`; `f` steps along `snapshot`, which `snap_unit` sends to a unit."""


SPREAD: dict[str, Any] = varied(
    MODEL,
    **{
        'dimensions.assignment': {'over': ['unit', 'period']},
        'dimensions.side': {'alias': 'port'},
        'dimensions.link': {'over': ['unit', 'side']},
        'parameters.open': {'dims': ['connection'], 'dtype': 'bool'},
        'parameters.limit': {'dims': ['connection']},
        'variables.y': {'dims': ['assignment']},
        'variables.x': {'dims': ['connection', 'period']},
        'variables.w': {'dims': ['unit', 'port', 'snapshot']},
        'variables.on_link': {'dims': ['link']},
    },
)
"""Two dimensions with members that share `unit`, and entries over each and over the members."""


FLAT = raw_of("""
dimensions:
  unit: {}
  port: {}
  bus: {}
  area: {}
  snapshot: { dtype: int, ordered: true }
  connection: { over: [unit, port], missing: absent }
mappings:
  connection: { bus: { dim: bus }, backup: { dim: bus, missing: absent } }
  snapshot: { season: { dim: area } }
parameters: { load: { dims: [bus, snapshot] }, cap: { dims: [bus] } }
variables: { flow: { dims: [unit, port, snapshot], where: "connection[port, unit]", bounds: { lower: 0 } } }
constraints:
  balance: { dims: [bus, snapshot], expression: "sum(flow, over=[unit, port], by=connection[bus]) == load" }
""")
"""`flow` lists `unit` and `port` apart, and `connection` says which pairs exist."""


PAIRS = ['unit', 'port', 'snapshot']


FLEET = {
    'dimensions': {**BUS_DIMS, 'generator': {'dtype': 'str'}},
    'mappings': {'generator': {'bus': {'dim': 'bus'}}},
    'variables': {'gen_p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0}}},
    'given': {'expressions': {'injection': {'dims': BUS_FRAME}}},
    'expressions': {
        'generator_injection': {
            'expression': 'sum(gen_p, over=generator, by=generator[bus])',
            'description': 'what the generators put in',
            'adds_to': 'injection',
        }
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(gen_p)'},
}
"""A generator fleet: what it puts in is its term."""


DEMAND = {
    'dimensions': BUS_DIMS,
    'parameters': {'load': {'dims': BUS_FRAME}},
    'given': {'expressions': {'injection': {'dims': BUS_FRAME}}},
    'expressions': {'demand_injection': {'expression': '-load', 'adds_to': 'injection'}},
}
"""A demand, subtracting what it draws."""


def small_spec(**patch) -> Spec:
    return to_spec(varied(SMALL_MODEL, **patch))


def refusal_of(model: dict[str, Any] = SMALL_MODEL, **patch: Any) -> str:
    """The message `to_spec` refuses *model* patched with — and it has to refuse."""
    with pytest.raises(LanguageError) as caught:
        to_spec(varied(model, **patch))
    return str(caught.value)


CASED_BASE = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'generator': {}},
    'parameters': {'p_max': {'dims': ['generator']}, 'load': {'dims': ['snapshot']}},
    'variables': {'p': {'dims': ['snapshot', 'generator']}},
}
"""A model with room for a cased expression: two dimensions, so an arm can be
narrower than the frame, and a variable, so an arm can reach one."""


OPENING = {'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max'}}
"""The one region of a quantity whose `otherwise` carries everything else."""


def headroom_of(entry: dict[str, Any]) -> dict[str, Any]:
    """`CASED_BASE` with *entry* as its one named expression, `headroom`."""
    return {**copy.deepcopy(CASED_BASE), 'expressions': {'headroom': entry}}


def cased(cases: dict[str, Any] | None = None, **entry: Any) -> dict[str, Any]:
    """`_headroom` over a cased entry: `OPENING` or *cases*, an `otherwise:` of 0, and *entry* on top."""
    return headroom_of(
        {'dims': ['snapshot', 'generator'], 'cases': OPENING if cases is None else cases, 'otherwise': 0, **entry}
    )


MASKED_PAIR = {
    'dimensions.pair': {'over': ['g', 'h'], 'missing': 'absent'},
    'parameters.w': {'dims': ['g', 'h'], 'where': 'pair[g, h]', 'missing': 1},
}
"""A parameter over the pairs of `g` and `h` that a dimension with members lists, with a fill."""


UP = {
    'dimensions': {'kind': {'one_of': ['x', 'y']}, 'tech': {}},
    'mappings': {'tech': {'kind': {'dim': 'kind'}, 'parent': {'dim': 'tech'}}},
    'variables': {'p': {'dims': ['tech']}},
    'constraints': {'c': {'dims': ['tech'], 'expression': 'p >= e'}},
}


def up_model(fill: dict[str, Any], otherwise: Any, a: str, b: str) -> dict[str, Any]:
    """`_UP` with `cap` read per label of `tech[kind]`, and cases `a` and `b` over `tech`."""
    cases = {'a': {'when': a, 'expression': 1}, 'b': {'when': b, 'expression': 2}}
    return varied(
        UP,
        **{
            'parameters.cap': {'dims': ['tech'], 'missing': {'by': 'tech[kind]', 'fill': fill, 'otherwise': otherwise}},
            'expressions.e': {'dims': ['tech'], 'cases': cases, 'otherwise': 0},
        },
    )


TWO_SETS = raw_of("""
dimensions:
  unit: {}
  port: {}
  period: {}
  region: {}
  connection: { over: [unit, port] }
  assignment: { over: [unit, period] }
variables: { sent: { dims: [connection] }, busy: { dims: [assignment] }, z: { dims: [unit, port, period] } }
mappings: { unit: { region: { dim: region } } }
parameters: { price: { dims: [region] }, cost: { dims: [connection] } }
""")
"""A unit with ports and periods, a set of each pair, a variable over each set, `z` over the whole frame, and a
price looked up at the region of each unit."""


PLACED = raw_of("""
dimensions: { generator: {}, period: {}, zone: {}, bus: {}, placement: { over: [generator, period] } }
mappings: { placement: { zone: { dim: zone } } }
parameters: { price: { dims: [zone, period] }, limit: { dims: [zone] }, size: { dims: [generator] } }
variables:
  built: { dims: [placement] }
  p: { dims: [generator, period], where: "placement[generator, period]" }
  sold: { dims: [generator, period, zone] }
""")
"""A dimension with members and a mapping, and entries over the dimension and over its members."""


SMALL_SPEC = spec_of(SMALL_MODEL)


def small_expression(text: str):
    return expression_of(text, Namespace(SMALL_SPEC), 'test')


def probe_constraint(expression: str, dims: list[str]) -> dict[str, Any]:
    return {'constraints.probe': {'dims': dims, 'expression': expression}}


H_LABELS = {'dimensions.h.one_of': ['north', 'south']}
"""The labels of `h`, which a `fill:` is checked against."""

MISSING_BY_H = {'by': 'g[h]', 'fill': {'north': 0, 'south': -1}, 'otherwise': 1}
"""A `missing:` read by `g[h]`, with a value per label of `h`."""


LOOKUPS: dict[str, Any] = varied(
    FLAT,
    **{
        'parameters.tariff': {'dims': ['bus', 'unit']},
        'parameters.kind': {'dims': ['bus', 'unit'], 'dtype': 'str'},
        'parameters.rating': {'dims': ['unit', 'port']},
        'parameters.size': {'dims': ['unit']},
    },
)
"""`FLAT` with operands over a member of `connection`, over both, and over none."""


def lookup_cases(first: str, second: str) -> dict[str, Any]:
    """`LOOKUPS` with an expression of two cases: one reads *first* through `connection[bus]`, one holds *second*."""
    cases = {
        'a': {'when': f'at({first}, by=connection[bus])', 'expression': 'flow'},
        'b': {'when': second, 'expression': '2 * flow'},
    }
    return varied(LOOKUPS, **{'expressions.e': {'dims': PAIRS, 'cases': cases, 'otherwise': '0'}})


def flat_probe(expression: str, dims: list[str], **keys: Any) -> dict[str, Any]:
    """`FLAT` with a constraint `probe` over *dims*, of *expression* and any other *keys*."""
    return varied(FLAT, **{'constraints.probe': {'dims': dims, 'expression': expression, **keys}})


SUPPLY = raw_of("""
description: "A fleet of generators, each on one port."
dimensions: { snapshot: { dtype: int }, port: { dtype: str }, generator: { dtype: str } }
mappings: { generator: { port: { dim: port } } }
given: { variables: { flow: { dims: [snapshot, port], description: what a port puts into its bus } } }
parameters: { gen_cost: { dims: [generator] }, gen_p_max: { dims: [generator] } }
variables: { gen_p: { dims: [snapshot, generator], bounds: { lower: 0, upper: gen_p_max } } }
constraints: { gen_injects: { dims: [snapshot, generator], expression: "at(flow, by=generator[port]) == gen_p" } }
objective: { sense: minimize, expression: sum(gen_p * gen_cost) }
""")


SURFACE = {
    'dimensions': {'snapshot': {'dtype': 'int'}, 'port': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
    'mappings': {'port': {'bus': {'dim': 'bus'}}},
    'variables': {'flow': {'dims': ['snapshot', 'port'], 'bounds': {'lower': -1000, 'upper': 1000}}},
    'constraints': {'balance': {'dims': ['snapshot', 'bus'], 'expression': 'sum(flow, over=port, by=port[bus]) == 0'}},
}


LAYER = raw_of("""
description: A carbon cap laid over a model that already exists.
dimensions: { snapshot: { dtype: int }, bus: { dtype: str } }
given:
  variables: { p: { dims: [snapshot, bus] } }
  constraints: { balance: { dims: [snapshot, bus], description: the host clears each bus } }
parameters: { rate: { dims: [bus] } }
constraints: { cap: { dims: [], expression: sum(p * rate) <= 100 } }
expressions: { price: { expression: dual(balance) } }
""")
"""A layer over a model this language never sees: it reads a column and the
dual of a row family, and adds one constraint of its own."""


PRICED = raw_of("""
dimensions: { snapshot: { dtype: int }, generator: { dtype: str } }
given:
  parameters:
    gen_cost: { dims: [generator], description: what one unit of output costs }
    gen_on: { dims: [generator], dtype: bool }
  variables: { gen_p: { dims: [snapshot, generator] } }
parameters: { weight: { dims: [snapshot] } }
objective: { sense: minimize, expression: sum(gen_p * gen_cost * weight) }
constraints: { off_units_idle: { dims: [snapshot, generator], where: not gen_on, expression: gen_p <= 0 } }
""")
"""A cost file: it reads the fleet's output and its price, and declares
neither. The price is data the fleet file declares."""


INJECTOR = {
    'dimensions': {'snapshot': {'dtype': 'int'}, 'bus': {'dtype': 'str'}, 'generator': {'dtype': 'str'}},
    'mappings': {'generator': {'bus': {'dim': 'bus'}}},
    'parameters': {'load': {'dims': ['snapshot', 'bus']}},
    'variables': {'gen_p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0}}},
    'expressions': {'injection': {'expression': 'sum(gen_p, over=generator, by=generator[bus]) - load'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(gen_p)'},
}
"""A component file that defines the injection."""


KWARG = raw_of("""
dimensions:
  snapshot: { dtype: int, ordered: true }
  bus: { dtype: str }
  generator: { dtype: str }
mappings:
  generator:
    bus: { dim: bus }
parameters:
  load: { dims: [snapshot] }
variables:
  p: { dims: [snapshot, generator] }
constraints:
  c: { dims: [snapshot], expression: p <= 1 }
""")
"""A model whose operators take a dimension by keyword, so a row can misspell one."""

EDGES = raw_of("""
dimensions:
  t: { dtype: int, ordered: true }
  g: { dtype: str, ordered: true }
parameters:
  cap: { dims: [g] }
  lead: { dims: [g], dtype: int }
variables:
  p: { dims: [t, g], bounds: { lower: 0, upper: 1 } }
constraints:
  k: { dims: [t, g], expression: p <= 1 }
""")
"""A model whose `shift` and `sum_back` read an edge, an offset and a window along two ordered dimensions."""
