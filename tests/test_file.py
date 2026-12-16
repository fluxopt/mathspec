# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT


"""`docs/reference/language/file.md`, File shape: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import copy
import importlib
from typing import TYPE_CHECKING

import pytest
import yaml
from pydantic import ValidationError

import mathspec._yaml as _yaml_module
import mathspec.spec as spec_module
from mathspec import advice, merge, override, rename, to_markdown, to_spec, typeset
from mathspec._typesetting import FORMATS
from mathspec._yaml import read_yaml
from mathspec.errors import LanguageError, SchemaError
from tests.fixtures import (
    BALANCE,
    DISPATCH_MODEL,
    raw_of,
    section,
    small_spec,
    varied,
)

if TYPE_CHECKING:
    from pathlib import Path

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


DEMAND = raw_of("""
dimensions: { snapshot: { dtype: int }, port: { dtype: str }, demand: { dtype: str } }
mappings: { demand: { port: { dim: port } } }
given: { variables: { flow: { dims: [snapshot, port] } } }
parameters: { dem_load: { dims: [snapshot, demand] } }
constraints: { dem_withdraws: { dims: [snapshot, demand], expression: "at(flow, by=demand[port]) == -dem_load" } }
""")


LIBRARY = [SURFACE, SUPPLY, DEMAND]


#: The objective of a composed cost model, set by one file and read off a sum
#: the other files add a term each to (#801).
OBJECTIVE = {
    'given': {'expressions': {'total_cost': {'dims': [], 'description': 'what the system costs'}}},
    'objective': {'sense': 'minimize', 'expression': 'total_cost'},
}


def _priced(name: str) -> dict[str, object]:
    """A fragment that builds *name* and adds what it costs to `total_cost`."""
    return {
        'dimensions': {name: {'dtype': 'str'}},
        'parameters': {f'{name}_cost': {'dims': [name]}},
        'variables': {f'{name}_p': {'dims': [name], 'bounds': {'lower': 0}}},
        'given': {'expressions': {'total_cost': {'dims': []}}},
        'expressions': {f'{name}_spend': {'expression': f'sum({name}_p * {name}_cost)', 'adds_to': 'total_cost'}},
    }


GENERATOR, STORE = _priced('generator'), _priced('store')


def _mapped(missing: str | None) -> dict[str, object]:
    """A fragment that declares only `port[bus]`, with *missing* written, or no `missing:` where it is ``None``."""
    mapping = {'dim': 'bus'} | ({} if missing is None else {'missing': missing})
    return {'dimensions': {'port': {'dtype': 'str'}, 'bus': {'dtype': 'str'}}, 'mappings': {'port': {'bus': mapping}}}


def _written(folder: Path, fragments: list[dict[str, object]]) -> list[Path]:
    """Each of *fragments* written as a file of its own, in the order given."""
    paths = [folder / f'{n}.yaml' for n in range(len(fragments))]
    for path, fragment in zip(paths, fragments, strict=True):
        path.write_text(yaml.safe_dump(fragment), encoding='utf-8')
    return paths


#: A patch that adds what it needs and a constraint that reads it, so the
#: composed spec is one `to_spec` accepts rather than only one that lays.
CARBON = {
    'parameters': {'co2': {'dims': ['generator']}},
    'constraints': {'co2_cap': {'dims': [], 'expression': 'sum(p * co2) <= 100'}},
}


#: A base that reads a solved spec: one given column, one given constraint and
#: an expression over the constraint, so a patch to `given:` is checked by
#: `to_spec` rather than only laid.
GIVEN_BASE = {
    'dimensions': {'g': {'dtype': 'str'}},
    'given': {'variables': {'p': {'dims': ['g']}}, 'constraints': {'cap': {'dims': ['g']}}},
    'expressions': {'price': {'expression': 'dual(cap)'}},
}


#: `DISPATCH_MODEL` with no objective, for the patches that ask about one.
FEASIBILITY = {k: v for k, v in DISPATCH_MODEL.items() if k != 'objective'}


#: A fragment that reads `flow` over `port` alone, and loads so: it only
#: declares what it reads.
PORTS_ONLY = {
    'dimensions': {'snapshot': {'dtype': 'int'}, 'port': {'dtype': 'str'}},
    'given': {'variables': {'flow': {'dims': ['port']}}},
}


#: A layer over a model this language never sees: it reads a column and the
#: dual of a row family, and adds one constraint of its own.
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


#: `port` is named by nothing but the given column's frame, and `bus` by
#: nothing but the given row family's, so each is in use only through an
#: entry this file does not build.
REACHED_ONLY_BY_A_GIVEN_FRAME = {
    'dimensions': {'g': {'dtype': 'str'}, 'port': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
    'given': {'variables': {'flow': {'dims': ['port']}}, 'constraints': {'balance': {'dims': ['bus']}}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}}},
    'constraints': {'tie': {'dims': ['g'], 'expression': 'p >= sum(flow, over=port)'}},
    'expressions': {'price': {'expression': 'dual(balance)'}},
}


#: A cost file: it reads the fleet's output and its price, and declares
#: neither. The price is data the fleet file declares.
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


#: The fleet file, which declares the data `PRICED` reads.
FLEET = raw_of("""
dimensions: { snapshot: { dtype: int }, generator: { dtype: str } }
parameters:
  gen_cost: { dims: [generator] }
  gen_on: { dims: [generator], dtype: bool }
  gen_p_max: { dims: [generator] }
variables: { gen_p: { dims: [snapshot, generator], bounds: { lower: 0, upper: gen_p_max } } }
""")


#: A component file that defines the injection.
INJECTOR = {
    'dimensions': {'snapshot': {'dtype': 'int'}, 'bus': {'dtype': 'str'}, 'generator': {'dtype': 'str'}},
    'mappings': {'generator': {'bus': {'dim': 'bus'}}},
    'parameters': {'load': {'dims': ['snapshot', 'bus']}},
    'variables': {'gen_p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0}}},
    'expressions': {'injection': {'expression': 'sum(gen_p, over=generator, by=generator[bus]) - load'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(gen_p)'},
}


#: An injector whose output does not vary by snapshot: its injection is over `bus` alone.
FLAT_INJECTOR = {
    'dimensions': {'bus': {'dtype': 'str'}, 'generator': {'dtype': 'str'}},
    'mappings': {'generator': {'bus': {'dim': 'bus'}}},
    'variables': {'gen_p': {'dims': ['generator'], 'bounds': {'lower': 0}}},
    'expressions': {'injection': {'expression': 'sum(gen_p, over=generator, by=generator[bus])'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(gen_p)'},
}


#: One class written over placeholder names: the `unit` dimension and the
#: `unit_` entries. Every place a name can stand appears once.
UNIT = raw_of(r"""
dimensions: { snapshot: { dtype: int, ordered: true }, unit: { dtype: str }, bus: { dtype: str } }
mappings: { unit: { bus: { dim: bus }, bus0: { dim: bus } } }
given: { expressions: { total_cost: { dims: [] } } }
parameters:
  unit_p_max: { dims: [unit], description: the most a unit_p reaches }
  unit_cost: { dims: [snapshot, unit], dtype: float }
conditions: { unit_on: { condition: unit_p_max > 0 } }
variables: { unit_p: { dims: [snapshot, unit], where: unit_on, bounds: { lower: 0, upper: unit_p_max } } }
expressions:
  unit_spend: { expression: sum(unit_p * unit_cost), adds_to: total_cost }
  unit_previous:
    dims: [snapshot, unit]
    cases: { unit_p: { when: position(snapshot) == 0, expression: 0 } }
    otherwise: "shift(unit_p, along=snapshot, offset=1)"
  unit_at_bus: "sum(unit_p, over=unit, by=unit[bus])"
  unit_at_end: "sum(unit_p, over=unit, by=unit[bus0])"
constraints:
  unit_ramp: { dims: [snapshot, unit], expression: "unit_p - unit_previous\n<= unit_twice(unit_p_max)" }
assumptions: { unit_bounded: { holds: unit_p_max < 1000, where: unit_on } }
macros:
  unit_twice: { args: [unit_p], template: 2 * unit_p }
  unit_scaled: { args: [x], template: x * unit_cost }
""")


#: The placeholder names, as a class takes them.
PLACEHOLDERS = (
    *(name for section in ('parameters', 'conditions', 'variables', 'expressions') for name in UNIT[section]),
    'unit_ramp',
    'unit_bounded',
    'unit_twice',
    'unit_scaled',
)


def _as(prefix: str, dim: str) -> dict[str, str]:
    """The map that gives the placeholder class the names of one class."""
    return {'unit': dim} | {name: f'{prefix}{name.removeprefix("unit")}' for name in PLACEHOLDERS}


AS_GENERATOR = _as('Generator', 'generator')


AS_LINK = _as('Link', 'link')


#: The objective the classes add their cost to.
COST = {
    'given': {'expressions': {'total_cost': {'dims': []}}},
    'objective': {'sense': 'minimize', 'expression': 'total_cost'},
}


SWAP = {'unit_p_max': 'unit_cost', 'unit_cost': 'unit_p_max'}


def _ordered(fragment: dict[str, object]) -> dict[str, object]:
    """*fragment* with ``snapshot`` declared ordered."""
    return {**fragment, 'dimensions': {**fragment['dimensions'], 'snapshot': {'dtype': 'int', 'ordered': True}}}


#: Every kind of thing a spec holds: an entry, a field two levels down, a list,
#: a section, the given sections, the cases of an expression, and a mapping
#: under its subject.
_PROBED = {
    **DISPATCH_MODEL,
    'mappings': {'generator': {'backup': {'dim': 'generator'}}},
    'expressions': {
        'price': {
            'dims': ['generator'],
            'cases': {'cheap': {'when': 'cost < 1', 'expression': 'cost'}},
            'otherwise': '2 * cost',
        }
    },
}


MODEL = """dimensions:
  snapshot: {dtype: int}
  generator: {dtype: str}
parameters:
  cost: {dims: [generator]}
variables:
  p:
    dims: [snapshot, generator]
    where: "cost > 0"
    bounds: {lower: 0, upper: 100}
constraints:
  balance:
    dims: [snapshot]
    expression: sum(p, over=generator) == 5
objective:
  expression: sum(p * cost)
"""


def _write(tmp_path, text, name='m.yaml'):
    path = tmp_path / name
    path.write_text(text)
    return path


_BOOLISH = ['no', 'se', 'on', 'off', 'yes', 'n', 'y']


_BOOLISH_DIMS = 'dimensions:\n' + ''.join(f'  {name}: {{dtype: str}}\n' for name in _BOOLISH)


#: One document per rule this module owns, plus the two 1.1 coercions it keeps
#: on purpose — what the two scanners have to agree about.
_EVERY_RULE = (
    _BOOLISH_DIMS
    + 'flags: {a: true, b: false}\n'
    + 'kept: {stamp: 2024-01-01, sexagesimal: 12:30}\n'
    + 'merged:\n  base: &b {dtype: int}\n  use:\n    <<: *b\n    dtype: str\n'
    + 'nested: [{a: 1}, [2, 3], null, 4.5, "quoted"]\n'
)


class TestContract:
    @pytest.mark.parametrize(
        ('patch', 'says'),
        [
            pytest.param(
                {'constraints': {'balnce': {'dims': ['snapshot']}}}, "Did you mean 'balance'?", id='a-near-miss'
            ),
            pytest.param(
                {'constraints': {'co2_cap': {'dims': []}}}, 'a constraint needs `expression`', id='short-of-a-field'
            ),
            pytest.param(
                {'parameters': {'co2': {'dtype': 'float'}}}, 'a parameter needs `dims`', id='short-of-its-frame'
            ),
            pytest.param(
                {'expressions': {'spend': {'dims': ['snapshot']}}},
                'has neither `expression:` nor `cases:`',
                id='short-of-what-it-says',
            ),
            pytest.param(
                {'given': {'variables': {'flow': {'domain': 'binary'}}}},
                'a given variable needs `dims`',
                id='a-given-column-short-of-its-frame',
            ),
        ],
    )
    def test_a_partial_entry_that_lands_on_nothing_is_refused(self, patch, says):
        with pytest.raises(LanguageError, match=r'does not declare') as raised:
            override(DISPATCH_MODEL, [patch])
        assert says in str(raised.value), 'the refusal says what the entry is short of, or what it nearly named'

    @pytest.mark.parametrize(
        'restated',
        [
            pytest.param({'dtype': 'int', 'ordered': False}, id='written-false'),
            pytest.param({'ordered': False}, id='false-alone'),
            pytest.param({'ordered': None}, id='null'),
        ],
    )
    def test_a_patch_that_says_a_dimension_is_not_ordered_is_refused(self, restated):
        with pytest.raises(LanguageError, match=r"says the dimension 'snapshot' is not ordered") as raised:
            override(DISPATCH_MODEL, [{'dimensions': {'snapshot': restated}}])
        assert 'Leave `ordered` out of the patch' in str(raised.value), 'the refusal names the rewrite'

    @pytest.mark.parametrize(
        ('patch', 'says'),
        [
            pytest.param(
                {'dimensions': {'snapshot': {'dtype': 'str'}}},
                'Restate the dimension as its base declares it',
                id='declared-as-something-else',
            ),
            pytest.param(
                {'dimensions': {'snapshot': {}}},
                'a field the patch leaves out reads as its default',
                id='restated-in-part',
            ),
            pytest.param(
                {'dimensions': {'snapshot': None}}, 'remove the entries written over it one at a time', id='removed'
            ),
        ],
    )
    def test_a_patch_that_rewrites_a_dimension_is_refused(self, patch, says):
        with pytest.raises(LanguageError) as raised:
            override(DISPATCH_MODEL, [patch])
        assert says in str(raised.value), 'the refusal names the rewrite rather than only what is wrong'

    def test_a_given_expression_prints_under_the_given_heading(self):
        given = section(to_markdown(BALANCE), 'Given')
        assert '`injection`' in given
        assert 'an expression another file defines' in given, 'the legend says what kind of thing the file reads'

    @pytest.mark.parametrize(
        ('where', 'expected'),
        [
            pytest.param(lambda s: list(s['dimensions']), ['bus', 'generator', 'snapshot'], id='dimension'),
            pytest.param(lambda s: s['mappings']['generator']['bus'], {'dim': 'bus'}, id='mapping-under-its-subject'),
            pytest.param(
                lambda s: s['mappings']['generator']['bus0'], {'dim': 'bus'}, id='mapping-named-after-no-dimension'
            ),
            pytest.param(lambda s: s['parameters']['Generator_cost']['dims'], ['generator', 'snapshot'], id='dims'),
            pytest.param(lambda s: s['variables']['Generator_p']['where'], 'Generator_on', id='where'),
            pytest.param(lambda s: s['variables']['Generator_p']['bounds']['upper'], 'Generator_p_max', id='bound'),
            pytest.param(lambda s: s['expressions']['Generator_spend']['adds_to'], 'total_cost', id='kept-adds-to'),
            pytest.param(
                lambda s: s['macros']['Generator_scaled']['template'], 'x * Generator_cost', id='macro-template'
            ),
            pytest.param(
                lambda s: s['expressions']['Generator_previous']['otherwise'],
                'shift(Generator_p, along=snapshot, offset=1)',
                id='call',
            ),
            pytest.param(
                lambda s: s['expressions']['Generator_at_bus'],
                'sum(Generator_p, over=generator, by=generator[bus])',
                id='one-line-expression',
            ),
            pytest.param(
                lambda s: s['expressions']['Generator_at_end'],
                'sum(Generator_p, over=generator, by=generator[bus0])',
                id='mapping-not-renamed',
            ),
            pytest.param(
                lambda s: s['constraints']['Generator_ramp']['expression'],
                'Generator_p - Generator_previous\n<= Generator_twice(Generator_p_max)',
                id='layout-kept',
            ),
            pytest.param(
                lambda s: s['assumptions']['Generator_bounded']['holds'], 'Generator_p_max < 1000', id='assumption'
            ),
            pytest.param(
                lambda s: s['parameters']['Generator_p_max']['description'],
                'the most a unit_p reaches',
                id='description',
            ),
            pytest.param(lambda s: list(s['expressions']['Generator_previous']['cases']), ['unit_p'], id='case-label'),
            pytest.param(
                lambda s: s['macros']['Generator_twice'],
                {'args': ['unit_p'], 'template': '2 * unit_p'},
                id='macro-formal',
            ),
        ],
    )
    def test_a_name_is_renamed_wherever_the_spec_writes_it(self, where, expected):
        assert where(rename(UNIT, AS_GENERATOR).to_dict()) == expected

    def test_a_name_that_is_also_a_column_of_a_mapping_is_refused(self):
        spec = {
            'dimensions': {'line': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
            'mappings': {'line': {'bus0': {'dim': 'bus'}, 'bus1': {'dim': 'bus'}}},
            'parameters': {'bus0': {'dims': ['bus']}},
            'variables': {'flow': {'dims': ['line']}},
            'expressions': {'sent': 'sum(flow, over=line, by=line[bus0])'},
        }
        with pytest.raises(LanguageError, match=r"'bus0' is also a mapping of 'line'"):
            rename(spec, {'bus0': 'price'})

    def test_a_one_line_text_is_told_to_end_with_a_newline(self):
        with pytest.raises(FileNotFoundError, match='End YAML text with a newline'):
            to_spec('{dimensions: {t: {dtype: int}}}')


class TestRefusals:
    def test_a_fragment_that_does_not_load_on_its_own_is_refused(self):
        unread = {key: value for key, value in SUPPLY.items() if key != 'given'}
        with pytest.raises(LanguageError, match=r"fragment '#2' does not load on its own") as raised:
            merge([SURFACE, unread, DEMAND])
        assert "'flow' not found" in str(raised.value), "the fragment's own refusal follows, so the fix is named"

    @pytest.mark.parametrize(
        ('fragments', 'says'),
        [
            pytest.param(
                [SUPPLY, {**DEMAND, 'parameters': {**DEMAND['parameters'], 'gen_cost': {'dims': ['demand']}}}],
                'two rows of a dimension',
                id='one-name-declared-twice',
            ),
            pytest.param(
                [SUPPLY, {**DEMAND, 'dimensions': {**DEMAND['dimensions'], 'snapshot': {'dtype': 'str'}}}],
                'give one of them a name of its own',
                id='one-dimension-described-two-ways',
            ),
        ],
    )
    def test_fragments_that_disagree_are_refused(self, fragments, says):
        with pytest.raises(LanguageError) as raised:
            merge(fragments)
        message = str(raised.value)
        assert says in message, 'the refusal names the rewrite rather than only what is wrong'
        assert "'#1'" in message and "'#2'" in message, 'a disagreement names both fragments by their place in the list'

    @pytest.mark.parametrize(
        'fragments',
        [
            pytest.param([SURFACE, _mapped('absent')], id='refused-against-absent'),
            pytest.param([_mapped('absent'), SURFACE], id='absent-against-refused'),
        ],
    )
    def test_two_fragments_that_read_a_missing_key_apart_are_refused(self, fragments):
        with pytest.raises(LanguageError, match=r"say different things about the mapping 'port\[bus\]'") as raised:
            merge(fragments)
        assert 'Make the two identical' in str(raised.value), 'the refusal names the rewrite'

    @pytest.mark.parametrize(
        'fragments',
        [
            pytest.param(
                [SURFACE, SUPPLY, {**DEMAND, 'objective': {'sense': 'minimize', 'expression': 'sum(dem_load)'}}],
                id='two-objectives',
            ),
            pytest.param(
                [SUPPLY, {**DEMAND, 'objective': {'sense': 'maximize', 'expression': 'sum(dem_load)'}}],
                id='two-objectives-that-run-opposite-ways',
            ),
            pytest.param(
                [OBJECTIVE, GENERATOR, {**STORE, 'objective': {'sense': 'minimize', 'expression': 'total_cost'}}],
                id='an-objective-on-a-sum-and-one-more',
            ),
        ],
    )
    def test_two_fragments_that_set_the_objective_are_refused(self, fragments):
        with pytest.raises(LanguageError, match=r'both set the objective') as raised:
            merge(fragments)
        message = str(raised.value)
        assert 'given: expressions:' in message and '`adds_to:`' in message, 'the refusal names the rewrite'
        first, second = [i for i, f in enumerate(fragments, 1) if 'objective' in f]
        assert f"'#{first}'" in message and f"'#{second}'" in message, 'both fragments that set it are named'

    def test_fragments_written_against_two_language_versions_are_refused(self, monkeypatch):
        monkeypatch.setattr(spec_module, 'SUPPORTED_VERSIONS', (0, 1))
        with pytest.raises(LanguageError, match=r'Write every fragment against the same version') as raised:
            merge([{**SUPPLY, 'version': 0}, {**DEMAND, 'version': 1}])
        assert "'#1' says 0" in str(raised.value) and "'#2' says 1" in str(raised.value), 'both are named'

    @pytest.mark.parametrize(
        'verb', [pytest.param(merge, id='merge'), pytest.param(lambda p: override(p, p), id='override')]
    )
    def test_one_path_where_a_list_is_asked_for_is_refused(self, tmp_path, verb):
        path = str(_written(tmp_path, [SURFACE])[0])
        with pytest.raises(TypeError, match=r'this is one path') as raised:
            verb(path)
        assert f'[{path!r}]' in str(raised.value), 'the refusal names the rewrite, which is a list of the one path'

    def test_a_stale_removal_is_refused(self):
        with pytest.raises(LanguageError, match=r"'balnce'.*does not declare.*Did you mean 'balance'\?"):
            override(DISPATCH_MODEL, [{'constraints': {'balnce': None}}])

    @pytest.mark.parametrize(
        'restated', [pytest.param({}, id='no-field'), pytest.param({'dim': 'snapshot'}, id='another-dimension')]
    )
    def test_a_patch_that_restates_a_mapping_apart_is_refused_with_the_rewrite(self, restated):
        with pytest.raises(LanguageError, match=r"patch '#1' declares the mapping 'port\[bus\]'") as raised:
            override(SURFACE, [{'mappings': {'port': {'bus': restated}}}])
        assert 'Restate the mapping as its base declares it' in str(raised.value), 'the refusal names the rewrite'

    def test_a_misspelled_key_in_a_restated_mapping_names_the_key_it_meant(self):
        with pytest.raises(SchemaError, match=r"unknown key 'dmi' in a mapping entry. Did you mean 'dim'\?"):
            override(SURFACE, [{'mappings': {'port': {'bus': {'dmi': 'bus'}}}}])

    def test_a_patch_adds_a_mapping_and_removes_none(self):
        added = override(SURFACE, [{'dimensions': {'zone': {}}, 'mappings': {'port': {'zone': {'dim': 'zone'}}}}])
        assert sorted(added.mappings['port']) == ['bus', 'zone'], 'a patch declares a mapping its base lacks'
        with pytest.raises(LanguageError, match=r"removes the mapping 'port\[bus\]', which a patch cannot change"):
            override(SURFACE, [{'mappings': {'port': {'bus': None}}}])

    @pytest.mark.parametrize(
        'patch',
        [
            pytest.param({'constraints': None}, id='an-owned-section'),
            pytest.param({'dimensions': None}, id='a-shared-section'),
            pytest.param({'given': {'variables': None}}, id='one-kind-of-given'),
        ],
    )
    def test_a_whole_section_set_to_null_is_refused(self, patch):
        with pytest.raises(LanguageError, match=r'removes nothing') as raised:
            override(DISPATCH_MODEL, [patch])
        assert 'one at a time' in str(raised.value), 'the refusal names the rewrite, which is one null per entry'

    @pytest.mark.parametrize(
        ('patch', 'says'),
        [
            pytest.param(
                {'objective': None}, "Delete 'objective: null' from the patch", id='removing-one-that-is-not-there'
            ),
            pytest.param(
                {'objective': {'sense': 'maximize'}},
                'an objective needs `expression`',
                id='editing-one-that-is-not-there',
            ),
        ],
    )
    def test_an_objective_a_base_does_not_declare_is_refused(self, patch, says):
        with pytest.raises(LanguageError, match=r'does not declare') as raised:
            override(FEASIBILITY, [patch])
        assert says in str(raised.value)

    def test_a_base_that_does_not_load_is_refused_though_a_patch_would_fix_it(self):
        model = {**DISPATCH_MODEL, 'parameters': {k: v for k, v in DISPATCH_MODEL['parameters'].items() if k != 'cost'}}
        with pytest.raises(LanguageError, match=r"'cost' not found"):
            override(model, [{'parameters': {'cost': {'dims': ['generator']}}}])

    def test_what_a_program_reads_is_frozen_like_what_it_builds(self):
        program = to_spec(SUPPLY).program
        with pytest.raises(TypeError, match='does not support item assignment'):
            program.given.variables['p'] = program.given.variables['flow']

    @pytest.mark.parametrize(
        'misread',
        [
            pytest.param(PORTS_ONLY, id='another-frame'),
            pytest.param(
                {**SUPPLY, 'given': {'variables': {'flow': {'dims': ['snapshot', 'port'], 'domain': 'binary'}}}},
                id='another-domain',
            ),
        ],
    )
    def test_a_given_entry_that_disagrees_with_the_introducer_is_refused(self, misread):
        with pytest.raises(
            LanguageError, match=r'Restate the dims as .* declares them, or leave the field out'
        ) as raised:
            merge([SURFACE, misread])
        message = str(raised.value)
        assert "'#2'" in message and "'#1'" in message, 'both sides of a disagreement are named'

    def test_two_fragments_must_read_one_column_the_same_way(self):
        with pytest.raises(LanguageError, match=r'say different things about the given variable'):
            merge([SUPPLY, PORTS_ONLY])

    @pytest.mark.parametrize(
        ('given', 'says'),
        [
            pytest.param(
                {'variables': {**SUPPLY['given']['variables'], 'gen_p': {'dims': ['snapshot', 'generator']}}},
                "Given variable 'gen_p' collides with the variable",
                id='a-column-it-builds',
            ),
            pytest.param(
                {**SUPPLY['given'], 'constraints': {'gen_injects': {'dims': ['snapshot', 'generator']}}},
                "Given constraint 'gen_injects' is also declared under 'constraints:'",
                id='a-row-family-it-builds',
            ),
        ],
    )
    def test_a_fragment_that_reads_what_it_builds_is_refused(self, given, says):
        with pytest.raises(LanguageError, match=r"fragment '#2' does not load on its own") as raised:
            merge([SURFACE, {**SUPPLY, 'given': given}])
        assert says in str(raised.value), "the fragment's own refusal names the name it reads twice"

    @pytest.mark.parametrize(
        'misread',
        [
            pytest.param({'dims': ['snapshot', 'generator']}, id='another-frame'),
            pytest.param({'dims': ['generator'], 'dtype': 'int'}, id='another-dtype'),
        ],
    )
    def test_a_given_parameter_that_disagrees_with_the_entry_is_refused(self, misread):
        cost = {
            **PRICED,
            'given': {**PRICED['given'], 'parameters': {**PRICED['given']['parameters'], 'gen_on': misread}},
        }
        with pytest.raises(LanguageError, match=r"reads the given parameter 'gen_on' as"):
            merge([FLEET, cost])

    def test_a_definition_over_a_dimension_the_reader_does_not_state_is_refused(self):
        narrow = {**BALANCE, 'given': {'expressions': {'injection': {'dims': ['bus']}}}}
        narrow = {**narrow, 'constraints': {'balance': {'dims': ['bus'], 'expression': 'injection == 0'}}}
        with pytest.raises(
            LanguageError,
            match=r"'#1' reads the given expression 'injection' as .*'#2' introduces it over \['bus', 'snapshot'\]",
        ):
            merge([narrow, INJECTOR])

    def test_the_composition_refuses_a_row_a_definition_over_fewer_dims_repeats(self):
        with pytest.raises(LanguageError, match='which its dims: declares'):
            merge([BALANCE, FLAT_INJECTOR])

    def test_a_given_expression_a_sibling_introduces_as_a_variable_is_refused(self):
        as_column = {
            **INJECTOR,
            'expressions': {},
            'variables': {**INJECTOR['variables'], 'injection': {'dims': ['snapshot', 'bus']}},
        }
        with pytest.raises(
            LanguageError, match=r"reads 'injection' as a given expression, where '#2' introduces it under 'variables:'"
        ):
            merge([BALANCE, as_column])

    def test_names_that_are_neither_a_map_nor_a_function_are_refused(self):
        with pytest.raises(TypeError, match='rename takes a mapping or a function as names, not str'):
            rename(UNIT, 'unit_p')

    @pytest.mark.parametrize(
        ('names', 'message'),
        [
            pytest.param(
                {'unit_pmax': 'Generator_p_max'},
                r"rename cannot change 'unit_pmax', which the spec neither declares nor lists under 'given:'\. "
                r"Did you mean 'unit_p_max'\?",
                id='a-name-the-spec-lacks',
            ),
            pytest.param(
                {'unit_cost': 'unit_p_max'},
                r"rename gives the parameter 'unit_cost' the name 'unit_p_max', which the parameter 'unit_p_max' "
                r'already has\. Rename that one too',
                id='a-name-the-spec-keeps',
            ),
            pytest.param(
                {'unit_cost': 'Generator_cost', 'unit_p_max': 'Generator_cost'},
                r"rename gives 'unit_cost' and 'unit_p_max' the one name 'Generator_cost'\.",
                id='two-names-on-one',
            ),
            pytest.param({'unit_p': 'sum'}, r'sum', id='a-name-the-language-keeps'),
            pytest.param(
                {'unit_cost': 'x'},
                r"rename gives the parameter 'unit_cost' the name 'x', which is an argument of the macro 'unit_scaled', "
                r"whose template uses 'unit_cost'\. Choose another name\.",
                id='an-argument-of-a-macro-that-uses-the-name',
            ),
            pytest.param(
                {'unit_cost': 'bus0'},
                r"rename changes 'unit_cost' to 'bus0', and 'bus0' is also a mapping of 'unit'\. "
                r'Give the mapping another name in the file, or choose another name\.',
                id='a-new-name-that-is-a-mapping',
            ),
            pytest.param(
                {'unit_cost': 'unit_p_max'}.get,
                r"rename gives the parameter 'unit_cost' the name 'unit_p_max', which the parameter 'unit_p_max' already",
                id='a-function-onto-a-name-the-spec-keeps',
            ),
            pytest.param(
                lambda name: 'unit_p_max' if name in ('unit_cost', 'unit_p_max') else None,
                r"rename gives the parameter 'unit_cost' the name 'unit_p_max', which the parameter 'unit_p_max' already",
                id='a-function-that-keeps-the-name-it-gives',
            ),
            pytest.param(
                lambda name: 'Generator_cost' if name in SWAP else None,
                r"rename gives 'unit_cost' and 'unit_p_max' the one name 'Generator_cost'\.",
                id='a-function-with-two-names-on-one',
            ),
        ],
    )
    def test_a_map_the_spec_cannot_take_is_refused(self, names, message):
        with pytest.raises(LanguageError, match=message):
            rename(UNIT, names)

    @pytest.mark.parametrize(
        'write',
        [
            pytest.param(lambda s: setattr(s, 'description', 'edited'), id='a-top-level-field'),
            pytest.param(lambda s: setattr(s.variables['p'], 'where', 'p_max > 1'), id='a-field-of-an-entry'),
            pytest.param(lambda s: setattr(s.variables['p'].bounds, 'upper', 1), id='a-field-two-levels-down'),
            pytest.param(lambda s: s.variables['p'].dims.append('extra'), id='a-name-appended-to-a-list'),
            pytest.param(lambda s: s.parameters.__setitem__('extra', s.parameters['cost']), id='an-entry-added'),
            pytest.param(lambda s: s.parameters.pop('cost'), id='an-entry-removed'),
            pytest.param(lambda s: s.given.parameters.__setitem__('extra', None), id='a-given-entry-added'),
            pytest.param(lambda s: s.expressions['price'].cases.pop('cheap'), id='a-case-removed'),
            pytest.param(lambda s: s.mappings['generator'].pop('backup'), id='a-mapping-removed'),
        ],
    )
    def test_a_loaded_spec_cannot_be_written_to(self, write):
        spec = to_spec(_PROBED)
        before = spec.to_yaml()
        with pytest.raises((ValidationError, TypeError, AttributeError)):
            write(spec)
        assert spec.to_yaml() == before, 'the spec still reads as it loaded'

    def test_duplicate_key_is_an_error_naming_both_lines(self, tmp_path):
        path = _write(
            tmp_path, MODEL.replace('constraints:\n', 'constraints:\n  balance:\n    dims: []\n    equations: []\n')
        )

        first = MODEL.splitlines().index('  balance:') + 1
        with pytest.raises(SchemaError, match=rf"duplicate key 'balance', first declared on line {first}"):
            to_spec(path)

    def test_duplicate_top_level_section_is_an_error(self, tmp_path):
        path = _write(tmp_path, MODEL + 'parameters:\n  other: {dims: [snapshot]}\n')

        with pytest.raises(SchemaError, match="duplicate key 'parameters'"):
            to_spec(path)

    def test_a_complex_key_is_refused_in_our_tree(self, tmp_path):
        path = _write(tmp_path, MODEL + 'expressions:\n  ? [a, b]\n  : p\n')
        with pytest.raises(SchemaError, match='a key is a list or a mapping'):
            to_spec(path)

    def test_two_merge_keys_both_apply(self, tmp_path):
        path = _write(
            tmp_path,
            'anchors:\n  a: &a {dtype: int}\n  b: &b {description: periods}\n'
            + MODEL.replace('snapshot: {dtype: int}', 'snapshot:\n    <<: *a\n    <<: *b'),
        )
        with pytest.raises(SchemaError, match="unknown key 'anchors'"):
            to_spec(path)

    @pytest.mark.skipif(
        not hasattr(yaml, 'CSafeLoader'), reason='this PyYAML has no libyaml scanner to compare against'
    )
    def test_both_yaml_readers_read_a_file_the_same_way(self, tmp_path, monkeypatch):
        path = _write(tmp_path, _EVERY_RULE)
        with_libyaml = read_yaml(path)
        duplicate = _write(tmp_path, _EVERY_RULE + 'flags: {}\n', name='dup.yaml')
        with pytest.raises(SchemaError) as fast:
            read_yaml(duplicate)

        monkeypatch.delattr(yaml, 'CSafeLoader')
        try:
            importlib.reload(_yaml_module)
            assert _yaml_module._StrictLoader.__mro__[1] is yaml.SafeLoader, (
                'the fallback base is what this test came for'
            )
            assert _yaml_module.read_yaml(path) == with_libyaml, 'the same document, scalar for scalar'
            with pytest.raises(SchemaError) as slow:
                _yaml_module.read_yaml(duplicate)
            assert str(slow.value) == str(fast.value), 'and the same line for a duplicate key, since both carry marks'
        finally:
            monkeypatch.undo()
            importlib.reload(_yaml_module)

        assert _yaml_module._StrictLoader.__mro__[1] is yaml.CSafeLoader, 'the module is left as the suite found it'


class TestEdgeCases:
    def test_a_fragment_reads_what_a_sibling_declares(self):
        assert to_markdown(SUPPLY), 'a fragment prints as math on its own'
        spec = merge(LIBRARY)
        assert sorted(spec.variables) == ['flow', 'gen_p'], "both fragments' columns are in the one spec"
        assert not spec.given, 'the reading is spent once the fragment that builds the column is in the composition'
        assert to_markdown(spec), 'a composed library prints as math'

    def test_the_fragments_are_never_changed(self):
        before = copy.deepcopy(LIBRARY)
        merge(LIBRARY)
        assert before == LIBRARY, 'a composed spec is a new spec, and the fragments are untouched'

    @pytest.mark.parametrize(
        'composed',
        [
            pytest.param(lambda: merge([OBJECTIVE, GENERATOR, STORE]), id='in-one-list'),
            pytest.param(lambda: merge([merge([OBJECTIVE, GENERATOR]), STORE]), id='in-steps'),
        ],
    )
    def test_a_composed_objective_reads_the_sum_its_fragments_add_to(self, composed):
        spec = composed()
        assert spec.objective is not None
        assert (spec.objective.sense, spec.objective.expression) == ('minimize', 'total_cost'), (
            'the objective is carried as the one file that sets it wrote it'
        )
        assert spec.expressions['total_cost'].expression == 'generator_spend + store_spend', (
            'each file adds its cost as a term of the sum the objective reads'
        )

    def test_the_description_belongs_to_the_composition(self):
        described = merge([SURFACE, {**SUPPLY, 'description': 'a fleet'}, DEMAND], description='a fleet against a load')
        assert described.description == 'a fleet against a load'
        assert merge([SURFACE, {**SUPPLY, 'description': 'a fleet'}, DEMAND]).description is None, (
            "no fragment's own description is carried"
        )

    def test_merge_composes_the_model_and_override_configures_the_run(self):
        run = override(merge(LIBRARY), [{'variables': {'gen_p': {'where': 'gen_p_max > 0'}}}])
        assert to_spec(run).variables['gen_p'].where == 'gen_p_max > 0'

    def test_every_section_a_fragment_owns_reaches_the_composition(self):
        assumed = {**DEMAND, 'assumptions': {'dem_load_positive': 'dem_load >= 0'}}
        composed = merge([SURFACE, SUPPLY, assumed])
        assert sorted(composed.assumptions) == ['dem_load_positive'], "the fragment's assumption is in the one spec"

    def test_the_base_and_the_patches_are_never_changed(self):
        patches = [CARBON, {'variables': {'p': {'where': 'p_max > 0'}}}]
        before = copy.deepcopy((DISPATCH_MODEL, patches))
        override(DISPATCH_MODEL, patches)
        assert before == (DISPATCH_MODEL, patches), 'a patched base is a new mapping, and both inputs are untouched'

    @pytest.mark.parametrize(
        ('patch', 'field', 'default'),
        [
            pytest.param({'variables': {'p': {'where': None}}}, lambda s: s.variables['p'].where, None, id='a-mask'),
            pytest.param(
                {'variables': {'p': {'bounds': {'upper': None}}}},
                lambda s: s.program.variables['p'].upper,
                None,
                id='a-bound-two-levels-down',
            ),
            pytest.param(
                {'variables': {'p': {'domain': None}}},
                lambda s: s.variables['p'].domain,
                'continuous',
                id='a-field-that-takes-no-null',
            ),
            pytest.param({'version': None}, lambda s: s.version, 0, id='a-top-level-field-that-takes-no-null'),
        ],
    )
    def test_a_null_field_takes_its_default(self, patch, field, default):
        base = varied(
            DISPATCH_MODEL,
            **{'description': 'dispatch', 'variables.p.where': 'p_max > 0', 'variables.p.domain': 'integer'},
        )
        laid = override(base, [patch])
        assert field(laid) == default
        assert laid.variables['p'].bounds.lower == 0, 'a field the patch does not name stays as the base wrote it'

    @pytest.mark.parametrize(
        ('patches', 'field', 'value'),
        [
            pytest.param(
                [
                    {'variables': {'p': {'bounds': {'upper': 'p_max'}}}},
                    {'variables': {'p': {'bounds': {'upper': 'cost'}}}},
                ],
                lambda s: s.variables['p'].bounds.upper,
                'cost',
                id='one-field-twice',
            ),
            pytest.param(
                [{'objective': {'sense': 'maximize'}}, {'objective': {'sense': 'minimize'}}],
                lambda s: s.objective.sense,
                'minimize',
                id='the-objective-twice',
            ),
            pytest.param(
                [CARBON, {'constraints': {'co2_cap': {'expression': 'sum(p * co2) <= 50'}}}],
                lambda s: s.constraints['co2_cap'].expression,
                'sum(p * co2) <= 50',
                id='an-edit-to-what-an-earlier-patch-creates',
            ),
            pytest.param(
                [CARBON, {'constraints': {'co2_cap': None}}],
                lambda s: sorted(s.constraints),
                ['balance'],
                id='a-removal-of-what-an-earlier-patch-creates',
            ),
        ],
    )
    def test_a_later_patch_is_laid_on_what_the_earlier_ones_make(self, patches, field, value):
        assert field(override(DISPATCH_MODEL, patches)) == value

    def test_a_patch_adds_a_dimension_and_may_restate_one_it_shares(self):
        laid = override(
            DISPATCH_MODEL,
            [{'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'investment_period': {'dtype': 'int'}}}],
        )
        assert sorted(laid.dimensions) == ['generator', 'investment_period', 'snapshot'], (
            'the dimension the patch adds joins the two the base declares, and the restated one is not doubled'
        )

    @pytest.mark.parametrize(
        ('base', 'patch', 'read', 'description'),
        [
            pytest.param(
                varied(DISPATCH_MODEL, **{'dimensions.generator.description': 'what produces'}),
                {'dimensions': {'generator': {'description': 'a unit'}}},
                lambda spec: spec.dimensions['generator'].description,
                'a unit',
                id='a-dimension',
            ),
            pytest.param(
                varied(SURFACE, **{'mappings.port.bus.description': 'where a port connects'}),
                {'mappings': {'port': {'bus': {'dim': 'bus', 'description': 'a port and its bus'}}}},
                lambda spec: spec.mappings['port']['bus'].description,
                'a port and its bus',
                id='a-mapping',
            ),
            pytest.param(
                DISPATCH_MODEL,
                {'dimensions': {'snapshot': {'description': 'a period'}}},
                lambda spec: spec.dimensions['snapshot'].description,
                'a period',
                id='the-description-alone',
            ),
            pytest.param(
                varied(DISPATCH_MODEL, **{'dimensions.generator.description': 'what produces'}),
                {'dimensions': {'generator': {'description': None}}},
                lambda spec: spec.dimensions['generator'].description,
                None,
                id='null-removes-a-dimension-description',
            ),
            pytest.param(
                varied(SURFACE, **{'mappings.port.bus.description': 'where a port connects'}),
                {'mappings': {'port': {'bus': {'description': None}}}},
                lambda spec: spec.mappings['port']['bus'].description,
                None,
                id='null-removes-a-mapping-description',
            ),
        ],
    )
    def test_a_patch_that_restates_a_shared_entry_gives_it_its_own_description(self, base, patch, read, description):
        assert read(override(base, [patch])) == description, "the patch's description, not the base's"

    def test_the_objective_is_laid_over_field_by_field(self):
        laid = override(DISPATCH_MODEL, [{'objective': {'sense': 'maximize'}}])
        assert laid.objective is not None
        assert (laid.objective.sense, laid.objective.expression) == ('maximize', 'sum(p * cost)'), (
            'the sense the patch names changes, and the expression the base wrote stays'
        )

    def test_the_objective_can_be_removed_and_the_model_is_a_feasibility_problem(self):
        laid = override(DISPATCH_MODEL, [{'objective': None}])
        assert laid.objective is None

    def test_a_whole_objective_is_created_where_the_base_has_none(self):
        laid = override(FEASIBILITY, [{'objective': DISPATCH_MODEL['objective']}])
        assert laid.objective is not None

    @pytest.mark.parametrize(
        ('kind', 'entry'),
        [
            pytest.param('parameters', {'dims': ['g'], 'dtype': 'bool'}, id='a-parameter'),
            pytest.param('expressions', {'dims': ['g']}, id='an-expression'),
        ],
    )
    def test_a_patch_creates_a_given_entry_of_every_kind(self, kind, entry):
        laid = override(GIVEN_BASE, [{'given': {kind: {'r': entry}}}])
        assert getattr(laid.given, kind)['r'].dims == ('g',), 'the patch creates the entry with the frame it wrote'
        assert sorted(laid.given.variables) == ['p'], 'the kinds the patch did not name are still there'

    def test_a_fragment_reads_back_from_its_own_data(self):
        spec = to_spec(SUPPLY)
        assert to_spec(spec.to_dict()) == spec

    @pytest.mark.parametrize('fmt', sorted(FORMATS))
    def test_a_fragment_prints_as_math_in_every_format(self, fmt):
        assert typeset(SUPPLY, fmt), f'{fmt} rendered nothing'

    def test_the_given_column_prints_under_its_own_heading(self):
        printed = to_markdown(SUPPLY)
        assert '#### Given' in printed, 'the legend says which symbols the file does not introduce'
        assert '`flow`' in section(printed, 'Given')

    def test_merge_folds_the_given_entry_into_the_one_that_introduces_it(self):
        spec = merge([SURFACE, SUPPLY])
        assert not spec.given, 'the expectation is spent once the column is in the composition'
        assert sorted(spec.variables) == ['flow', 'gen_p']
        assert spec.variables['flow'].bounds.lower == -1000, "the introducer's entry is the one that survives"
        assert sorted(to_spec(spec).program.variables) == ['flow', 'gen_p'], 'a composed library lowers like any spec'

    def test_the_dual_takes_its_frame_from_the_given_entry(self):
        assert to_markdown(LAYER).count(r'\lambda_{\mathrm{balance},b,t}') == 1, 'the dual prints once, over its frame'

    def test_a_given_row_family_prints_under_the_given_heading(self):
        given = section(to_markdown(LAYER), 'Given')
        assert '`balance`' in given
        assert 'reads the dual of' in given, 'the legend says what the file may do with it'

    def test_merge_folds_a_row_family_into_the_file_that_builds_it(self):
        builder = {
            'dimensions': {'snapshot': {'dtype': 'int'}, 'bus': {'dtype': 'str'}},
            'variables': {'p': {'dims': ['snapshot', 'bus'], 'bounds': {'lower': 0}}},
            'constraints': {'balance': {'dims': ['snapshot', 'bus'], 'expression': 'p >= 0'}},
        }
        composed = merge([builder, LAYER])
        assert not composed.given
        program = composed.program
        assert sorted(program.constraints) == ['balance', 'cap']
        assert not program.given.constraints, 'nothing is left for a host model to provide'

    def test_the_advice_names_every_entry_a_consumer_has_to_bind(self):
        subjects = {note.subject for note in advice(LAYER) if note.kind == 'given'}
        assert subjects == {'p', 'balance'}, 'both the column and the row family are named'

    def test_a_dimension_only_a_given_entry_indexes_is_in_use(self):
        unreached = {note.subject for note in advice(REACHED_ONLY_BY_A_GIVEN_FRAME) if note.kind == 'never-an-axis'}
        assert not unreached, 'a dimension a given column or row family is indexed by is used'

    def test_a_fragment_reads_a_parameter_it_does_not_declare(self):
        spec = to_spec(PRICED)
        assert sorted(spec.given.parameters) == ['gen_cost', 'gen_on']
        assert sorted(spec.parameters) == ['weight'], 'the data it declares is its own, and the price is not'

    def test_a_given_parameter_prints_under_the_given_heading(self):
        given = section(to_markdown(PRICED), 'Given')
        assert '`gen_cost`' in given and '`gen_on`' in given

    def test_merge_folds_a_given_parameter_into_the_entry(self):
        composed = merge([FLEET, PRICED])
        assert not composed.given, 'every reading is spent once the fleet is in the composition'
        assert sorted(composed.parameters) == ['gen_cost', 'gen_on', 'gen_p_max', 'weight']

    def test_a_given_parameter_nothing_declares_stays_for_the_data_to_bind(self):
        composed = merge([PRICED, {'dimensions': {'snapshot': {'dtype': 'int'}}}])
        assert sorted(composed.program.given.parameters) == ['gen_cost', 'gen_on']

    def test_the_advice_names_a_given_parameter_as_data_a_consumer_binds(self):
        notes = {note.subject: note.text for note in advice(PRICED) if note.kind == 'given'}
        assert 'gen_cost' in notes and 'parameter' in notes['gen_cost']

    @pytest.mark.parametrize('fmt', sorted(FORMATS))
    def test_a_fragment_reading_an_expression_prints_in_every_format(self, fmt):
        assert typeset(BALANCE, fmt), f'{fmt} rendered nothing'

    @pytest.mark.parametrize(
        ('text', 'expected'),
        [
            pytest.param('sum(p_max * p)', 'sum(p_max * cap)', id='longer-name'),
            pytest.param(
                'shift(p, along=t, offset=offset, edge=0)', 'shift(cap, along=t, offset=lag, edge=0)', id='keyword'
            ),
            pytest.param('sum(p, over=t) * 1e6', 'sum(cap, over=t) * 1e6', id='exponent'),
        ],
    )
    def test_a_token_that_only_looks_like_a_renamed_name_stays(self, text, expected):
        spec = {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
            'parameters': {'p_max': {'dims': ['t']}, 'offset': {'dims': [], 'dtype': 'int'}, 'e6': {'dims': []}},
            'variables': {'p': {'dims': ['t']}},
            'expressions': {'x': text},
        }
        renamed = rename(spec, {'p': 'cap', 'offset': 'lag', 'e6': 'scale'})
        assert renamed.to_dict()['expressions']['x'] == expected

    def test_a_quoted_label_spelled_like_a_renamed_name_stays(self):
        spec = {
            'dimensions': {'gas': {'dtype': 'str'}, 'tech': {'dtype': 'str'}},
            'mappings': {'tech': {'gas': {'dim': 'gas'}}},
            'conditions': {'fossil': {'condition': "tech[gas] == 'gas'"}},
        }
        renamed = rename(spec, {'gas': 'fuel'})
        assert renamed.conditions['fossil'].condition == "tech[fuel] == 'gas'"

    def test_a_fixed_choice_spelled_like_a_renamed_name_stays(self):
        spec = {
            'dimensions': {'t': {'dtype': 'int'}},
            'parameters': {'integer': {'dims': ['t']}},
            'variables': {'n': {'dims': ['t'], 'domain': 'integer', 'bounds': {'upper': 'integer'}}},
        }
        renamed = rename(spec, {'integer': 'n_max'})
        assert (renamed.variables['n'].domain, renamed.variables['n'].bounds.upper) == ('integer', 'n_max')

    def test_one_fragment_is_renamed_twice_in_one_merge(self):
        composed = merge([COST, rename(UNIT, AS_GENERATOR), rename(UNIT, AS_LINK)])
        assert sorted(composed.variables) == ['Generator_p', 'Link_p'], 'each class builds its own column'
        assert composed.expressions['total_cost'].expression == 'Generator_spend + Link_spend', (
            'each class adds its own term to the sum the objective reads'
        )

    def test_renaming_back_returns_the_canonical_form(self):
        inverse = {new: old for old, new in AS_GENERATOR.items()}
        assert rename(rename(UNIT, AS_GENERATOR), inverse).to_yaml(canonical=True) == to_spec(UNIT).to_yaml(
            canonical=True
        )

    @pytest.mark.parametrize(
        ('dimensions', 'mappings', 'parameter', 'names', 'by'),
        [
            pytest.param(
                {'g': {}, 'h': {'one_of': ['north', 'south']}, 'north': {}},
                {'g': {'h': {'dim': 'h'}}},
                {'dims': ['g'], 'missing': {'by': 'g[h]', 'fill': {'north': 0}, 'otherwise': 'absent'}},
                {'g': 'unit', 'h': 'zone', 'north': 'n'},
                'unit[zone]',
                id='a-mapping-named-after-its-dimension',
            ),
            pytest.param(
                {'g': {}, 'b': {'one_of': ['north', 'south']}, 'pair': {'over': ['g', 'b']}},
                {},
                {'dims': ['pair'], 'missing': {'by': 'pair[b]', 'fill': {'north': 0}, 'otherwise': 'absent'}},
                {'pair': 'site', 'b': 'zone'},
                'site[zone]',
                id='a-member',
            ),
        ],
    )
    def test_a_missing_row_read_by_a_column_follows_the_rename(self, dimensions, mappings, parameter, names, by):
        spec = {'dimensions': dimensions, 'mappings': mappings, 'parameters': {'c': parameter}}
        renamed = rename(spec, names)
        assert renamed.to_dict()['parameters']['c']['missing'] == {
            'by': by,
            'fill': {'north': 0.0},
            'otherwise': 'absent',
        }, 'the mapping and its column are renamed, and the label stays'

    @pytest.mark.parametrize(
        'fragments',
        [
            pytest.param([SUPPLY, _ordered(DEMAND)], id='the-second-says-ordered'),
            pytest.param([_ordered(SUPPLY), DEMAND], id='the-first-says-ordered'),
        ],
    )
    def test_a_dimension_one_fragment_declares_ordered_is_ordered_in_the_composition(self, fragments):
        assert merge(fragments).dimensions['snapshot'].ordered, 'ordered is a claim one fragment adds to the space'

    @pytest.mark.parametrize(
        ('where', 'expected'),
        [
            pytest.param(lambda s: s['dimensions']['tech']['one_of'], ['gas', 'wind'], id='one-of'),
            pytest.param(
                lambda s: s['piecewise']['curve']['links'],
                {'cost': ['cost', 'cost_bp'], 'gas': ['fuel', 'gas_bp']},
                id='link-name',
            ),
        ],
    )
    def test_a_label_spelled_like_a_renamed_name_stays(self, where, expected):
        spec = {
            'dimensions': {
                'tech': {'dtype': 'str', 'one_of': ['gas', 'wind']},
                'bp': {'dtype': 'int', 'ordered': True},
            },
            'parameters': {'gas_bp': {'dims': ['tech', 'bp']}, 'cost_bp': {'dims': ['tech', 'bp']}},
            'variables': {'gas': {'dims': ['tech']}, 'cost': {'dims': ['tech']}},
            'piecewise': {
                'curve': {
                    'along': 'bp',
                    'dims': ['tech'],
                    'links': {'gas': ['gas', 'gas_bp'], 'cost': ['cost', 'cost_bp']},
                }
            },
        }
        assert where(rename(spec, {'gas': 'fuel'}).to_dict()) == expected

    def test_an_entry_reads_back_as_the_form_it_was_written_in(self):
        """What an ``assumptions:`` entry may state, and what the load refuses."""
        spec = small_spec(assumptions={'plain': 'c > 0', 'masked': {'holds': 'c > 0', 'where': 'flag'}})
        assert spec.to_dict()['assumptions'] == {'plain': 'c > 0', 'masked': {'holds': 'c > 0', 'where': 'flag'}}, (
            'neither form gains a key the file did not write'
        )

    def test_an_empty_list_survives_the_round_trip(self):
        model = small_spec(**{'variables.p.dims': []})
        assert model.to_dict()['variables']['p']['dims'] == [], 'the empty frame is written out, not dropped'
        assert to_spec(model.to_dict()).variables['p'].dims == (), 'and reads back as the scalar it declares'

    def test_a_spec_writes_the_fields_its_file_wrote_and_its_version(self):
        parameters = {'c': {'dims': ['g'], 'missing': 'refused'}, 'w': {'dims': ['g'], 'where': 'c > 0'}}
        written = to_spec(
            {
                'dimensions': {'g': {}, 't': {'dtype': 'int', 'ordered': False}},
                'parameters': parameters,
                'variables': {
                    'p': {'dims': ['g'], 'domain': 'continuous', 'missing': 'absent'},
                    'q': {'dims': ['g'], 'where': None},
                },
            }
        ).to_dict()
        assert written == {
            'version': 0,
            'dimensions': {'g': {}, 't': {'dtype': 'int', 'ordered': False}},
            'parameters': parameters,
            'variables': {'p': {'dims': ['g'], 'domain': 'continuous', 'missing': 'absent'}, 'q': {'dims': ['g']}},
        }, 'every field the file wrote, a default included, no field it left out, no null, and the version'

    def test_the_canonical_form_writes_no_default(self):
        spelled = {
            'dimensions': {'g': {'dtype': 'str', 'ordered': False}},
            'variables': {'p': {'dims': ['g'], 'domain': 'continuous'}},
        }
        left_out = {'dimensions': {'g': {}}, 'variables': {'p': {'dims': ['g']}}}
        assert to_spec(spelled).to_yaml(canonical=True) == to_spec(left_out).to_yaml(canonical=True), (
            'every default is left out of the canonical form'
        )
        assert (
            to_spec(left_out).to_yaml(canonical=True)
            == 'version: 0\ndimensions:\n  g: {}\nvariables:\n  p: {dims: [g]}\n'
        ), 'an entry that sets no field still declares it, and the version is written'

    def test_the_tests_read_a_model_the_way_the_package_does(self, tmp_path):
        path = _write(tmp_path, _BOOLISH_DIMS)

        assert raw_of(path) == read_yaml(path), 'a path is read by the same loader the product uses'
        assert list(raw_of(_BOOLISH_DIMS)['dimensions']) == _BOOLISH, 'and so is a YAML string'

    def test_an_empty_file_is_an_empty_model(self, tmp_path):
        assert read_yaml(_write(tmp_path, '')) == {}, 'no document is an empty mapping rather than None'
        assert read_yaml(_write(tmp_path, '# only a comment\n')) == {}, 'and so is a document of comments alone'
