# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/composition.md`, Composing specs: what merge, override and rename promise, what they refuse, and their edge cases."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import pytest
import yaml

import mathspec.spec as spec_module
from mathspec import merge, override, rename, to_markdown, to_spec
from mathspec._canonical import canonical_yaml
from mathspec.errors import LanguageError, SchemaError
from tests.fixtures import (
    BALANCE,
    DISPATCH_MODEL,
    INJECTOR,
    LAYER,
    PRICED,
    SMALL_MODEL,
    SUPPLY,
    SURFACE,
    raw_of,
    varied,
)

if TYPE_CHECKING:
    from pathlib import Path

LIBRARY_SURFACE = {
    'dimensions': {'snapshot': {'dtype': 'int'}, 'port': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
    'mappings': {'port': {'bus': {'dim': 'bus'}}},
    'variables': {'flow': {'dims': ['snapshot', 'port']}},
    'constraints': {'balance': {'dims': ['snapshot', 'bus'], 'expression': 'sum(flow, over=port, by=port[bus]) == 0'}},
}
"""The coupling surface a component library agrees on: one flow per port, and
one balance per bus. The two fragments below read `flow` under `given:`, so
each is a spec on its own as well as a piece of the composition."""

LIBRARY_SUPPLY = {
    'dimensions': {'snapshot': {'dtype': 'int'}, 'port': {'dtype': 'str'}, 'generator': {'dtype': 'str'}},
    'mappings': {'generator': {'port': {'dim': 'port'}}},
    'given': {'variables': {'flow': {'dims': ['snapshot', 'port']}}},
    'parameters': {'gen_cost': {'dims': ['generator']}, 'gen_p_max': {'dims': ['generator']}},
    'variables': {'gen_p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'gen_p_max'}}},
    'constraints': {
        'gen_injects': {
            'dims': ['snapshot', 'generator'],
            'expression': 'at(flow, by=generator[port]) == gen_p',
        }
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(gen_p * gen_cost)'},
}

DEMAND = raw_of("""
dimensions: { snapshot: { dtype: int }, port: { dtype: str }, demand: { dtype: str } }
mappings: { demand: { port: { dim: port } } }
given: { variables: { flow: { dims: [snapshot, port] } } }
parameters: { dem_load: { dims: [snapshot, demand] } }
constraints: { dem_withdraws: { dims: [snapshot, demand], expression: "at(flow, by=demand[port]) == -dem_load" } }
""")

LIBRARY = [LIBRARY_SURFACE, LIBRARY_SUPPLY, DEMAND]

OBJECTIVE = {
    'given': {'expressions': {'total_cost': {'dims': [], 'description': 'what the system costs'}}},
    'objective': {'sense': 'minimize', 'expression': 'total_cost'},
}
"""The objective of a composed cost model, set by one file and read off a sum
the other files add a term each to (#801)."""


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


CARBON = {
    'parameters': {'co2': {'dims': ['generator']}},
    'constraints': {'co2_cap': {'dims': [], 'expression': 'sum(p * co2) <= 100'}},
}
"""A patch that adds what it needs and a constraint that reads it, so the
composed spec is one `to_spec` accepts rather than only one that lays."""

GIVEN_BASE = {
    'dimensions': {'g': {'dtype': 'str'}},
    'given': {'variables': {'p': {'dims': ['g']}}, 'constraints': {'cap': {'dims': ['g']}}},
    'expressions': {'price': {'expression': 'dual(cap)'}},
}
"""A base that reads a solved spec: one given column, one given constraint and
an expression over the constraint, so a patch to `given:` is checked by
`to_spec` rather than only laid."""

FEASIBILITY = {k: v for k, v in DISPATCH_MODEL.items() if k != 'objective'}
"""`DISPATCH_MODEL` with no objective, for the patches that ask about one."""

PORTS_ONLY = {
    'dimensions': {'snapshot': {'dtype': 'int'}, 'port': {'dtype': 'str'}},
    'given': {'variables': {'flow': {'dims': ['port']}}},
}
"""A fragment that reads `flow` over `port` alone, and loads so: it only
declares what it reads."""

FLEET_DATA = raw_of("""
dimensions: { snapshot: { dtype: int }, generator: { dtype: str } }
parameters:
  gen_cost: { dims: [generator] }
  gen_on: { dims: [generator], dtype: bool }
  gen_p_max: { dims: [generator] }
variables: { gen_p: { dims: [snapshot, generator], bounds: { lower: 0, upper: gen_p_max } } }
""")
"""The fleet file, which declares the data `PRICED` reads."""

FLAT_INJECTOR = {
    'dimensions': {'bus': {'dtype': 'str'}, 'generator': {'dtype': 'str'}},
    'mappings': {'generator': {'bus': {'dim': 'bus'}}},
    'variables': {'gen_p': {'dims': ['generator'], 'bounds': {'lower': 0}}},
    'expressions': {'injection': {'expression': 'sum(gen_p, over=generator, by=generator[bus])'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(gen_p)'},
}
"""An injector whose output does not vary by snapshot: its injection is over `bus` alone."""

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
"""One class written over placeholder names: the `unit` dimension and the
`unit_` entries. Every place a name can stand appears once."""

PLACEHOLDERS = (
    *(name for section in ('parameters', 'conditions', 'variables', 'expressions') for name in UNIT[section]),
    'unit_ramp',
    'unit_bounded',
    'unit_twice',
    'unit_scaled',
)
"""The placeholder names, as a class takes them."""


def _as(prefix: str, dim: str) -> dict[str, str]:
    """The map that gives the placeholder class the names of one class."""
    return {'unit': dim} | {name: f'{prefix}{name.removeprefix("unit")}' for name in PLACEHOLDERS}


AS_GENERATOR = _as('Generator', 'generator')

AS_LINK = _as('Link', 'link')

COST = {
    'given': {'expressions': {'total_cost': {'dims': []}}},
    'objective': {'sense': 'minimize', 'expression': 'total_cost'},
}
"""The objective the classes add their cost to."""

SWAP = {'unit_p_max': 'unit_cost', 'unit_cost': 'unit_p_max'}


def _ordered(fragment: dict[str, object]) -> dict[str, object]:
    """*fragment* with ``snapshot`` declared ordered."""
    return {**fragment, 'dimensions': {**fragment['dimensions'], 'snapshot': {'dtype': 'int', 'ordered': True}}}


WORDED = [
    pytest.param('dimensions', 'snapshot', id='a-shared-dimension'),
    pytest.param('given', 'flow', id='a-reading-nothing-introduces'),
]
"""Two fragments that word one entry differently."""


def _said(fragment: dict[str, object], section: str, name: str, words: str) -> dict[str, object]:
    """*fragment* with the entry *name* under *section* described as *words*."""
    spec = copy.deepcopy(fragment)
    entries = spec[section] if section != 'given' else spec['given']['variables']
    entries[name] = {**entries[name], 'description': words}
    return spec


ABSENT_SURFACE = varied(LIBRARY_SURFACE, **{'mappings.port.bus.missing': 'absent'})
"""`LIBRARY_SURFACE` with `port[bus]` declared `missing: absent`."""


def _bidder(name: str) -> dict[str, object]:
    """A fragment that reads `price` under `given:`, as a fragment that leaves its dtype unstated."""
    return {
        'dimensions': {'snapshot': {'dtype': 'int'}},
        'given': {'parameters': {'price': {'dims': ['snapshot']}}},
        'variables': {name: {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
        'expressions': {f'{name}_value': f'sum({name} * price)'},
    }


READS_UNITS = {
    'dimensions': {'generator': {'dtype': 'str'}},
    'given': {'variables': {'units': {'dims': ['generator']}}, 'parameters': {'units_max': {'dims': ['generator']}}},
    'constraints': {'at_least_one': {'dims': ['generator'], 'expression': 'units >= 1'}},
}

UNITS = {
    'dimensions': {'generator': {'dtype': 'str'}},
    'parameters': {'units_max': {'dims': ['generator'], 'dtype': 'int'}},
    'variables': {'units': {'dims': ['generator'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 'units_max'}}},
}
"""A unit count one file introduces as an integer column over an integer
parameter, and another reads by its frame alone."""


def _generator(name: str) -> str | None:
    """The new name of a placeholder name, and `None` for a name every class shares."""
    if name == 'unit':
        return 'generator'
    return f'Generator{name.removeprefix("unit")}' if name.startswith('unit_') else None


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

    def test_a_fragment_reads_what_a_sibling_declares(self):
        assert to_markdown(LIBRARY_SUPPLY), 'a fragment prints as math on its own'
        spec = merge(LIBRARY)
        assert sorted(spec.variables) == ['flow', 'gen_p'], "both fragments' columns are in the one spec"
        assert not spec.given, 'the reading is spent once the fragment that builds the column is in the composition'
        assert to_markdown(spec), 'a composed library prints as math'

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
        described = merge(
            [LIBRARY_SURFACE, {**LIBRARY_SUPPLY, 'description': 'a fleet'}, DEMAND],
            description='a fleet against a load',
        )
        assert described.description == 'a fleet against a load'
        assert merge([LIBRARY_SURFACE, {**LIBRARY_SUPPLY, 'description': 'a fleet'}, DEMAND]).description is None, (
            "no fragment's own description is carried"
        )

    def test_every_section_a_fragment_owns_reaches_the_composition(self):
        assumed = {**DEMAND, 'assumptions': {'dem_load_positive': 'dem_load >= 0'}}
        composed = merge([LIBRARY_SURFACE, LIBRARY_SUPPLY, assumed])
        assert sorted(composed.assumptions) == ['dem_load_positive'], "the fragment's assumption is in the one spec"

    @pytest.mark.parametrize(
        'fragments',
        [
            pytest.param(LIBRARY, id='one-objective'),
            pytest.param([OBJECTIVE, GENERATOR, STORE], id='an-objective-on-a-sum'),
        ],
    )
    def test_the_order_of_the_fragments_reaches_no_canonical_text(self, fragments):
        """The order sorts the terms of a sum, and the canonical form sorts them again."""
        assert canonical_yaml(merge(fragments)) == canonical_yaml(merge(fragments[::-1]))

    def test_a_fragment_is_a_path_as_readily_as_a_mapping(self, tmp_path):
        surface = tmp_path / 'surface.yaml'
        surface.write_text(to_spec(LIBRARY_SURFACE).to_yaml(), encoding='utf-8')
        assert merge([str(surface), LIBRARY_SUPPLY, DEMAND]) == merge(LIBRARY)

    def test_merge_folds_the_given_entry_into_the_one_that_introduces_it(self):
        spec = merge([SURFACE, SUPPLY])
        assert not spec.given, 'the expectation is spent once the column is in the composition'
        assert sorted(spec.variables) == ['flow', 'gen_p']
        assert spec.variables['flow'].bounds.lower == -1000, "the introducer's entry is the one that survives"
        assert sorted(to_spec(spec).program.variables) == ['flow', 'gen_p'], 'a composed library lowers like any spec'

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

    def test_merge_folds_a_given_parameter_into_the_entry(self):
        composed = merge([FLEET_DATA, PRICED])
        assert not composed.given, 'every reading is spent once the fleet is in the composition'
        assert sorted(composed.parameters) == ['gen_cost', 'gen_on', 'gen_p_max', 'weight']

    def test_merging_folds_a_given_expression_into_its_definition(self):
        composed = merge([BALANCE, INJECTOR])
        assert not composed.given
        assert composed.constraints['balance'].expression == 'injection == 0'
        assert composed.program.expressions['injection'].in_math, 'the balance reads the definition once folded'

    def test_a_given_entry_nothing_introduces_stays_for_a_consumer_to_bind(self):
        composed = merge([SUPPLY, {'dimensions': {'snapshot': {'dtype': 'int'}}}])
        assert composed.given.variables['flow'].dims == ('port', 'snapshot'), 'a name nothing introduces is still read'
        assert sorted(composed.program.given.variables) == ['flow']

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

    def test_a_null_removes_an_entry_and_the_model_still_loads(self):
        laid = override(DISPATCH_MODEL, [{'constraints': {'balance': None}}])
        assert laid.constraints == {}, 'the entry is gone rather than emptied'

    def test_a_patch_names_only_the_field_it_changes(self):
        laid = override(DISPATCH_MODEL, [{'variables': {'p': {'where': 'p_max > 0'}}}])
        p = laid.variables['p']
        assert (p.dims, p.bounds.lower, p.bounds.upper, p.where) == (
            ('generator', 'snapshot'),
            0,
            'p_max',
            'p_max > 0',
        ), 'the fields the patch does not name are the ones the base declared'

    def test_a_whole_entry_is_created_and_the_model_loads(self):
        spec = override(DISPATCH_MODEL, [CARBON])
        assert 'co2_cap' in spec.constraints
        assert to_markdown(spec), 'a composed spec is one a reviewer can read as math'

    def test_the_objective_is_laid_over_field_by_field(self):
        laid = override(DISPATCH_MODEL, [{'objective': {'sense': 'maximize'}}])
        assert laid.objective is not None
        assert (laid.objective.sense, laid.objective.expression) == ('maximize', 'sum(p * cost)'), (
            'the sense the patch names changes, and the expression the base wrote stays'
        )

    def test_the_objective_can_be_removed_and_the_model_is_a_feasibility_problem(self):
        laid = override(DISPATCH_MODEL, [{'objective': None}])
        assert laid.objective is None

    def test_a_patch_is_a_path_as_readily_as_a_mapping(self, tmp_path):
        """Whatever every other verb takes, so a patch travels as a file rather than as a script."""
        patch = tmp_path / 'carbon.yaml'
        patch.write_text('parameters:\n  co2: {dims: [generator]}\n', encoding='utf-8')
        laid = override(DISPATCH_MODEL, [str(patch)])
        assert 'co2' in laid.parameters

    def test_a_loaded_spec_is_a_base_as_readily_as_a_mapping(self):
        laid = override(to_spec(DISPATCH_MODEL), [CARBON])
        assert 'co2_cap' in laid.constraints

    def test_two_names_may_swap(self):
        renamed = rename(UNIT, {'unit_p_max': 'unit_cost', 'unit_cost': 'unit_p_max'})
        assert renamed.variables['unit_p'].bounds.upper == 'unit_cost'
        assert renamed.parameters['unit_p_max'].dims == ('snapshot', 'unit')

    @pytest.mark.parametrize(
        ('rule', 'names'),
        [
            pytest.param(_generator, AS_GENERATOR, id='by-prefix'),
            pytest.param(SWAP.get, SWAP, id='swap'),
            pytest.param(lambda name: None, {}, id='none-keeps'),
            pytest.param(lambda name: name, {}, id='the-same-name-keeps'),
        ],
    )
    def test_a_function_renames_as_the_map_of_its_results_does(self, rule, names):
        assert rename(UNIT, rule) == rename(UNIT, names)

    @pytest.mark.parametrize('names', [{'unit_p': None}, {'unit_p': 'unit_p'}], ids=['none', 'the-same-name'])
    def test_a_map_keeps_a_name_it_maps_to_none_or_to_itself(self, names):
        assert rename(UNIT, names) == to_spec(UNIT)

    def test_an_empty_map_returns_the_source_loaded(self):
        assert rename(UNIT, {}) == to_spec(UNIT)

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

    def test_a_fragment_that_does_not_load_on_its_own_is_refused(self):
        unread = {key: value for key, value in LIBRARY_SUPPLY.items() if key != 'given'}
        with pytest.raises(LanguageError, match=r"fragment '#2' does not load on its own") as raised:
            merge([LIBRARY_SURFACE, unread, DEMAND])
        assert "'flow' not found" in str(raised.value), "the fragment's own refusal follows, so the fix is named"

    @pytest.mark.parametrize(
        ('fragments', 'says'),
        [
            pytest.param(
                [LIBRARY_SUPPLY, {**DEMAND, 'parameters': {**DEMAND['parameters'], 'gen_cost': {'dims': ['demand']}}}],
                'two rows of a dimension',
                id='one-name-declared-twice',
            ),
            pytest.param(
                [LIBRARY_SUPPLY, {**DEMAND, 'dimensions': {**DEMAND['dimensions'], 'snapshot': {'dtype': 'str'}}}],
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
            merge([FLEET_DATA, cost])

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

    def test_a_stale_removal_is_refused(self):
        with pytest.raises(LanguageError, match=r"'balnce'.*does not declare.*Did you mean 'balance'\?"):
            override(DISPATCH_MODEL, [{'constraints': {'balnce': None}}])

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

    def test_names_that_are_neither_a_map_nor_a_function_are_refused(self):
        with pytest.raises(TypeError, match='rename takes a mapping or a function as names, not str'):
            rename(UNIT, 'unit_p')


class TestRefusals:
    @pytest.mark.parametrize(
        'fragments',
        [
            pytest.param([LIBRARY_SURFACE, _mapped('absent')], id='refused-against-absent'),
            pytest.param([_mapped('absent'), LIBRARY_SURFACE], id='absent-against-refused'),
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
                [
                    LIBRARY_SURFACE,
                    LIBRARY_SUPPLY,
                    {**DEMAND, 'objective': {'sense': 'minimize', 'expression': 'sum(dem_load)'}},
                ],
                id='two-objectives',
            ),
            pytest.param(
                [LIBRARY_SUPPLY, {**DEMAND, 'objective': {'sense': 'maximize', 'expression': 'sum(dem_load)'}}],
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
            merge([{**LIBRARY_SUPPLY, 'version': 0}, {**DEMAND, 'version': 1}])
        assert "'#1' says 0" in str(raised.value) and "'#2' says 1" in str(raised.value), 'both are named'

    @pytest.mark.parametrize(
        'verb', [pytest.param(merge, id='merge'), pytest.param(lambda p: override(p, p), id='override')]
    )
    def test_one_path_where_a_list_is_asked_for_is_refused(self, tmp_path, verb):
        path = str(_written(tmp_path, [LIBRARY_SURFACE])[0])
        with pytest.raises(TypeError, match=r'this is one path') as raised:
            verb(path)
        assert f'[{path!r}]' in str(raised.value), 'the refusal names the rewrite, which is a list of the one path'

    @pytest.mark.parametrize(
        'restated', [pytest.param({}, id='no-field'), pytest.param({'dim': 'snapshot'}, id='another-dimension')]
    )
    def test_a_patch_that_restates_a_mapping_apart_is_refused_with_the_rewrite(self, restated):
        with pytest.raises(LanguageError, match=r"patch '#1' declares the mapping 'port\[bus\]'") as raised:
            override(LIBRARY_SURFACE, [{'mappings': {'port': {'bus': restated}}}])
        assert 'Restate the mapping as its base declares it' in str(raised.value), 'the refusal names the rewrite'

    def test_a_misspelled_key_in_a_restated_mapping_names_the_key_it_meant(self):
        with pytest.raises(SchemaError, match=r"unknown key 'dmi' in a mapping entry. Did you mean 'dim'\?"):
            override(LIBRARY_SURFACE, [{'mappings': {'port': {'bus': {'dmi': 'bus'}}}}])

    def test_a_patch_adds_a_mapping_and_removes_none(self):
        added = override(
            LIBRARY_SURFACE, [{'dimensions': {'zone': {}}, 'mappings': {'port': {'zone': {'dim': 'zone'}}}}]
        )
        assert sorted(added.mappings['port']) == ['bus', 'zone'], 'a patch declares a mapping its base lacks'
        with pytest.raises(LanguageError, match=r"removes the mapping 'port\[bus\]', which a patch cannot change"):
            override(LIBRARY_SURFACE, [{'mappings': {'port': {'bus': None}}}])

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

    def test_two_fragments_must_read_one_column_the_same_way(self):
        with pytest.raises(LanguageError, match=r'say different things about the given variable'):
            merge([SUPPLY, PORTS_ONLY])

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

    def test_a_refusal_names_a_file_by_its_path(self, tmp_path):
        """A file is named as the list gives it, and anything else by its place in the list."""
        unread = {key: value for key, value in LIBRARY_SUPPLY.items() if key != 'given'}
        with pytest.raises(LanguageError, match=r'does not load on its own') as raised:
            merge(_written(tmp_path, [LIBRARY_SURFACE, unread, DEMAND]))
        assert f"fragment '{tmp_path / '1.yaml'}'" in str(raised.value), 'the refusal names the file'

    def test_two_fragments_that_map_one_name_onto_two_dimensions_are_refused(self):
        apart = {
            'dimensions': {'port': {'dtype': 'str'}, 'snapshot': {'dtype': 'int'}},
            'mappings': {'port': {'bus': {'dim': 'snapshot'}}},
        }
        with pytest.raises(LanguageError, match=r"say different things about the mapping 'port\[bus\]'"):
            merge([LIBRARY_SURFACE, apart])

    def test_the_composed_model_holds_a_definition_to_the_rules_of_where_it_is_read(self):
        """A fragment reads a given expression as a column, so a square of it is quadratic there and quartic once folded."""
        squares = {
            **BALANCE,
            'constraints': {'capped': {'dims': ['snapshot', 'bus'], 'expression': 'injection * injection <= 1'}},
        }
        squared = {
            **INJECTOR,
            'expressions': {'injection': {'expression': 'sum(gen_p * gen_p, over=generator, by=generator[bus])'}},
        }
        assert to_spec(squares) and to_spec(squared), 'each file loads on its own'
        with pytest.raises(LanguageError, match='degree'):
            merge([squares, squared])


class TestEdgeCases:
    def test_the_fragments_are_never_changed(self):
        before = copy.deepcopy(LIBRARY)
        merge(LIBRARY)
        assert before == LIBRARY, 'a composed spec is a new spec, and the fragments are untouched'

    def test_merge_composes_the_model_and_override_configures_the_run(self):
        run = override(merge(LIBRARY), [{'variables': {'gen_p': {'where': 'gen_p_max > 0'}}}])
        assert to_spec(run).variables['gen_p'].where == 'gen_p_max > 0'

    def test_the_base_and_the_patches_are_never_changed(self):
        patches = [CARBON, {'variables': {'p': {'where': 'p_max > 0'}}}]
        before = copy.deepcopy((DISPATCH_MODEL, patches))
        override(DISPATCH_MODEL, patches)
        assert before == (DISPATCH_MODEL, patches), 'a patched base is a new mapping, and both inputs are untouched'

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
                varied(LIBRARY_SURFACE, **{'mappings.port.bus.description': 'where a port connects'}),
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
                varied(LIBRARY_SURFACE, **{'mappings.port.bus.description': 'where a port connects'}),
                {'mappings': {'port': {'bus': {'description': None}}}},
                lambda spec: spec.mappings['port']['bus'].description,
                None,
                id='null-removes-a-mapping-description',
            ),
        ],
    )
    def test_a_patch_that_restates_a_shared_entry_gives_it_its_own_description(self, base, patch, read, description):
        assert read(override(base, [patch])) == description, "the patch's description, not the base's"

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
            pytest.param([LIBRARY_SUPPLY, _ordered(DEMAND)], id='the-second-says-ordered'),
            pytest.param([_ordered(LIBRARY_SUPPLY), DEMAND], id='the-first-says-ordered'),
        ],
    )
    def test_a_dimension_one_fragment_declares_ordered_is_ordered_in_the_composition(self, fragments):
        assert merge(fragments).dimensions['snapshot'].ordered, 'ordered is a claim one fragment adds to the space'

    def test_the_balance_does_not_grow_when_a_component_type_is_added(self):
        """What the port convention buys: a component pins its own flow rather than adding a term."""
        three = merge(LIBRARY).constraints['balance'].expression
        storage = {
            'dimensions': {'snapshot': {'dtype': 'int'}, 'port': {'dtype': 'str'}, 'store': {'dtype': 'str'}},
            'mappings': {'store': {'port': {'dim': 'port'}}},
            'given': {'variables': {'flow': {'dims': ['snapshot', 'port']}}},
            'parameters': {'st_capacity': {'dims': ['store']}},
            'variables': {'st_p': {'dims': ['snapshot', 'store'], 'bounds': {'lower': 0, 'upper': 'st_capacity'}}},
            'constraints': {
                'st_injects': {
                    'dims': ['snapshot', 'store'],
                    'expression': 'at(flow, by=store[port]) == st_p',
                }
            },
        }
        four = merge([*LIBRARY, storage]).constraints['balance'].expression
        assert three == four, 'the balance is written once, whatever is plugged into it'

    @pytest.mark.parametrize(('section', 'name'), WORDED)
    def test_prose_two_fragments_word_apart_is_the_first_one_given(self, section, name):
        """Prose is not a claim, so two wordings agree, and the first fragment given carries its own."""
        supply, demand = _said(LIBRARY_SUPPLY, section, name, 'an hour'), _said(DEMAND, section, name, 'a step')
        composed = merge([supply, demand])
        carried = composed.dimensions[name] if section == 'dimensions' else composed.given.variables[name]
        assert carried.description == 'an hour', 'the claim is carried whole, under the wording of the first fragment'

    def test_a_peer_s_description_is_carried_where_the_first_one_given_has_none(self):
        supply = _said(LIBRARY_SUPPLY, 'dimensions', 'snapshot', 'an hour')
        assert merge([DEMAND, supply]).dimensions['snapshot'].description == 'an hour', (
            'the first fragment says nothing, so the wording of the second is carried'
        )

    @pytest.mark.parametrize(
        ('fragments', 'missing'),
        [
            pytest.param([LIBRARY_SURFACE, _mapped('refused')], 'refused', id='the-default-written-out'),
            pytest.param(
                [varied(LIBRARY_SURFACE, **{'mappings.port.bus.missing': 'absent'}), _mapped('absent')],
                'absent',
                id='both-absent',
            ),
        ],
    )
    def test_two_fragments_that_say_one_missing_agree(self, fragments, missing):
        """A written `missing: refused` was refused against an omitted one, as two fragments saying different things."""
        assert merge(fragments).mappings['port']['bus'].missing == missing

    @pytest.mark.parametrize(
        ('owner', 'carried'),
        [
            pytest.param(None, 'what a port puts into its bus', id='the-owner-says-nothing'),
            pytest.param('a flow', 'a flow', id='the-owner-s-own-wins'),
        ],
    )
    def test_a_reader_s_description_fills_an_entry_that_has_none(self, owner, carried):
        """A reader's words about a name were dropped when the name was folded, even where the owner wrote none."""
        surface = _said(LIBRARY_SURFACE, 'variables', 'flow', owner) if owner else LIBRARY_SURFACE
        supply = _said(LIBRARY_SUPPLY, 'given', 'flow', 'what a port puts into its bus')
        composed = merge([surface, supply, DEMAND])
        assert composed.variables['flow'].description == carried

    def test_one_fragment_s_objective_is_carried_as_it_was_written(self):
        objective = merge(LIBRARY).objective
        assert objective is not None
        assert objective.expression == LIBRARY_SUPPLY['objective']['expression']

    @pytest.mark.parametrize(
        ('dimension', 'restated', 'ordered'),
        [
            pytest.param('generator', {'dtype': 'str', 'ordered': False}, False, id='false-written-out'),
            pytest.param('generator', {'dtype': 'str', 'ordered': True}, True, id='widened-to-ordered'),
            pytest.param('snapshot', {'dtype': 'int'}, True, id='ordered-left-out'),
            pytest.param('generator', {}, False, id='defaults-left-out'),
        ],
    )
    def test_a_patch_restates_a_dimension_as_the_schema_reads_it(self, dimension, restated, ordered):
        """A written ``ordered: false`` differed from the omitted one, and a patch could not add the claim."""
        laid = override(DISPATCH_MODEL, [{'dimensions': {dimension: restated}}])
        assert laid.dimensions[dimension].ordered is ordered

    def test_a_patch_may_add_ordered_alone(self):
        """A patch that wrote only `ordered: true` was compared as a whole restatement of the dimension."""
        base = varied(DISPATCH_MODEL, **{'dimensions.generator.dtype': 'int'})
        assert override(base, [{'dimensions': {'generator': {'ordered': True}}}]).dimensions['generator'].ordered

    @pytest.mark.parametrize(
        ('base', 'mapping', 'missing'),
        [
            pytest.param(LIBRARY_SURFACE, {'missing': 'absent'}, 'absent', id='the-reading-alone'),
            pytest.param(LIBRARY_SURFACE, {'dim': 'bus', 'missing': 'absent'}, 'absent', id='restated-absent'),
            pytest.param(ABSENT_SURFACE, {'missing': 'refused'}, 'refused', id='back-to-the-default'),
            pytest.param(ABSENT_SURFACE, {'missing': None}, 'refused', id='null-puts-back-the-default'),
            pytest.param(LIBRARY_SURFACE, {'dim': 'bus', 'missing': 'refused'}, 'refused', id='default-written'),
            pytest.param(ABSENT_SURFACE, {'dim': 'bus'}, 'absent', id='restated-without-one'),
        ],
    )
    def test_a_patch_changes_what_a_label_the_mapping_leaves_out_means(self, base, mapping, missing):
        """`missing:` says what a label with no label there means, and a patch that wrote it was refused as a change of the mapping."""
        assert override(base, [{'mappings': {'port': {'bus': mapping}}}]).mappings['port']['bus'].missing == missing

    def test_two_fragments_join_the_mappings_of_one_subject(self):
        """Each fragment declares the mappings it reads, and the composition has every one of them under the subject."""
        zoned = {'dimensions': {'port': {'dtype': 'str'}, 'zone': {}}, 'mappings': {'port': {'zone': {'dim': 'zone'}}}}
        assert sorted(merge([LIBRARY_SURFACE, zoned]).mappings['port']) == ['bus', 'zone'], (
            'the mappings of both fragments'
        )

    @pytest.mark.parametrize(
        ('base', 'written', 'missing'),
        [
            pytest.param(DISPATCH_MODEL, 'absent', 'absent', id='a-reading'),
            pytest.param(
                varied(DISPATCH_MODEL, **{'parameters.cost.missing': 'absent'}),
                None,
                'refused',
                id='null-puts-back-the-default',
            ),
        ],
    )
    def test_a_patch_changes_what_a_missing_row_of_a_parameter_means(self, base, written, missing):
        assert override(base, [{'parameters': {'cost': {'missing': written}}}]).parameters['cost'].missing == missing

    @pytest.mark.parametrize(
        ('section', 'name', 'declared'),
        [
            pytest.param('parameters', 'c', {'dims': ['g']}, id='a-parameter'),
            pytest.param('mappings', 'g.h', {'dim': 'h'}, id='a-mapping'),
        ],
    )
    def test_the_default_missing_written_out_is_the_spec_that_leaves_it_out(self, section, name, declared):
        """`missing: refused` loaded to a different spec than no `missing:`, and wrote a different canonical text."""
        omitted = to_spec(varied(SMALL_MODEL, **{f'{section}.{name}': declared}))
        written = to_spec(varied(SMALL_MODEL, **{f'{section}.{name}': {**declared, 'missing': 'refused'}}))
        assert written == omitted, 'the default written out is the default'
        assert canonical_yaml(written) == canonical_yaml(omitted), 'so both spellings write one text'

    def test_a_patch_over_one_kind_of_given_leaves_the_other_alone(self):
        """`given:` is laid over a kind at a time, so patching the columns cannot drop the row families."""
        laid = override(GIVEN_BASE, [{'given': {'variables': {'p': {'domain': 'binary'}}}}])
        p = laid.given.variables['p']
        assert (p.dims, p.domain) == (('g',), 'binary'), 'the given column is edited field by field like any entry'
        assert sorted(laid.given.constraints) == ['cap'], 'the kind the patch did not name is still there'

    @pytest.mark.parametrize(
        ('base', 'reads'),
        [
            pytest.param(GIVEN_BASE, ['p', 'q'], id='a-base-that-already-reads'),
            pytest.param({'dimensions': {'g': {'dtype': 'str'}}}, ['q'], id='a-base-that-reads-nothing-yet'),
        ],
    )
    def test_a_whole_given_entry_is_created_and_the_model_loads(self, base, reads):
        """A patch adds a column to read, whether or not the base opened the `given:` section."""
        laid = override(base, [{'given': {'variables': {'q': {'dims': ['g']}}}}])
        assert sorted(laid.given.variables) == reads, 'the created column joins whatever the base read'

    @pytest.mark.parametrize(
        'again',
        [
            pytest.param(lambda fragment: to_spec(to_spec(fragment).to_dict()), id='written-out-and-read-back'),
            pytest.param(lambda fragment: override(fragment, []), id='an-empty-override'),
        ],
    )
    @pytest.mark.parametrize(
        'fragments',
        [
            pytest.param([_bidder('buy'), _bidder('sell')], id='two-readers'),
            pytest.param(
                [varied(LIBRARY_SURFACE, **{'variables.flow.domain': 'binary'}), LIBRARY_SUPPLY],
                id='a-reader-and-its-introducer',
            ),
        ],
    )
    def test_a_fragment_written_out_and_read_back_merges_as_it_did(self, again, fragments):
        """`to_dict` wrote a given entry's defaults, a parameter's `dtype` and a variable's `domain`, which the file left out."""
        reloaded = [fragments[0], again(fragments[1]), *fragments[2:]]
        assert canonical_yaml(merge(reloaded)) == canonical_yaml(merge(fragments))

    @pytest.mark.parametrize(
        'reads',
        [
            pytest.param({'dims': ['snapshot', 'port']}, id='the-frame-alone'),
            pytest.param(
                {'dims': ['snapshot', 'port'], 'domain': 'continuous'}, id='the-domain-the-introducer-defaults'
            ),
            pytest.param({'dims': ['snapshot', 'port'], 'description': 'the flow, in my words'}, id='its-own-prose'),
        ],
    )
    def test_a_given_entry_may_say_less_than_the_introducer(self, reads):
        """Bounds are the introducer's, so the reader states the frame and stops."""
        composed = merge([SURFACE, {**SUPPLY, 'given': {'variables': {'flow': reads}}}])
        assert composed.variables['flow'].bounds.upper == 1000

    def test_a_reader_that_leaves_a_field_out_says_less_whatever_the_introducer_sets_it_to(self):
        """The frame alone folded only where the introducer kept the default."""
        composed = merge([UNITS, READS_UNITS])
        assert composed.variables['units'].domain == 'integer', "the introducer's domain is the one that survives"
        assert composed.parameters['units_max'].dtype == 'int', "the introducer's dtype is the one that survives"

    def test_a_definition_over_fewer_dimensions_merges_where_the_row_carries_the_rest(self):
        """The reader's `dims` is an upper bound: a row that carries `snapshot` through another term is sound."""
        demand = {
            **BALANCE,
            'parameters': {'demand': {'dims': ['snapshot', 'bus']}},
            'constraints': {'balance': {'dims': ['snapshot', 'bus'], 'expression': 'injection == demand'}},
        }
        composed = merge([demand, FLAT_INJECTOR])
        assert composed.program.expressions['injection'].dims == ('bus',)

    @pytest.mark.parametrize(
        'where',
        [
            pytest.param(lambda s: s['expressions']['unit_spend']['adds_to'], id='adds-to'),
            pytest.param(lambda s: next(iter(s['given']['expressions'])), id='given'),
        ],
    )
    def test_a_sum_read_under_given_is_renamed(self, where):
        assert where(rename(UNIT, {'total_cost': 'system_cost'}).to_dict()) == 'system_cost'

    def test_a_function_is_asked_once_for_each_name_the_spec_has(self):
        asked: list[str] = []
        rename(UNIT, asked.append)
        assert sorted(asked) == sorted({'snapshot', 'unit', 'bus', 'total_cost', *PLACEHOLDERS}), (
            'every name the spec declares or reads under given:, each once'
        )
