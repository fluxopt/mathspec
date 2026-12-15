# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Two verbs, and what each one refuses."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import pytest
import yaml

import mathspec.spec as spec_module
from mathspec import merge, override, to_markdown, to_spec
from mathspec.errors import LanguageError, SchemaError
from tests.fixtures import DISPATCH_MODEL, varied

if TYPE_CHECKING:
    from pathlib import Path

#: The coupling surface a component library agrees on: one flow per port, and
#: one balance per bus. The two fragments below read `flow` under `given:`, so
#: each is a spec on its own as well as a piece of the composition.
SURFACE = {
    'dimensions': {'snapshot': {'dtype': 'int'}, 'port': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
    'mappings': {'port': {'bus': {'dim': 'bus'}}},
    'variables': {'flow': {'dims': ['snapshot', 'port']}},
    'constraints': {'balance': {'dims': ['snapshot', 'bus'], 'expression': 'sum(flow, over=port, by=port[bus]) == 0'}},
}

SUPPLY = {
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

DEMAND = {
    'dimensions': {'snapshot': {'dtype': 'int'}, 'port': {'dtype': 'str'}, 'demand': {'dtype': 'str'}},
    'mappings': {'demand': {'port': {'dim': 'port'}}},
    'given': {'variables': {'flow': {'dims': ['snapshot', 'port']}}},
    'parameters': {'dem_load': {'dims': ['snapshot', 'demand']}},
    'constraints': {
        'dem_withdraws': {
            'dims': ['snapshot', 'demand'],
            'expression': 'at(flow, by=demand[port]) == -dem_load',
        }
    },
}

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
        'expressions': {
            f'{name}_spend': {'expression': f'sum({name}_p * {name}_cost)', 'adds_to': 'total_cost'},
        },
    }


GENERATOR, STORE = _priced('generator'), _priced('store')


def test_a_fragment_reads_what_a_sibling_declares():
    """`supply` reads `flow` under `given:`, so it is a spec on its own and a piece of the composition."""
    assert to_markdown(SUPPLY), 'a fragment prints as math on its own'
    spec = merge(LIBRARY)
    assert sorted(spec.variables) == ['flow', 'gen_p'], "both fragments' columns are in the one spec"
    assert not spec.given, 'the reading is spent once the fragment that builds the column is in the composition'
    assert to_markdown(spec), 'a composed library prints as math'


def test_a_fragment_that_does_not_load_on_its_own_is_refused():
    """A sibling's entries must not make a broken file load: a fragment is a spec before it is a piece."""
    unread = {key: value for key, value in SUPPLY.items() if key != 'given'}
    with pytest.raises(LanguageError, match=r"fragment '#2' does not load on its own") as raised:
        merge([SURFACE, unread, DEMAND])
    assert "'flow' not found" in str(raised.value), "the fragment's own refusal follows, so the fix is named"


def test_the_fragments_are_never_mutated():
    before = copy.deepcopy(LIBRARY)
    merge(LIBRARY)
    assert before == LIBRARY, 'a composed spec is a new spec, and the fragments are untouched'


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
def test_a_disagreement_between_fragments_is_refused(fragments, says):
    """No order of the fragments settles any of these, so each is a refusal rather than a rule."""
    with pytest.raises(LanguageError) as raised:
        merge(fragments)
    message = str(raised.value)
    assert says in message, 'the refusal names the rewrite rather than only what is wrong'
    assert "'#1'" in message and "'#2'" in message, 'a disagreement names both fragments by their place in the list'


def _mapped(missing: str | None) -> dict[str, object]:
    """A fragment that declares only `port[bus]`, with *missing* written, or no `missing:` where it is ``None``."""
    mapping = {'dim': 'bus'} | ({} if missing is None else {'missing': missing})
    return {'dimensions': {'port': {'dtype': 'str'}, 'bus': {'dtype': 'str'}}, 'mappings': {'port': {'bus': mapping}}}


@pytest.mark.parametrize(
    'fragments',
    [
        pytest.param([SURFACE, _mapped('absent')], id='refused-against-absent'),
        pytest.param([_mapped('absent'), SURFACE], id='absent-against-refused'),
    ],
)
def test_two_fragments_that_read_a_missing_key_apart_are_refused(fragments):
    """Neither reading settles the other: a key left out is refused under one, and belongs to no group under the other."""
    with pytest.raises(LanguageError, match=r"say different things about the mapping 'port\[bus\]'") as raised:
        merge(fragments)
    assert 'Make the two identical' in str(raised.value), 'the refusal names the rewrite'


@pytest.mark.parametrize(
    'composed',
    [
        pytest.param(lambda: merge([OBJECTIVE, GENERATOR, STORE]), id='in-one-list'),
        pytest.param(lambda: merge([merge([OBJECTIVE, GENERATOR]), STORE]), id='in-steps'),
    ],
)
def test_a_composed_objective_reads_the_sum_its_fragments_add_to(composed):
    spec = composed()
    assert spec.objective is not None
    assert (spec.objective.sense, spec.objective.expression) == ('minimize', 'total_cost'), (
        'the objective is carried as the one file that sets it wrote it'
    )
    assert spec.expressions['total_cost'].expression == 'generator_spend + store_spend', (
        'each file adds its cost as a term of the sum the objective reads'
    )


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
def test_two_fragments_that_set_the_objective_are_refused(fragments):
    """`merge` summed the objectives, by a rule that no other section has; a second objective now collides."""
    with pytest.raises(LanguageError, match=r'both set the objective') as raised:
        merge(fragments)
    message = str(raised.value)
    assert 'given: expressions:' in message and '`adds_to:`' in message, 'the refusal names the rewrite'
    first, second = [i for i, f in enumerate(fragments, 1) if 'objective' in f]
    assert f"'#{first}'" in message and f"'#{second}'" in message, 'both fragments that set it are named'


def test_fragments_written_against_two_language_versions_are_refused(monkeypatch):
    """This reader knows one version, so a second is stood up for the fragments to disagree about."""
    monkeypatch.setattr(spec_module, 'SUPPORTED_VERSIONS', (0, 1))
    with pytest.raises(LanguageError, match=r'Write every fragment against the same version') as raised:
        merge([{**SUPPLY, 'version': 0}, {**DEMAND, 'version': 1}])
    assert "'#1' says 0" in str(raised.value) and "'#2' says 1" in str(raised.value), 'both are named'


def test_the_description_belongs_to_the_composition():
    described = merge([SURFACE, {**SUPPLY, 'description': 'a fleet'}, DEMAND], description='a fleet against a load')
    assert described.description == 'a fleet against a load'
    assert merge([SURFACE, {**SUPPLY, 'description': 'a fleet'}, DEMAND]).description is None, (
        "no fragment's own description is carried"
    )


def test_merge_composes_the_model_and_override_configures_the_run():
    """The two verbs meet by taking and returning what the other does."""
    run = override(merge(LIBRARY), [{'variables': {'gen_p': {'where': 'gen_p_max > 0'}}}])
    assert to_spec(run).variables['gen_p'].where == 'gen_p_max > 0'


def test_every_section_a_fragment_owns_reaches_the_composition():
    """`merge` listed its sections by hand, so `assumptions:` fell out of every composed spec."""
    assumed = {**DEMAND, 'assumptions': {'dem_load_positive': 'dem_load >= 0'}}
    composed = merge([SURFACE, SUPPLY, assumed])
    assert sorted(composed.assumptions) == ['dem_load_positive'], "the fragment's assumption is in the one spec"


def _written(folder: Path, fragments: list[dict[str, object]]) -> list[Path]:
    """Each of *fragments* written as a file of its own, in the order given."""
    paths = [folder / f'{n}.yaml' for n in range(len(fragments))]
    for path, fragment in zip(paths, fragments, strict=True):
        path.write_text(yaml.safe_dump(fragment), encoding='utf-8')
    return paths


@pytest.mark.parametrize(
    'verb', [pytest.param(merge, id='merge'), pytest.param(lambda p: override(p, p), id='override')]
)
def test_one_path_where_a_list_is_asked_for_is_refused(tmp_path, verb):
    """A string is a sequence of letters, and each letter was read as the path of a file."""
    path = str(_written(tmp_path, [SURFACE])[0])
    with pytest.raises(TypeError, match=r'this is one path') as raised:
        verb(path)
    assert f'[{path!r}]' in str(raised.value), 'the refusal names the rewrite, which is a list of the one path'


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


def test_the_base_and_the_patches_are_never_mutated():
    """The guarantee belongs to the function rather than to the caller's discipline."""
    patches = [CARBON, {'variables': {'p': {'where': 'p_max > 0'}}}]
    before = copy.deepcopy((DISPATCH_MODEL, patches))
    override(DISPATCH_MODEL, patches)
    assert before == (DISPATCH_MODEL, patches), 'a patched base is a new mapping, and both inputs are untouched'


@pytest.mark.parametrize(
    ('patch', 'says'),
    [
        pytest.param({'constraints': {'balnce': {'dims': ['snapshot']}}}, "Did you mean 'balance'?", id='a-near-miss'),
        pytest.param(
            {'constraints': {'co2_cap': {'dims': []}}}, 'a constraint needs `expression`', id='short-of-a-field'
        ),
        pytest.param({'parameters': {'co2': {'dtype': 'float'}}}, 'a parameter needs `dims`', id='short-of-its-frame'),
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
def test_a_partial_entry_that_lands_on_nothing_is_refused(patch, says):
    """The typo case: laying a partial entry on nothing would invent an entry nothing refers to."""
    with pytest.raises(LanguageError, match=r'does not declare') as raised:
        override(DISPATCH_MODEL, [patch])
    assert says in str(raised.value), 'the refusal says what the entry is short of, or what it nearly named'


def test_a_stale_removal_is_refused():
    with pytest.raises(LanguageError, match=r"'balnce'.*does not declare.*Did you mean 'balance'\?"):
        override(DISPATCH_MODEL, [{'constraints': {'balnce': None}}])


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
def test_a_null_field_takes_its_default(patch, field, default):
    """`null` makes what it names absent: an entry is removed, and a field takes its default."""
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
            [{'variables': {'p': {'bounds': {'upper': 'p_max'}}}}, {'variables': {'p': {'bounds': {'upper': 'cost'}}}}],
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
def test_a_later_patch_is_laid_on_what_the_earlier_ones_make(patches, field, value):
    """Patches are laid in the order given, so a project patch overrides a pathway patch without a nested call."""
    assert field(override(DISPATCH_MODEL, patches)) == value


def test_a_patch_adds_a_dimension_and_may_restate_one_it_shares():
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
def test_a_patch_that_restates_a_shared_entry_gives_it_its_own_description(base, patch, read, description):
    """A restatement with other prose was refused as a change of the space, and then accepted with its prose dropped."""
    assert read(override(base, [patch])) == description, "the patch's description, not the base's"


@pytest.mark.parametrize(
    'restated',
    [
        pytest.param({'dtype': 'int', 'ordered': False}, id='written-false'),
        pytest.param({'ordered': False}, id='false-alone'),
        pytest.param({'ordered': None}, id='null'),
    ],
)
def test_a_patch_that_withdraws_ordered_is_refused(restated):
    """`ordered: null` over an ordered dimension was refused by the schema, without the rewrite."""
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
            {'dimensions': {'snapshot': None}},
            'remove the entries written over it one at a time',
            id='removed',
        ),
    ],
)
def test_a_patch_that_rewrites_a_dimension_is_refused(patch, says):
    """A dimension changed under the expressions already written over it is a different spec, silently."""
    with pytest.raises(LanguageError) as raised:
        override(DISPATCH_MODEL, [patch])
    assert says in str(raised.value), 'the refusal names the rewrite rather than only what is wrong'


@pytest.mark.parametrize(
    'restated',
    [
        pytest.param({}, id='no-field'),
        pytest.param({'dim': 'snapshot'}, id='another-dimension'),
    ],
)
def test_a_patch_that_restates_a_mapping_apart_is_refused_with_the_rewrite(restated):
    """A mapping the schema refuses on its own was refused by the schema, without the patch or the rewrite."""
    with pytest.raises(LanguageError, match=r"patch '#1' declares the mapping 'port\[bus\]'") as raised:
        override(SURFACE, [{'mappings': {'port': {'bus': restated}}}])
    assert 'Restate the mapping as its base declares it' in str(raised.value), 'the refusal names the rewrite'


def test_a_misspelled_key_in_a_restated_mapping_names_the_key_it_meant():
    """A restatement that misspells a key is a typo, not a second declaration, so the near-miss is named."""
    with pytest.raises(SchemaError, match=r"unknown key 'dmi' in a mapping entry. Did you mean 'dim'\?"):
        override(SURFACE, [{'mappings': {'port': {'bus': {'dmi': 'bus'}}}}])


def test_a_patch_adds_a_mapping_and_removes_none():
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
def test_a_whole_section_set_to_null_is_refused(patch):
    """Nulling a section reads as emptying it, and laying it silently changed nothing at all."""
    with pytest.raises(LanguageError, match=r'removes nothing') as raised:
        override(DISPATCH_MODEL, [patch])
    assert 'one at a time' in str(raised.value), 'the refusal names the rewrite, which is one null per entry'


def test_the_objective_is_laid_over_field_by_field():
    laid = override(DISPATCH_MODEL, [{'objective': {'sense': 'maximize'}}])
    assert laid.objective is not None
    assert (laid.objective.sense, laid.objective.expression) == ('maximize', 'sum(p * cost)'), (
        'the sense the patch names changes, and the expression the base wrote stays'
    )


def test_the_objective_can_be_removed_and_the_model_is_a_feasibility_problem():
    laid = override(DISPATCH_MODEL, [{'objective': None}])
    assert laid.objective is None


def test_a_whole_objective_is_created_where_the_base_has_none():
    laid = override(FEASIBILITY, [{'objective': DISPATCH_MODEL['objective']}])
    assert laid.objective is not None


@pytest.mark.parametrize(
    ('patch', 'says'),
    [
        pytest.param(
            {'objective': None}, "Delete 'objective: null' from the patch", id='removing-one-that-is-not-there'
        ),
        pytest.param(
            {'objective': {'sense': 'maximize'}}, 'an objective needs `expression`', id='editing-one-that-is-not-there'
        ),
    ],
)
def test_an_objective_a_base_does_not_declare_is_refused(patch, says):
    with pytest.raises(LanguageError, match=r'does not declare') as raised:
        override(FEASIBILITY, [patch])
    assert says in str(raised.value)


def test_a_base_that_does_not_load_is_refused_though_a_patch_would_mend_it():
    """A base is a spec a framework ships, so one that does not load is refused before a patch reaches it."""
    unpriced = {**DISPATCH_MODEL, 'parameters': {k: v for k, v in DISPATCH_MODEL['parameters'].items() if k != 'cost'}}
    with pytest.raises(LanguageError, match=r"'cost' not found"):
        override(unpriced, [{'parameters': {'cost': {'dims': ['generator']}}}])


@pytest.mark.parametrize(
    ('kind', 'entry'),
    [
        pytest.param('parameters', {'dims': ['g'], 'dtype': 'bool'}, id='a-parameter'),
        pytest.param('expressions', {'dims': ['g']}, id='an-expression'),
    ],
)
def test_a_patch_creates_a_given_entry_of_every_kind(kind, entry):
    """`override` lays `given:` over by the kinds `merge` folds, so a kind added to one reaches the other."""
    laid = override(GIVEN_BASE, [{'given': {kind: {'r': entry}}}])
    assert getattr(laid.given, kind)['r'].dims == ('g',), 'the patch creates the entry with the frame it wrote'
    assert sorted(laid.given.variables) == ['p'], 'the kinds the patch did not name are still there'
