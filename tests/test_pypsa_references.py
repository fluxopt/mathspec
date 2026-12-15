# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""What the PyPSA references pin the spec files to, without any engine."""

from __future__ import annotations

import importlib
import json
import math
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from mathspec import merge, override, to_spec, typeset
from mathspec._canonical import canonical_yaml
from mathspec._exclusivity import Special, Subject, _evaluate, _Grid, _subject_of
from mathspec._piecewise import _UNGATED, Emitted
from mathspec._typesetting import FORMATS
from mathspec._yaml import read_yaml
from mathspec.errors import LanguageError
from tests.fixtures import BALANCE, EXAMPLES
from tests.test_expansion import DEMAND, FLEET
from tools.gallery import PATCHED, _names_for, _stands_for, split_index
from tools.pypsa_split import SOURCE, SUM_HOME, Model, _term_entry, fragments

if TYPE_CHECKING:
    from mathspec.program import Mask
    from mathspec.spec import Spec


ROOT = Path(__file__).resolve().parent.parent
REFERENCES = ROOT / 'examples' / 'references' / 'pypsa'
RECORDED = json.loads((REFERENCES / 'references.json').read_text())
RUNGS = sorted(path.stem for path in REFERENCES.glob('rung_*.py'))
SCRIPT = REFERENCES / 'reference.py'
RUNG_TABLES = (REFERENCES / 'README.md').read_text()

BASE = to_spec(ROOT / 'examples' / 'pypsa.yaml')
SPECS = {'pypsa.yaml': BASE, **{page: override(base, [patch]) for page, (base, patch) in PATCHED.items()}}
MODELS = list(SPECS.values())
#: The linopy suffix of each row and column a `piecewise:` entry expands to, by the field of `Emitted` that names it.
LINOPY_SUFFIX = {
    'chord': 'chord',
    'domain_lo': 'domain_lo',
    'domain_hi': 'domain_hi',
    'delta': 'delta',
    'order': 'order_binary',
    'delta_bound': 'delta_bound',
    'fill_order': 'fill_order',
    'binary_order': 'binary_order',
    'active_bound': 'active_bound',
}


def _piecewise_names(model: Spec) -> tuple[set[str], set[str]]:
    """The rows and the columns the expansion of *model*'s `piecewise:` entries writes, by the names linopy gives them."""
    names = {}
    for name, entry in model.piecewise.items():
        aux = _stands_for(name, entry.description)
        curve = model.program.piecewise[name]
        emitted = Emitted.of(name, curve)
        names |= {getattr(emitted, field): f'{aux}_{suffix}' for field, suffix in LINOPY_SUFFIX.items()}
        for row, link in zip(emitted.links, curve.links, strict=True):
            names[row] = names[row + _UNGATED] = f'{aux}_{"link" if link.sign == "==" else "output_link"}'
    expanded = model.expand('piecewise')
    return (
        {linopy for name, linopy in names.items() if name in expanded.constraints},
        {linopy for name, linopy in names.items() if name in expanded.variables},
    )


PIECEWISE = [_piecewise_names(m) for m in MODELS]
ROWS_DECLARED = {
    *(n for m in MODELS for name, entry in m.constraints.items() for n in _names_for(name, entry.description)),
    *(n for rows, _ in PIECEWISE for n in rows),
}
COLUMNS_DECLARED = {
    *(n for m in MODELS for name, entry in m.variables.items() for n in _names_for(name, entry.description)),
    *(n for _, columns in PIECEWISE for n in columns),
}
#: The five GlobalConstraint formulas open with their *type* — PyPSA names
#: those rows after each row's own label, so they are matched through the
#: recorded type and sense instead of by name.
GC_TYPES = {name for name in ROWS_DECLARED if not name[0].isupper()}
#: A rung that records a PyPSA bug PyPSA raises on has no rows, columns or global constraints of its own.
BUILT = [record for record in RECORDED.values() if 'raises' not in record.get('diverges', {})]
RECORDED_ROWS: set[str] = set().union(*(record['rows'] for record in BUILT))
RECORDED_COLUMNS: set[str] = set().union(*(record['columns'] for record in BUILT))
GC_RECORDED: dict[str, dict] = {label: gc for record in BUILT for label, gc in record['global_constraints'].items()}
DIVERGED = {stem: record for stem, record in RECORDED.items() if 'diverges' in record}


@pytest.mark.parametrize('key', ['spine', *RUNGS])
def test_the_rung_tables_link_every_reference_script_once(key: str):
    assert RUNG_TABLES.count(f'({key}.py)') == 1, 'each script is linked under the one rung it solves'


@pytest.mark.parametrize('rung', RUNGS)
def test_every_rung_script_adds_to_the_spine(rung: str):
    text = (REFERENCES / f'{rung}.py').read_text()
    assert 'pypsa.Network()' in text or ('n = spine.build()' in text and 'n.add(' in text), (
        'a rung is the spine plus its own n.add calls, or a whole network of its own'
    )


@pytest.mark.parametrize('rung', RUNGS)
def test_no_rung_fetches_the_network_it_records(rung: str):
    """`reference.py` reads the model under review off the script, which needs the data in it."""
    text = (REFERENCES / f'{rung}.py').read_text()
    assert 'pypsa.examples' not in text, (
        'a rung states its network rather than downloading one — write out the n.add calls that build it'
    )


def test_every_rung_script_has_a_recorded_solve():
    assert set(RUNGS) == set(RECORDED), (
        'a rung folder without a record, or a record without a folder — run reference.py, or delete the orphan'
    )


@pytest.mark.parametrize('stem', sorted(RECORDED), ids=sorted(RECORDED))
def test_the_record_is_from_the_pinned_pypsa(stem: str):
    pinned = re.search(r'"pypsa @ git\+https://github\.com/PyPSA/PyPSA@([0-9a-f]{40})"', SCRIPT.read_text())
    assert pinned is not None, 'reference.py pins pypsa to a commit in its PEP 723 block'
    built = re.search(r'\+g([0-9a-f]+)$', RECORDED[stem]['pypsa'])
    assert built is not None and pinned.group(1).startswith(built.group(1)), (
        'the recorded solve is from another pypsa than the script pins — re-run it in the pinned environment'
    )


@pytest.mark.parametrize('stem', sorted(RECORDED), ids=sorted(RECORDED))
def test_the_recorded_solve_is_usable_as_an_oracle(stem: str):
    recorded = RECORDED[stem]
    assert math.isfinite(recorded['objective']), 'an oracle needs a finite objective'
    if recorded in BUILT:
        assert recorded['rows'], 'an oracle needs the row counts an engine would compare'


@pytest.mark.parametrize('stem', sorted(DIVERGED), ids=sorted(DIVERGED))
def test_a_divergence_names_its_issue_and_what_pypsa_gives_instead(stem: str):
    recorded = RECORDED[stem]
    diverges = recorded['diverges']
    module = (REFERENCES / f'{stem}.py').read_text()
    assert f'ISSUE = {diverges["issue"]}' in module, 'the record names the issue its rung script names'
    assert f'PyPSA/PyPSA#{diverges["issue"]}' in RUNG_TABLES, 'the rung tables link the issue a rung records'
    assert 'raises' in diverges or not math.isclose(diverges['objective'], recorded['objective'], rel_tol=1e-9), (
        'a divergence records what PyPSA gives instead of the intended objective: an exception or another objective'
    )


def test_pypsa_builds_no_variable_the_files_do_not_declare():
    unmatched = RECORDED_COLUMNS - COLUMNS_DECLARED - {'objective_constant'}
    assert not unmatched, f'pypsa builds these and the files declare nothing that stands for them: {sorted(unmatched)}'


def test_every_declared_variable_is_built_by_some_reference():
    unbuilt = COLUMNS_DECLARED - RECORDED_COLUMNS
    assert not unbuilt, f'no reference network builds these declared variables — extend a fixture: {sorted(unbuilt)}'


def _stated(name: str, row: str) -> bool:
    """A declared name carries `{k}` or `{s}` where PyPSA names a family of rows, one per segment or scenario."""
    return re.fullmatch(re.sub(r'\\\{[a-z]\\\}', '.+', re.escape(name)), row) is not None


def _entries(spec: Spec, section: str) -> dict[str, Any]:
    """The entries of *section* by name, a mapping under ``subject[mapping]``."""
    if section != 'mappings':
        return dict(getattr(spec, section))
    return {
        f'{subject}[{name}]': entry for subject, mappings in spec.mappings.items() for name, entry in mappings.items()
    }


@pytest.mark.parametrize('page', sorted(PATCHED))
def test_a_patch_keeps_the_pypsa_name_of_what_it_changes(page: str):
    """A patch rewrites entries of the base; a rewritten name keeps its PyPSA name and its dtype, or it has drifted."""
    own = SPECS[page]
    drifted = []
    for section in ('parameters', 'mappings', 'variables', 'constraints'):
        theirs, ours = _entries(BASE, section), _entries(own, section)
        for name in set(theirs) & set(ours):
            if (theirs[name].description or '').split(' — ')[0] != (ours[name].description or '').split(' — ')[0]:
                drifted.append(f'{section}.{name}: description')
            if section == 'parameters' and theirs[name].dtype != ours[name].dtype:
                drifted.append(f'{section}.{name}: dtype')
    assert not drifted, f'{page} drifted from pypsa.yaml on {sorted(drifted)}'


def test_pypsa_builds_no_row_the_files_do_not_declare():
    named = {row for row in RECORDED_ROWS if not row.startswith('GlobalConstraint-')}
    unmatched = {row for row in named if not any(_stated(name, row) for name in ROWS_DECLARED)}
    assert not unmatched, f'pypsa builds these and the files declare nothing that stands for them: {sorted(unmatched)}'


def test_every_declared_row_is_built_by_some_reference():
    unbuilt = {name for name in ROWS_DECLARED - GC_TYPES if not any(_stated(name, row) for row in RECORDED_ROWS)}
    assert not unbuilt, f'no reference network builds these declared rows — extend a fixture: {sorted(unbuilt)}'


def _admits(mask: Mask, component: str, unit: dict[str, bool | float]) -> bool:
    """Whether a mask over one component's own parameters holds for a unit with those values, read by the exclusivity check."""
    cell = {Subject('param', f'{component}_{name}'): value for name, value in unit.items()}
    return _evaluate(mask.root, cell, _Grid({}, {((), id(atom)): _subject_of(atom) for atom in mask.atoms}, {}))


@pytest.mark.parametrize('component', ['Generator', 'Link', 'Process'])
def test_a_fixed_modular_committable_unit_gets_only_its_per_module_commitment_rows(component: str):
    """PyPSA/PyPSA#1901: the file built `com-p-*` and `maint-status-*` for rung 8's `array`, which PyPSA master does not."""
    unit = {'committable': True, 'p_nom_extendable': False, 'p_nom_mod': 5.0, 'maintainable': True, 'active': True}
    families = ('com_p_', 'com_mod_p_', 'maint_status_', 'maint_modstatus_')
    admitted = {
        name.removeprefix(f'{component}_')
        for name, entry in BASE.program.constraints.items()
        if name.removeprefix(f'{component}_').startswith(families) and _admits(entry.where, component, unit)
    }
    assert admitted == {
        'com_mod_p_lower',
        'com_mod_p_upper',
        'maint_modstatus_le_status',
        'maint_modstatus_le_maint',
        'maint_modstatus_lb',
    }, 'a fixed modular committable unit gets the per-module rows and no whole-unit ones'


@pytest.mark.parametrize(
    ('section', 'name'),
    [
        *(('variables', name) for name in ('CVaR_a', 'CVaR_theta', 'CVaR')),
        *(('constraints', name) for name in ('CVaR_excess', 'CVaR_def')),
        *(
            ('assumptions', f'{component}_marginal_cost_quadratic_without_risk_preference')
            for component in ('Generator', 'Link', 'Process', 'StorageUnit', 'Store')
        ),
    ],
)
def test_the_cvar_entries_stand_exactly_where_a_risk_preference_is_set(section: str, name: str):
    """PyPSA builds the CVaR columns and rows, and refuses a quadratic cost, under any risk preference (`optimize.py:497`, `:506-513`)."""
    mask = getattr(BASE.program, section)[name].where
    assert mask is not None, 'the entry stands only where a risk preference is set'
    grid = _Grid({}, {((), id(atom)): _subject_of(atom) for atom in mask.atoms}, {})
    stands = {
        omega: _evaluate(mask.root, {Subject('param', 'CVaR_omega'): omega}, grid) for omega in (Special.NULL, 0.0, 0.3)
    }
    assert stands == {Special.NULL: False, 0.0: True, 0.3: True}, (
        'the entry stands under a risk preference of any weight, zero included, and not without one'
    )


@pytest.mark.parametrize('component', ['Link', 'Process'])
def test_a_delayed_port_assumes_one_generators_weighting_over_the_horizon(component: str):
    """PyPSA lags a delayed port by elapsed time in `generators` weighting (`multiports.py:100-133`), the file by whole snapshots (#783)."""
    assumed = BASE.assumptions[f'{component}_output_delay_under_uniform_weighting']
    mask = BASE.program.assumptions[f'{component}_output_delay_under_uniform_weighting'].where
    grid = _Grid({}, {((), id(atom)): _subject_of(atom) for atom in mask.atoms}, {})
    checked = {
        delay: _evaluate(mask.root, {Subject('param', f'{component}_output_delay'): delay}, grid) for delay in (0, 1)
    }
    assert checked == {0: False, 1: True}, (
        'the weighting is checked for a delayed port and not for one that delivers at once'
    )
    assert assumed.holds == (
        "snapshot_weightings_generators == shift(snapshot_weightings_generators, along=snapshot, offset=1, edge='wrap')"
    ), 'every snapshot weighs what the one before it weighs, the last against the first, so the weighting is one value'


@pytest.mark.parametrize(
    ('component', 'attr'),
    [
        ('Generator', 'p_nom'),
        ('Link', 'p_nom'),
        ('Process', 'p_nom'),
        ('Line', 's_nom'),
        ('Transformer', 's_nom'),
        ('StorageUnit', 'p_nom'),
        ('Store', 'e_nom'),
    ],
)
def test_a_build_stands_only_for_an_extendable_unit_that_is_active(component: str, attr: str):
    """PyPSA builds `{c}-{attr}`, `{c}-n_mod` and their rows over `c.extendables` and `c.active_assets` (`variables.py:359`, `:387`, `constraints.py:949`, `:1967`) (#883)."""
    entries = {
        'variables': [f'{component}_{attr}_ext', f'{component}_n_mod'],
        'constraints': [
            f'{component}_ext_{attr}_lower',
            f'{component}_ext_{attr}_upper',
            f'{component}_{attr}_set',
            f'{component}_{attr}_modularity',
        ],
    }
    unit = {f'{attr}_extendable': True, f'{attr}_mod': 20.0, f'{attr}_max': 50.0, f'{attr}_set': 10.0}
    stands = {
        (name, active): _admits(getattr(BASE.program, section)[name].where, component, {**unit, 'active_asset': active})
        for section, names in entries.items()
        for name in names
        for active in (True, False)
    }
    assert stands == {(name, active): active for name, active in stands}, (
        'the build, its module count and their rows stand for an extendable unit exactly where it is active'
    )


def test_the_spine_weightings_are_generic():
    """At weighting 1.0 a missing hours factor builds the identical matrix and passes every gate."""
    sys.path.insert(0, str(REFERENCES))
    weightings = importlib.import_module('spine').WEIGHTINGS
    for name, values in weightings.items():
        assert len(set(values)) > 1, f'{name} weightings are constant — a swapped or dropped factor cannot show'
        assert 1.0 not in values, f'{name} carries a 1.0 — the identity a missing factor hides behind'


@pytest.mark.parametrize('label', sorted(GC_RECORDED), ids=str)
def test_a_global_constraint_row_has_an_entry_of_its_recorded_type_and_sense(label: str):
    gc = GC_RECORDED[label]
    matching = [
        name
        for m in MODELS
        for name, entry in m.constraints.items()
        if _stands_for(name, entry.description) == gc['type'] and f"'{gc['sense']}'" in (entry.where or '')
    ]
    assert matching, f'no declared entry takes a {gc["type"]} row of sense {gc["sense"]}'


# ---------------------------------------------------------------------------
# `examples/pypsa.yaml` is the superset that collapses to the standard PyPSA model.
# ---------------------------------------------------------------------------


STANDARD = read_yaml(Path(__file__).resolve().parent / 'fixtures' / 'pypsa_standard_shape.yaml')
ALL = to_spec(str(EXAMPLES / 'pypsa.yaml'))

#: capacity is chosen once, before the future is known, so it spans no scenario
SCENARIO_FREE_VARIABLES = {
    'Generator_n_mod',
    'Link_n_mod',
    'Process_n_mod',
    'Generator_p_nom_ext',
    'Link_p_nom_ext',
    'StorageUnit_p_nom_ext',
    'Store_e_nom_ext',
    'Line_s_nom_ext',
    'Process_p_nom_ext',
    'Transformer_s_nom_ext',
}


def _dims(entry: Any) -> list[str]:
    return list(entry.dims or [])


def test_every_standard_name_survives():
    sections = {
        'parameters': ALL.parameters,
        'mappings': {f'{subject}[{name}]' for subject, mappings in ALL.mappings.items() for name in mappings},
        'variables': ALL.variables,
        'expressions': ALL.expressions,
        'constraints': ALL.constraints,
    }
    dropped = {
        f'{section}.{name}' for section, present in sections.items() for name in set(STANDARD[section]) - set(present)
    }
    assert not dropped, f'the unified file lost {sorted(dropped)} — it must keep every standard name'


def test_a_variable_gains_scenario_only_when_it_is_second_stage():
    wrong = {
        name: _dims(ALL.variables[name])
        for name, dims in STANDARD['variables'].items()
        if _dims(ALL.variables[name]) != sorted(dims if name in SCENARIO_FREE_VARIABLES else ['scenario', *dims])
    }
    assert not wrong, f'these variables carry the wrong frame: {wrong}'


def test_a_standard_constraint_changes_frame_only_by_scenario():
    wrong = {
        name: _dims(ALL.constraints[name])
        for name, dims in STANDARD['constraints'].items()
        if _dims(ALL.constraints[name]) not in (sorted(dims), sorted(['scenario', *dims]))
    }
    assert not wrong, f'a standard row may gain only scenario; these differ: {wrong}'


def test_a_standard_parameter_changes_frame_only_by_scenario_and_period():
    """A transformer's phase-shift cycle weight gains both: it is read per scenario, over each period's cycles."""
    gains = ([], ['scenario'], ['period'], ['scenario', 'period'])
    wrong = {
        name: _dims(ALL.parameters[name])
        for name, dims in STANDARD['parameters'].items()
        if _dims(ALL.parameters[name]) not in [sorted([*gain, *dims]) for gain in gains]
    }
    assert not wrong, f'a standard parameter may gain only scenario and period; these differ: {wrong}'


#: PyPSA refuses a difference across scenarios in these attributes and in what is derived from them
INVARIANT_SUFFIXES = ('_extendable', '_committable', '_nom_mod', '_active', '_capital_weight', '_type')


def test_what_pypsa_holds_equal_across_scenarios_spans_no_scenario():
    spanning = sorted(
        name
        for name, entry in ALL.parameters.items()
        if name.endswith(INVARIANT_SUFFIXES) and 'scenario' in _dims(entry)
    )
    assert not spanning, f'PyPSA refuses these to differ by scenario, so they carry no scenario: {spanning}'


def test_the_extra_axes_and_rows_are_declared():
    assert {'scenario', 'period', 'carrier'} <= set(ALL.dimensions), 'the three extra axes are declared'
    assert {'CVaR_a', 'CVaR_theta', 'CVaR'} <= set(ALL.variables), 'the CVaR variables are declared'
    assert {'CVaR_excess', 'CVaR_def', 'Carrier_growth_limit'} <= set(ALL.constraints), (
        'the CVaR rows and the carrier growth limit are declared'
    )
    assert 'scenario_opex' in ALL.expressions, 'the per-scenario operating cost is a named expression'


def test_omega_blends_expectation_and_tail_in_the_objective():
    assert ALL.objective.expression == 'total_cost', 'the objective reads the system cost'
    assert 'risk_weighted_opex' in ALL.expressions['total_cost'].expression, 'the system cost carries opex at risk'
    expr = ALL.expressions['risk_weighted_opex'].expression
    assert all(term in expr for term in ('CVaR_omega', 'scenario_weight', 'scenario_opex', 'CVaR')), (
        'the objective prices expected opex by scenario weight and blends the tail by omega'
    )


# ---------------------------------------------------------------------------
# `examples/pypsa/` is `examples/pypsa.yaml` cut into topic fragments, and `merge` gives the same model back.
# ---------------------------------------------------------------------------


FOLDER = Path(__file__).resolve().parent.parent / 'examples' / 'pypsa'
PATHS = {path.stem: path for path in sorted(FOLDER.glob('*.yaml'))}


@pytest.fixture(scope='module')
def model() -> Model:
    return Model()


@pytest.mark.parametrize('name', sorted(PATHS))
def test_a_fragment_loads_on_its_own(name):
    assert to_spec(PATHS[name]).program


def test_the_fragments_merge_to_the_one_file(model):
    merged = merge(list(PATHS.values()), description=model.data['description'])
    assert canonical_yaml(merged) == canonical_yaml(to_spec(SOURCE))
    assert not merged.program.given, 'every name a fragment reads, another fragment declares'


def test_each_sum_is_its_terms_by_name_and_each_term_stays(model):
    merged = merge(list(PATHS.values()))
    assert merged.expressions['Bus_injection'].expression == (
        'FlowBased_injection + Generator_injection + Line_injection + Link_injection + Load_injection'
        ' + Process_injection'
        ' + StorageUnit_injection + Store_injection + Transformer_injection'
    ), 'the terms in the order the files are given in'
    assert set(model.terms) <= set(merged.expressions), 'every term is a named expression of the composed spec'


def test_the_fragments_are_what_the_splitter_writes(model):
    written = fragments(model)
    assert sorted(written) == sorted(PATHS), 'one file per topic, and no stale one'
    assert all(PATHS[name].read_text() == text for name, text in written.items())


#: What a model may leave out, as the fragment names or name prefixes it
#: drops. A component comes as a family; security reads the branches. The
#: reader of a sum no model goes without is not listed: leaving it out leaves
#: its terms with nothing else reading them, which the test below holds.
OPTIONAL = [
    'carrier',
    'cost',
    'global_constraints flow_based',
    'security',
    'flow_based',
    'load',
    'storage_unit',
    'store',
    'generator',
    'link flow_based',
    'process',
    'generator_ramping',
    'link_ramping',
    'process_ramping',
    'line security',
    'transformer security',
    'line transformer security power_flow',
]


def _family(name: str, dropped: list[str]) -> bool:
    return any(name == d or (name.startswith(f'{d}_') and d in ('generator', 'link', 'process')) for d in dropped)


@pytest.mark.parametrize('dropped', OPTIONAL, ids=[d.replace(' ', '+') for d in OPTIONAL])
def test_leaving_a_topic_out_leaves_a_whole_model(dropped):
    kept = {name: path for name, path in PATHS.items() if not _family(name, dropped.split())}
    assert len(kept) < len(PATHS), f'{dropped} names a fragment'
    assert not merge(list(kept.values())).program.given, f'nothing that stays reads what {dropped} declares'


def test_every_sum_is_read_with_its_description_in_one_fragment_that_adds_nothing(model):
    described = {
        name: sorted(
            stem
            for stem, path in PATHS.items()
            if (g := (spec := to_spec(path)).given.expressions.get(name))
            and g.description
            and all(e.adds_to != name for e in spec.expressions.values())
        )
        for name in model.sums
    }
    assert described == {name: [SUM_HOME.get(name, 'settings')] for name in model.sums}, (
        'the reader of a sum no model goes without carries its description, and settings carries the rest'
    )


@pytest.mark.parametrize(
    ('dropped', 'sum_name'),
    [
        pytest.param('network', 'Bus_injection', id='the-bus-balance'),
        pytest.param('power_flow', 'Cycle_angle_sum', id='kirchhoff-with-the-branches-kept'),
    ],
)
def test_leaving_out_the_reader_of_a_sum_no_model_goes_without_is_refused(dropped, sum_name):
    """Only the terms read the sum without its reader, so they write into a name nothing else reads."""
    kept = {name: path for name, path in PATHS.items() if name != dropped}
    with pytest.raises(LanguageError, match=rf"add a term to '{sum_name}', and no other fragment reads it"):
        merge(list(kept.values()))


@pytest.mark.parametrize('fmt', sorted(FORMATS))
def test_every_fragment_and_the_composition_print(fmt):
    assert all(typeset(path, fmt) for path in PATHS.values()), f'a fragment rendered nothing in {fmt}'
    assert typeset(merge(list(PATHS.values())), fmt)


@pytest.mark.parametrize(
    'source',
    [
        pytest.param('  Name: a + b', id='one-line'),
        pytest.param('  Name: >-\n      a\n      + b', id='folded'),
        pytest.param('  Name:\n    expression: a + b', id='mapping'),
        pytest.param('  Name: {expression: a + b}', id='flow-mapping'),
        pytest.param('  Name: a\n    + b', id='one-line-continued'),
    ],
)
def test_a_term_entry_carries_its_body_in_every_source_form(source):
    """A body the head line does not hold whole was dropped or nested."""
    assert yaml.safe_load(_term_entry(source, 'hub')) == {'Name': {'expression': 'a + b', 'adds_to': 'hub'}}


def test_the_split_index_names_a_hub_once_per_fragment_and_needs_a_described_reader():
    """A fragment with two terms into one sum adds to it once, and a sum nobody reads with a description has no reader to name."""
    twice = {
        **FLEET,
        'expressions': {
            **FLEET['expressions'],
            'curtailment': {'expression': 'sum(gen_p, over=generator, by=generator[bus])', 'adds_to': 'injection'},
        },
    }
    specs = {'balance': to_spec(BALANCE), 'fleet': to_spec(twice), 'demand': to_spec(DEMAND)}
    purpose = {'balance': 'The balance', 'fleet': 'The fleet', 'demand': 'The demand'}
    index = split_index(specs, lambda name: f'{name}.md', purpose)
    assert '| [fleet](fleet.md) | The fleet | 1 | `injection` |' in index, 'two terms into one sum, listed once'
    assert '[`demand_injection`](demand.md), [`curtailment`](fleet.md), [`generator_injection`](fleet.md)' in index, (
        'every term of the fragment, by fragment then by name'
    )
    with pytest.raises(ValueError, match=r"no fragment that reads 'injection' without adding to it describes it"):
        split_index({'fleet': specs['fleet'], 'demand': specs['demand']}, lambda name: f'{name}.md', purpose)
