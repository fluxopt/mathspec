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

from mathspec import merge, override, to_spec
from mathspec._canonical import canonical_yaml
from mathspec._exclusivity import Subject, _evaluate, _Grid, _subject_of
from mathspec._piecewise import _UNGATED, Emitted
from mathspec._yaml import read_yaml
from tests.fixtures import EXAMPLES
from tools.gallery import PATCHED, _names_for, _stands_for
from tools.pypsa_split import SOURCE, Model, _term_entry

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
"""The linopy suffix of each row and column a `piecewise:` entry expands to, by the field of `Emitted` that names it."""


def _piecewise_names(model: Spec) -> tuple[set[str], set[str]]:
    """The rows and the columns the expansion of *model*'s `piecewise:` entries writes, by the names linopy gives them."""
    names = {}
    for name, entry in model.piecewise.items():
        prefix = _stands_for(name, entry.description)
        curve = model.program.piecewise[name]
        emitted = Emitted.of(name, curve)
        names |= {getattr(emitted, field): f'{prefix}_{suffix}' for field, suffix in LINOPY_SUFFIX.items()}
        for row, link in zip(emitted.links, curve.links, strict=True):
            names[row] = names[row + _UNGATED] = f'{prefix}_{"link" if link.sign == "==" else "output_link"}'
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
GC_TYPES = {name for name in ROWS_DECLARED if not name[0].isupper()}
"""The five GlobalConstraint formulas open with their *type* — PyPSA names
those rows after each row's own label, so they are matched through the
recorded type and sense instead of by name."""
BUILT = [record for record in RECORDED.values() if 'raises' not in record.get('diverges', {})]
"""A rung that records a PyPSA bug PyPSA raises on has no rows, columns or global constraints of its own."""
RECORDED_ROWS: set[str] = set().union(*(record['rows'] for record in BUILT))
RECORDED_COLUMNS: set[str] = set().union(*(record['columns'] for record in BUILT))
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
    extra = RECORDED_COLUMNS - COLUMNS_DECLARED - {'objective_constant'}
    assert not extra, f'pypsa builds these and the files declare nothing that stands for them: {sorted(extra)}'


def test_every_declared_variable_is_built_by_some_reference():
    missing = COLUMNS_DECLARED - RECORDED_COLUMNS
    assert not missing, f'no reference network builds these declared variables — extend a fixture: {sorted(missing)}'


def _stated(name: str, row: str) -> bool:
    """A declared name carries `{k}` or `{s}` where PyPSA names a family of rows, one per segment or scenario."""
    return re.fullmatch(re.sub(r'\\\{[a-z]\\\}', '.+', re.escape(name)), row) is not None


def test_pypsa_builds_no_row_the_files_do_not_declare():
    named = {row for row in RECORDED_ROWS if not row.startswith('GlobalConstraint-')}
    extra = {row for row in named if not any(_stated(name, row) for name in ROWS_DECLARED)}
    assert not extra, f'pypsa builds these and the files declare nothing that stands for them: {sorted(extra)}'


def test_every_declared_row_is_built_by_some_reference():
    missing = {name for name in ROWS_DECLARED - GC_TYPES if not any(_stated(name, row) for row in RECORDED_ROWS)}
    assert not missing, f'no reference network builds these declared rows — extend a fixture: {sorted(missing)}'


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
    sys.path.insert(0, str(REFERENCES))
    weightings = importlib.import_module('spine').WEIGHTINGS
    for name, values in weightings.items():
        assert len(set(values)) > 1, f'{name} weightings are constant — a swapped or dropped factor cannot show'
        assert 1.0 not in values, f'{name} carries a 1.0 — the identity a missing factor hides behind'


STANDARD = read_yaml(Path(__file__).resolve().parent / 'fixtures' / 'pypsa_standard_shape.yaml')
ALL = to_spec(str(EXAMPLES / 'pypsa.yaml'))


def _dims(entry: Any) -> list[str]:
    return list(entry.dims or [])


def test_a_standard_constraint_changes_frame_only_by_scenario():
    wrong = {
        name: _dims(ALL.constraints[name])
        for name, dims in STANDARD['constraints'].items()
        if _dims(ALL.constraints[name]) not in (sorted(dims), sorted(['scenario', *dims]))
    }
    assert not wrong, f'a standard row may gain only scenario; these differ: {wrong}'


def test_a_standard_parameter_changes_frame_only_by_scenario_and_period():
    gains = ([], ['scenario'], ['period'], ['scenario', 'period'])
    wrong = {
        name: _dims(ALL.parameters[name])
        for name, dims in STANDARD['parameters'].items()
        if _dims(ALL.parameters[name]) not in [sorted([*gain, *dims]) for gain in gains]
    }
    assert not wrong, f'a standard parameter may gain only scenario and period; these differ: {wrong}'


FOLDER = Path(__file__).resolve().parent.parent / 'examples' / 'pypsa'
PATHS = {path.stem: path for path in sorted(FOLDER.glob('*.yaml'))}


@pytest.fixture(scope='module')
def model() -> Model:
    return Model()


def test_the_fragments_merge_to_the_one_file(model):
    merged = merge(list(PATHS.values()), description=model.data['description'])
    assert canonical_yaml(merged) == canonical_yaml(to_spec(SOURCE))
    assert not merged.program.given, 'every name a fragment reads, another fragment declares'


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
"""What a model may leave out, as the fragment names or name prefixes it
drops. A component comes as a family; security reads the branches. The
reader of a sum no model goes without is not listed: leaving it out leaves
its terms with nothing else reading them, which the test below holds."""


def _family(name: str, dropped: list[str]) -> bool:
    return any(name == d or (name.startswith(f'{d}_') and d in ('generator', 'link', 'process')) for d in dropped)


@pytest.mark.parametrize('dropped', OPTIONAL, ids=[d.replace(' ', '+') for d in OPTIONAL])
def test_leaving_a_topic_out_leaves_a_whole_model(dropped):
    kept = {name: path for name, path in PATHS.items() if not _family(name, dropped.split())}
    assert len(kept) < len(PATHS), f'{dropped} names a fragment'
    assert not merge(list(kept.values())).program.given, f'nothing that stays reads what {dropped} declares'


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
    assert yaml.safe_load(_term_entry(source, 'hub')) == {'Name': {'expression': 'a + b', 'adds_to': 'hub'}}
