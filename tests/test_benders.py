# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`benders`: one whole spec as the master and the subproblem of a Benders decomposition.

A constraint and a term of the objective go to the master when every variable
they read is first-stage, and to the subproblem otherwise. Each spec keeps only
the entries its own entries use. What leaves the subproblem without a dual, or
the objective without a split, is refused before anything is built.
"""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mathspec import benders, merge, rename, to_latex, to_spec
from mathspec.errors import LanguageError

if TYPE_CHECKING:
    from mathspec.spec import BendersSplit

#: Capacity of each technology, chosen once, then dispatched in every snapshot.
EXPANSION = {
    'dimensions': {'tech': {}, 'snapshot': {'dtype': 'int'}, 'site': {}},
    'parameters': {
        'invest_cost': {'dims': ['tech']},
        'cost': {'dims': ['tech']},
        'demand': {'dims': ['snapshot']},
        'cap_max': {'dims': ['tech'], 'description': 'the most a tech builds in a snapshot'},
        'site_area': {'dims': ['site']},
    },
    'conditions': {'buildable': {'condition': 'cap_max > 0'}},
    'variables': {
        'cap': {'dims': ['tech'], 'where': 'buildable', 'bounds': {'lower': 0, 'upper': 'cap_max'}},
        'gen': {'dims': ['tech', 'snapshot'], 'bounds': {'lower': 0}},
    },
    'expressions': {'invest': {'expression': 'sum(invest_cost * cap)'}},
    'constraints': {
        'within_cap': {'dims': ['tech', 'snapshot'], 'expression': 'gen <= cap'},
        'balance': {'dims': ['snapshot'], 'expression': 'sum(gen, over=tech) == demand'},
        'budget': {'dims': [], 'expression': 'sum(cap) <= 100'},
    },
    'assumptions': {
        'demand_positive': {'holds': 'demand >= 0'},
        'area_positive': {'holds': 'site_area > 0'},
    },
    'objective': {'sense': 'minimize', 'expression': 'invest + sum(cost * gen) - 5'},
}


def _with(**sections: object) -> dict[str, object]:
    """`EXPANSION` with each given section replaced or, given as ``None``, removed."""
    spec = deepcopy(EXPANSION)
    for section, value in sections.items():
        if value is None:
            spec.pop(section)
        else:
            spec[section] = value
    return spec


#: One directory per split: a `source.yaml`, its `first_stage.txt`, and the `master.yaml` and `sub.yaml` it
#: splits into, read and checked by hand. `docs/howto/see-a-benders-split.md` prints them.
CASES = Path(__file__).parent / 'benders'


@pytest.mark.parametrize('case', sorted(CASES.iterdir()), ids=lambda case: case.name)
def test_a_spec_splits_into_the_files_written_beside_it(case: Path):
    """Both files load and print through the same code, so each spec is compared whole: every entry, bound and row."""
    split = benders(case / 'source.yaml', (case / 'first_stage.txt').read_text().split())
    assert split.master.to_yaml() == to_spec(case / 'master.yaml').to_yaml()
    assert split.sub.to_yaml() == to_spec(case / 'sub.yaml').to_yaml()


@pytest.fixture(scope='module')
def split() -> BendersSplit:
    return benders(EXPANSION, ['cap'])


def test_each_constraint_goes_where_its_variables_are(split):
    assert set(split.master.constraints) == {'budget', 'optimality_cuts', 'feasibility_cuts'}, (
        'only budget reads first-stage variables alone'
    )
    assert set(split.sub.constraints) == {'within_cap', 'balance', 'cap_fixing'}, (
        'every constraint that reads gen stays, beside the fixing'
    )


def test_each_objective_term_goes_where_its_variables_are(split):
    """`invest` is a named expression over `cap`, and `- 5` reads no variable, so both go to the master."""
    assert split.master.objective is not None
    assert split.sub.objective is not None
    assert split.master.objective.expression == 'invest - 5 + recourse'
    assert split.sub.objective.expression == 'sum(cost * gen)'


def test_a_first_stage_variable_is_free_in_the_subproblem_and_bounded_in_the_master(split):
    assert split.sub.variables['cap'].bounds.lower is None
    assert split.sub.variables['cap'].bounds.upper is None
    assert split.sub.variables['cap'].where == 'buildable'
    assert split.master.variables['cap'] == to_spec(EXPANSION).variables['cap']


def test_the_fixing_constraint_holds_the_variable_to_its_parameter(split):
    fixing = split.sub.constraints[split.fixing['cap']]
    assert fixing.expression == 'cap == cap_fixed'
    assert fixing.dims == ('tech',)
    assert fixing.where == 'buildable', 'the fixing has a row only where the variable exists'
    assert split.sub.parameters[split.fixed['cap']].dims == ('tech',)


def test_the_cuts_are_stated_over_dimensions_whose_members_are_data(split):
    optimality, feasibility = split.optimality, split.feasibility
    assert split.master.constraints[optimality.constraint].expression == (
        'recourse >= optimality_constant + sum(cap_optimality_slope * cap, over=tech)'
    )
    assert split.master.constraints[feasibility.constraint].expression == (
        'sum(cap_feasibility_slope * cap, over=tech) <= feasibility_constant'
    )
    assert split.master.parameters[optimality.slopes['cap']].dims == ('optimality_cut', 'tech')
    assert split.master.dimensions[feasibility.dimension].dtype == 'int'
    assert split.master.variables[split.recourse].bounds.lower == split.recourse_lower


def test_each_spec_keeps_only_what_its_entries_use(split):
    """`site` and `site_area` are used by nothing but an assumption, so neither spec asks for their data."""
    assert set(split.master.parameters) == {
        'invest_cost',
        'cap_max',
        'recourse_lower',
        'optimality_constant',
        'feasibility_constant',
        'cap_optimality_slope',
        'cap_feasibility_slope',
    }, 'the master reads no cost, demand or site_area'
    assert set(split.sub.parameters) == {'cost', 'demand', 'cap_max', 'cap_fixed'}, 'only the master reads invest_cost'
    assert set(split.master.dimensions) == {'tech', 'optimality_cut', 'feasibility_cut'}
    assert set(split.sub.dimensions) == {'tech', 'snapshot'}
    assert set(split.master.expressions) == {'invest'}
    assert set(split.sub.expressions) == set(), 'invest reads cap only for the master objective'
    assert set(split.master.assumptions) == set(), 'demand_positive is about data the master does not read'
    assert set(split.sub.assumptions) == {'demand_positive'}


def test_a_description_does_not_keep_an_entry():
    """The description of `cap_max` spells `tech` and `snapshot`, which only an entry in use keeps."""
    spec = _with(parameters={**EXPANSION['parameters'], 'invest_cost': {'dims': ['tech'], 'description': 'site'}})
    assert 'site' not in benders(spec, ['cap']).master.dimensions


def test_a_macro_argument_does_not_keep_the_parameter_it_shares_a_name_with():
    """The formal `cost` of `spend` is not the parameter `cost`, which only the subproblem reads."""
    spec = _with(
        macros={'spend': {'args': ['cost', 'v'], 'template': 'sum(cost * v)'}},
        objective={'expression': 'spend(invest_cost, cap) + sum(cost * gen)'},
    )
    assert 'cost' not in benders(spec, ['cap']).master.parameters


def test_an_assumption_that_reads_both_stages_is_in_neither_spec():
    """It reads `invest_cost`, which only the master reads, and `cost`, which only the subproblem reads."""
    spec = _with(assumptions={'dearer_to_build': {'holds': 'invest_cost > cost'}})
    split = benders(spec, ['cap'])
    assert 'dearer_to_build' not in split.master.assumptions, 'the master does not read cost'
    assert 'dearer_to_build' not in split.sub.assumptions, 'the subproblem does not read invest_cost'


def test_a_keyword_at_a_call_does_not_keep_the_parameter_it_shares_a_name_with():
    """`cost=` names the macro's keyword, not the parameter `cost`, which only the subproblem reads.

    The split read every name token of an entry, the keyword of a call
    included, so the master asked for `cost`'s data and never read it.
    """
    spec = _with(
        macros={'spend': {'args': ['v'], 'kwargs': ['cost'], 'template': 'sum(cost * v)'}},
        objective={'expression': 'spend(cap, cost=invest_cost) + sum(cost * gen)'},
    )
    assert 'cost' not in benders(spec, ['cap']).master.parameters


def test_the_split_is_the_same_every_time(split):
    again = benders(EXPANSION, ['cap'])
    assert again.master.to_yaml() == split.master.to_yaml()
    assert again.sub.to_yaml() == split.sub.to_yaml()


def test_both_specs_print(split):
    assert r'\mathit{recourse}' in to_latex(split.master)
    assert r'\mathrm{cap}^{\mathrm{fixed}}' in to_latex(split.sub)


def test_a_composed_spec_splits_like_a_written_one():
    cost = {
        'dimensions': {'tech': {}},
        'given': {'variables': {'cap': {'dims': ['tech']}}},
        'parameters': {'invest_cost': {'dims': ['tech']}},
        'expressions': {'invest': {'expression': 'sum(invest_cost * cap)'}},
    }
    rest = _with(expressions=None, parameters={k: v for k, v in EXPANSION['parameters'].items() if k != 'invest_cost'})
    rest['given'] = {'expressions': {'invest': {'dims': []}}}
    assert set(benders(merge([rest, cost]), ['cap']).master.constraints) == {
        'budget',
        'optimality_cuts',
        'feasibility_cuts',
    }


def test_a_spec_without_an_objective_splits_into_a_feasibility_subproblem():
    split = benders(_with(objective=None), ['cap'])
    assert split.sub.objective is None
    assert split.master.objective is not None
    assert split.master.objective.expression == 'recourse'


def test_an_objective_of_first_stage_terms_leaves_the_subproblem_a_zero_objective():
    split = benders(_with(objective={'expression': 'invest'}), ['cap'])
    assert split.sub.objective is not None
    assert split.sub.objective.expression == '0'


@pytest.mark.parametrize(
    ('spec', 'first_stage', 'match'),
    [
        pytest.param(
            EXPANSION, ['capp'], "names 'capp', which is not a variable. Did you mean 'cap'?", id='not-a-variable'
        ),
        pytest.param(EXPANSION, [], 'names no variable, so the master decides nothing', id='empty'),
        pytest.param(EXPANSION, ['cap', 'gen'], 'names every variable', id='every-variable'),
        pytest.param(
            _with(objective={'sense': 'maximize', 'expression': '-invest'}),
            ['cap'],
            "'sense: maximize'. Write 'sense: minimize' and negate the expression",
            id='maximize',
        ),
        pytest.param(
            _with(objective={'expression': 'sum(invest_cost * cap + cost * gen)'}),
            ['cap'],
            "reads the first-stage variable 'cap' and the variable 'gen'. Write them as two sums",
            id='mixed-term',
        ),
        pytest.param(
            _with(variables={**EXPANSION['variables'], 'gen': {'dims': ['tech', 'snapshot'], 'domain': 'integer'}}),
            ['cap'],
            "the variable 'gen' is integer and stays in the subproblem, which then has no dual. Make it first-stage",
            id='integer-in-sub',
        ),
        pytest.param(
            _with(
                constraints={
                    **EXPANSION['constraints'],
                    'within_cap': {'dims': ['tech', 'snapshot'], 'expression': 'gen <= cap * cap'},
                }
            ),
            ['cap'],
            "the constraint 'within_cap' multiplies two variables and stays in the subproblem",
            id='quadratic-constraint-in-sub',
        ),
        pytest.param(
            _with(
                constraints={
                    **EXPANSION['constraints'],
                    'within_cap': {'dims': ['tech', 'snapshot'], 'expression': 'gen <= gen * cap'},
                }
            ),
            ['cap'],
            "the constraint 'within_cap' multiplies two variables",
            id='first-times-second-stage',
        ),
        pytest.param(
            _with(objective={'expression': 'invest + sum(gen * gen)'}),
            ['cap'],
            "the objective term 'sum(gen * gen)' multiplies two variables",
            id='quadratic-term-in-sub',
        ),
        pytest.param(
            _with(given={'parameters': {'price': {'dims': []}}}),
            ['cap'],
            "lists 'price' under 'given:', so it is a fragment",
            id='fragment',
        ),
        pytest.param(
            _with(variables={**EXPANSION['variables'], 'recourse': {'dims': []}}),
            ['cap'],
            "benders adds an entry named 'recourse', which the variable 'recourse' already has",
            id='name-collision',
        ),
    ],
)
def test_a_split_without_a_dual_or_a_whole_spec_is_refused(spec, first_stage, match):
    with pytest.raises(LanguageError, match=re.escape(match)):
        benders(spec, first_stage)


SOS = {
    'dimensions': {'bp': {'dtype': 'int', 'ordered': True}},
    'parameters': {'bp_x': {'dims': ['bp']}},
    'variables': {
        'cap': {'dims': [], 'bounds': {'lower': 0}},
        'w': {'dims': ['bp'], 'bounds': {'lower': 0, 'upper': 1}},
    },
    'constraints': {
        'convex': {'dims': [], 'expression': 'sum(w, over=bp) == 1'},
        'reach': {'dims': [], 'expression': 'cap <= sum(w * bp_x, over=bp)'},
    },
    'sos': {'curve': {'variable': 'w', 'along': 'bp', 'type': 2}},
    'objective': {'expression': 'cap'},
}


def test_an_sos_set_in_the_subproblem_is_refused():
    with pytest.raises(LanguageError, match="the sos entry 'curve' is over 'w', which is not first-stage"):
        benders(SOS, ['cap'])


def test_an_sos_set_over_a_first_stage_variable_goes_to_the_master():
    assert set(benders(SOS, ['w']).master.sos) == {'curve'}


def test_a_piecewise_entry_in_the_subproblem_is_refused():
    spec = to_spec(Path(__file__).resolve().parents[1] / 'examples' / 'piecewise_lp.yaml')
    with pytest.raises(LanguageError, match="the piecewise entry 'cost_curve' reads the variable"):
        benders(spec, ['dispatch'])


def test_a_string_for_first_stage_is_refused():
    with pytest.raises(TypeError, match=r"Write \['cap'\]"):
        benders(EXPANSION, 'cap')  # pyright: ignore[reportArgumentType]


def test_a_renamed_spec_splits_once_the_collision_is_gone():
    clash = _with(variables={**EXPANSION['variables'], 'recourse': {'dims': [], 'bounds': {'lower': 0}}})
    clash['objective'] = {'expression': 'invest + sum(cost * gen) + recourse'}
    assert benders(rename(clash, {'recourse': 'reserve'}), ['cap']).master.objective is not None
