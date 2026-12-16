# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/parameters-variables-constraints.md`, Given, parameters, variables, objective and constraints: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import pytest

from mathspec import advice, merge, to_markdown, typeset
from mathspec._typesetting import FORMATS
from mathspec._validation import to_spec
from mathspec.errors import LanguageError
from tests.fixtures import (
    BALANCE,
    DISPATCH_MODEL,
    H_LABELS,
    INJECTOR,
    LAYER,
    MASKED_PAIR,
    PRICED,
    SMALL_MODEL,
    SUPPLY,
    SURFACE,
    section,
    small_spec,
    varied,
)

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


DUAL_BASE = varied(SMALL_MODEL, **{'constraints.lim': {'dims': ['g'], 'expression': 'p <= c'}})


class TestContract:
    def test_a_given_expression_prints_under_the_given_heading(self):
        given = section(to_markdown(BALANCE), 'Given')
        assert '`injection`' in given
        assert 'an expression another file defines' in given, 'the legend says what kind of thing the file reads'


class TestRefusals:
    def test_what_a_program_reads_is_frozen_like_what_it_builds(self):
        program = to_spec(SUPPLY).program
        with pytest.raises(TypeError, match='does not support item assignment'):
            program.given.variables['p'] = program.given.variables['flow']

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

    def test_a_definition_over_a_dimension_the_reader_does_not_state_is_refused(self):
        narrow = {**BALANCE, 'given': {'expressions': {'injection': {'dims': ['bus']}}}}
        narrow = {**narrow, 'constraints': {'balance': {'dims': ['bus'], 'expression': 'injection == 0'}}}
        with pytest.raises(
            LanguageError,
            match=r"'#1' reads the given expression 'injection' as .*'#2' introduces it over \['bus', 'snapshot'\]",
        ):
            merge([narrow, INJECTOR])

    @pytest.mark.parametrize(
        ('entry', 'says'),
        [
            pytest.param({'dims': ['snapshot', 'nowhere']}, 'nowhere', id='a-frame-over-an-undeclared-dimension'),
            pytest.param({'dims': ['snapshot', 'snapshot']}, 'twice', id='a-frame-naming-one-dimension-twice'),
            pytest.param({'dims': ['snapshot'], 'bounds': {'lower': 0}}, 'bounds', id='bounds-the-owner-holds'),
            pytest.param({'dims': ['snapshot'], 'where': 'gen_cost > 0'}, 'where', id='a-mask-the-owner-holds'),
        ],
    )
    def test_a_given_entry_is_refused_where_it_oversteps(self, entry, says):
        with pytest.raises(LanguageError) as raised:
            to_spec({**SUPPLY, 'given': {'variables': {'flow': entry}}})
        assert says in str(raised.value)

    @pytest.mark.parametrize(
        ('entry', 'says'),
        [
            pytest.param({'dims': [], 'expression': 'sum(p) >= 0'}, 'expression', id='a-body-the-owner-holds'),
            pytest.param({'dims': [], 'sense': '<='}, 'sense', id='a-sense-nothing-here-could-check'),
        ],
    )
    def test_a_given_row_family_is_refused_where_it_oversteps(self, entry, says):
        with pytest.raises(LanguageError) as raised:
            to_spec({**LAYER, 'given': {**LAYER['given'], 'constraints': {'balance': entry}}})
        assert says in str(raised.value)

    @pytest.mark.parametrize(
        ('entry', 'says'),
        [
            pytest.param({'dims': ['nowhere']}, 'nowhere', id='a-frame-over-an-undeclared-dimension'),
            pytest.param({'dims': ['generator'], 'default': 0}, 'default', id='a-field-a-parameter-does-not-have'),
        ],
    )
    def test_a_given_parameter_is_refused_where_it_oversteps(self, entry, says):
        with pytest.raises(LanguageError) as raised:
            to_spec({**PRICED, 'given': {**PRICED['given'], 'parameters': {'gen_cost': entry}}})
        assert says in str(raised.value)

    def test_an_expression_both_defined_and_given_in_one_file_is_refused(self):
        both = {**BALANCE, 'expressions': {'injection': {'expression': '0'}}}
        with pytest.raises(LanguageError, match=r"Given expression 'injection' collides with the named expression"):
            to_spec(both)


class TestEdgeCases:
    def test_the_program_carries_one_of_sorted_and_the_dtype_str(self):
        dimension = small_spec(**{'dimensions.h': {'one_of': ['south', 'north']}}).program.dimensions['h']
        assert (dimension.dtype, dimension.one_of) == ('str', ('north', 'south')), (
            'the labels sorted by name, and str wherever a dtype is read'
        )

    @pytest.mark.parametrize(
        'upper',
        [
            pytest.param({}, id='omitted'),
            pytest.param({'upper': None}, id='null'),
        ],
    )
    def test_an_open_bound_is_null_in_the_file_and_in_the_program(self, upper):
        """`upper: null` was refused, though every other field a file may leave open takes `null`."""
        spec = to_spec(varied(DISPATCH_MODEL, **{'variables.p.bounds': {'lower': 0, **upper}}))
        assert spec.variables['p'].bounds.upper is None
        assert spec.program.variables['p'].upper is None, 'the program says the side is open rather than infinite'
        assert spec.to_dict()['variables']['p']['bounds'] == {'lower': 0}, 'an open bound is not written back out'

    @pytest.mark.parametrize(
        'patch',
        [
            pytest.param({'parameters.n': {'dims': ['g']}}, id='a-float'),
            pytest.param({'parameters.n': {'dims': ['g'], 'dtype': 'bool'}}, id='a-flag-reads-its-value'),
            pytest.param({'parameters.n': {'dims': ['g'], 'dtype': 'int', 'missing': 0}}, id='an-int-under-a-value'),
            pytest.param(
                {'parameters.n': {'dims': ['g'], 'dtype': 'str', 'missing': 'absent'}}, id='a-label-under-absent'
            ),
            pytest.param({'given.parameters.n': {'dims': ['g'], 'dtype': 'int'}}, id='a-given-int'),
            pytest.param({'parameters.n': {'dims': ['g'], 'dtype': 'int', 'where': 'flag'}}, id='a-masked-int'),
            pytest.param(
                {'parameters.n': {'dims': ['g'], 'dtype': 'int', 'missing': {'by': 'g[h]', 'fill': {'north': 0}}}},
                id='an-int-under-a-value-at-one-label',
            ),
        ],
    )
    def test_a_bare_parameter_whose_answer_needs_the_data_loads(self, patch):
        """The declaring file owns a given parameter's `missing:`, so this file cannot decide its rows."""
        spec = to_spec(varied(SMALL_MODEL, **patch, **H_LABELS, **{'variables.p.where': 'n'}))
        assert spec.program.variables['p'].where is not None, 'the bare name stays a mask'

    def test_a_parameter_mask_is_part_of_the_program(self):
        """A tool reads where a parameter has coordinates off the program, and the file writes the mask back."""
        spec = small_spec(**MASKED_PAIR)
        assert spec.program.parameters['w'].where is not None, 'the mask reaches the program'
        assert spec.program.parameters['w'].where.names_read == {'pair'}, 'the mask reads the mapping and nothing else'
        assert spec.program.parameters['c'].where is None, 'a parameter with no `where:` has every coordinate'
        assert to_spec(spec.to_yaml()).program == spec.program, 'the mask survives a round trip through YAML'

    @pytest.mark.parametrize(
        'declared',
        [
            pytest.param({'bounds': {'lower': 1, 'upper': 4}, 'missing': 0}, id='below-a-literal-lower-bound'),
            pytest.param({'bounds': {'lower': -10, 'upper': -1}, 'missing': 0}, id='above-a-literal-upper-bound'),
            pytest.param({'domain': 'integer', 'bounds': {'lower': 1}, 'missing': 0}, id='an-integer-with-a-minimum'),
        ],
    )
    def test_a_variable_number_outside_its_bounds_loads(self, declared):
        """`missing: 0` on a variable with `lower: 1` was refused, though the bounds hold only inside the mask."""
        spec = to_spec(varied(SMALL_MODEL, **{'variables.p': {'dims': ['g'], 'where': 'c', **declared}}))
        assert spec.program.variables['p'].missing == 0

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

    def test_the_dual_takes_its_frame_from_the_given_entry(self):
        assert to_markdown(LAYER).count(r'\lambda_{\mathrm{balance},b,t}') == 1, 'the dual prints once, over its frame'

    def test_a_given_row_family_prints_under_the_given_heading(self):
        given = section(to_markdown(LAYER), 'Given')
        assert '`balance`' in given
        assert 'reads the dual of' in given, 'the legend says what the file may do with it'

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

    def test_a_given_parameter_nothing_declares_stays_for_the_data_to_bind(self):
        composed = merge([PRICED, {'dimensions': {'snapshot': {'dtype': 'int'}}}])
        assert sorted(composed.program.given.parameters) == ['gen_cost', 'gen_on']

    def test_the_advice_names_a_given_parameter_as_data_a_consumer_binds(self):
        notes = {note.subject: note.text for note in advice(PRICED) if note.kind == 'given'}
        assert 'gen_cost' in notes and 'parameter' in notes['gen_cost']

    @pytest.mark.parametrize('fmt', sorted(FORMATS))
    def test_a_fragment_reading_an_expression_prints_in_every_format(self, fmt):
        assert typeset(BALANCE, fmt), f'{fmt} rendered nothing'

    def test_a_fragment_that_says_what_it_reads_loads_on_its_own(self):
        spec = to_spec(SUPPLY)
        assert sorted(spec.given.variables) == ['flow'], 'the column it reads is an entry like any other'
        assert sorted(spec.variables) == ['gen_p'], 'and it is not one of the columns this file introduces'

    def test_a_whole_model_writes_no_given_section(self):
        whole = to_spec({**SUPPLY, 'given': {}, 'constraints': {}})
        assert 'given' not in whole.to_dict(), 'an empty section is an absence, and is left out'

    def test_a_program_carries_the_column_it_reads_apart_from_the_ones_it_builds(self):
        """The distinction a builder needs: create this column, or use the one the host model provides."""
        program = to_spec(SUPPLY).program
        assert sorted(program.variables) == ['gen_p'], 'a build reads this group and creates a column for each'
        assert sorted(program.given.variables) == ['flow'], (
            'and uses, for each of these, the column the host model provides'
        )
        assert program.given.variables['flow'].dims == ('port', 'snapshot'), (
            'the frame is what a consumer checks against the host'
        )

    def test_the_advice_says_which_columns_a_consumer_has_to_bind(self):
        (note,) = [note for note in advice(SUPPLY) if note.kind == 'given']
        assert note.subject == 'flow'

    def test_a_given_column_in_the_objective_is_not_advised_unbounded(self):
        """The unboundedness pass reads a variable's bounds, and a given column's bounds are the owner's."""
        priced = {**SUPPLY, 'constraints': {}, 'objective': {'sense': 'minimize', 'expression': 'sum(flow)'}}
        assert not [note for note in advice(priced) if note.kind == 'unbounded']

    def test_an_expression_reads_a_given_column_as_it_reads_any_other(self):
        """Resolution and the dim algebra see one namespace, so the walk lands on the generator frame."""
        spec = to_spec(SUPPLY)
        assert spec.constraints['gen_injects'].dims == ('generator', 'snapshot')

    def test_a_dual_may_name_a_row_family_this_file_does_not_build(self):
        spec = to_spec(LAYER)
        assert sorted(spec.given.constraints) == ['balance']
        assert sorted(spec.constraints) == ['cap'], 'the row families it builds are its own, and that is not one'

    def test_the_program_carries_the_row_family_a_consumer_binds(self):
        program = to_spec(LAYER).program
        assert sorted(program.given.constraints) == ['balance']
        assert program.given.constraints['balance'].dims == ('bus', 'snapshot'), (
            'the frame is what a consumer checks against the host'
        )

    def test_a_program_carries_the_parameter_it_reads_apart_from_the_ones_it_declares(self):
        program = to_spec(PRICED).program
        assert sorted(program.parameters) == ['weight']
        assert program.given.parameters['gen_on'].dims == ('generator',)
        assert program.given.parameters['gen_on'].dtype == 'bool', (
            'a where compares against the dtype the reader states'
        )

    def test_a_given_parameter_is_read_in_a_bound_as_any_parameter_is(self):
        bounded = {
            **PRICED,
            'given': {**PRICED['given'], 'parameters': {'gen_p_max': {'dims': ['generator']}}},
            'variables': {'spill': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'gen_p_max'}}},
            'constraints': {},
            'objective': {'sense': 'minimize', 'expression': 'sum(spill + gen_p)'},
        }
        assert to_spec(bounded).variables['spill'].bounds.upper == 'gen_p_max'

    def test_a_fragment_reads_an_expression_it_does_not_define(self):
        spec = to_spec(BALANCE)
        assert sorted(spec.given.expressions) == ['injection']
        assert spec.constraints['balance'].dims == ('bus', 'snapshot'), 'the frame the reader states is the one read'

    def test_a_program_carries_the_expression_it_reads_apart_from_the_ones_it_defines(self):
        program = to_spec(BALANCE).program
        assert not program.expressions
        assert program.given.expressions['injection'].dims == ('bus', 'snapshot'), 'the dims sorted by name'

    def test_the_advice_names_a_given_expression(self):
        notes = {note.subject: note.text for note in advice(BALANCE) if note.kind == 'given'}
        assert 'injection' in notes and 'expression' in notes['injection']

    def test_a_dual_loads_in_an_expressions_entry(self):
        """The one place it is legal: an ``expressions:`` entry naming a declared constraint, which nothing in the math reads."""
        assert to_spec(varied(DUAL_BASE, expressions={'price': 'dual(lim)'})).expressions['price']
