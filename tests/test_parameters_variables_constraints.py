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
