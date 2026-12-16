# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/parameters-variables-constraints.md`, Given, parameters, variables, objective and constraints: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import pytest

from mathspec._validation import to_spec
from tests.fixtures import DISPATCH_MODEL, MASKED_PAIR, SMALL_MODEL, small_spec, varied
from tests.test_named import _LABELS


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
        spec = to_spec(varied(SMALL_MODEL, **patch, **_LABELS, **{'variables.p.where': 'n'}))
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
