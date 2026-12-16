# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/absence.md`, Absence and `where`: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mathspec._typesetting import FORMATS, typeset
from mathspec._validation import to_spec
from tests.fixtures import MASKED_PAIR, SMALL_MODEL, small_spec, varied

if TYPE_CHECKING:
    from mathspec._typesetting import FormatName


class TestContract:
    @pytest.mark.parametrize('fmt', FORMATS)
    def test_the_legend_says_where_a_parameter_has_coordinates(self, fmt: FormatName):
        spec = small_spec(**MASKED_PAIR, **{'variables.q.bounds': {'upper': 'w'}})
        row = next(line for line in typeset(spec, fmt).splitlines() if 'only where' in line)
        assert 'cal(A)' in row or 'mathcal{A}' in row, 'the legend row names the set of pairs the mask reads'
        assert row.index('only where') < row.index('where the data has no row'), 'the mask comes before the fill'

    @pytest.mark.parametrize(
        ('dtype', 'written', 'read'),
        [
            pytest.param('float', None, 'refused', id='left-out-is-refused'),
            pytest.param('float', 'absent', 'absent', id='absent'),
            pytest.param('str', 'absent', 'absent', id='absent-on-a-label'),
            pytest.param('float', 1, 1, id='a-number'),
            pytest.param('int', 2, 2, id='an-integer'),
            pytest.param('bool', True, True, id='a-flag'),
        ],
    )
    def test_a_parameter_says_what_a_missing_row_means(self, dtype, written, read):
        declared = {'dims': ['g'], 'dtype': dtype} | ({} if written is None else {'missing': written})
        spec = to_spec(varied(SMALL_MODEL, **{'parameters.c': declared}))
        assert spec.program.parameters['c'].missing == read

    @pytest.mark.parametrize(
        'declared',
        [
            pytest.param({'missing': 3}, id='a-number-on-a-continuous-variable'),
            pytest.param({'domain': 'binary', 'missing': 1}, id='one-on-a-binary-variable'),
            pytest.param({'domain': 'integer', 'missing': 2.0}, id='a-whole-float-on-an-integer-variable'),
            pytest.param({'bounds': {'lower': 0, 'upper': 10}, 'missing': 10}, id='on-a-literal-bound'),
            pytest.param({'bounds': {'upper': 'c'}, 'missing': 1e6}, id='a-parameter-bound-is-data'),
        ],
    )
    def test_a_variable_missing_inside_what_the_variable_takes_loads(self, declared):
        spec = to_spec(varied(SMALL_MODEL, **{'variables.p': {'dims': ['g'], 'where': 'c', **declared}}))
        assert spec.program.variables['p'].missing == declared['missing']
