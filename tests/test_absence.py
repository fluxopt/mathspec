# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/absence.md`, Absence and `where`: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mathspec._typesetting import FORMATS, typeset
from mathspec._validation import to_spec
from mathspec.program import MissingBy
from tests.fixtures import MASKED_PAIR, SMALL_MODEL, small_spec, varied
from tests.test_named import _LABELS

if TYPE_CHECKING:
    from mathspec._typesetting import FormatName


class TestContract:
    @pytest.mark.parametrize('fmt', FORMATS)
    def test_the_legend_says_where_a_parameter_has_coordinates(self, fmt: FormatName):
        spec = small_spec(**MASKED_PAIR, **{'variables.q.bounds': {'upper': 'w'}})
        row = next(line for line in typeset(spec, fmt).splitlines() if 'only where' in line)
        assert 'cal(A)' in row or 'mathcal{A}' in row, 'the legend row names the set of pairs the mask reads'
        assert row.index('only where') < row.index('where the data has no row'), 'the mask comes before the fill'


class TestEdgeCases:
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
        ('patch', 'read'),
        [
            pytest.param(
                {
                    'dimensions.b': {'one_of': ['x', 'y']},
                    'dimensions.pair': {'over': ['g', 'b']},
                    'parameters.w': {'dims': ['pair'], 'missing': {'by': 'pair[b]', 'fill': {'x': 0}, 'otherwise': 1}},
                },
                MissingBy('pair', 'b', {'x': 0}, 1),
                id='a-member-of-a-dimension',
            ),
            pytest.param(
                {
                    **_LABELS,
                    'dimensions.h2': {'alias': 'h'},
                    'parameters.w': {'dims': ['h2'], 'missing': {'by': 'h2[h]', 'fill': {'north': 0}, 'otherwise': 1}},
                },
                MissingBy('h2', 'h', {'north': 0}, 1),
                id='the-dimension-an-alias-names',
            ),
        ],
    )
    def test_a_parameter_reads_a_missing_row_by_a_member_or_an_aliased_dimension(self, patch, read):
        """`by:` takes the columns `at(..., by=)` takes, so a member and the dimension an alias names are two."""
        spec = small_spec(**patch)
        assert spec.program.parameters['w'].missing == read
        for fmt in FORMATS:
            assert f'{read.by}[{read.column}]' in typeset(spec, fmt), f'the {fmt} legend names the column read'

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

    @pytest.mark.parametrize(
        'patch',
        [
            pytest.param(
                {'parameters.c.missing': 1, 'constraints.cap': {'dims': ['g'], 'expression': 'p / c <= 1'}},
                id='a-divisor-under-another-value',
            ),
            pytest.param(
                {'parameters.c.missing': 0, 'constraints.cap': {'dims': ['g'], 'expression': 'p * c <= 1'}},
                id='a-factor-under-zero',
            ),
            pytest.param(
                {'parameters.c.missing': 0, 'constraints.cap': {'dims': ['g'], 'expression': 'p / (c + 1) <= 1'}},
                id='zero-inside-a-divisor',
            ),
        ],
    )
    def test_a_parameter_read_as_zero_loads_where_it_divides_nothing(self, patch):
        assert to_spec(varied(SMALL_MODEL, **patch)).program.constraints['cap'] is not None

    @pytest.mark.parametrize(
        'divisor',
        [
            pytest.param('shift(c, along=g, offset=1, edge=1)', id='another-edge'),
            pytest.param("shift(c, along=g, offset=1, edge='wrap')", id='a-wrap'),
            pytest.param('shift(c, along=g, offset=1, edge=0) + 1', id='an-addend-the-edge-does-not-zero'),
        ],
    )
    def test_a_divisor_a_shift_fills_with_another_value_loads(self, divisor):
        spec = to_spec(
            varied(SMALL_MODEL, **{'constraints.cap': {'dims': ['g'], 'expression': f'p / ({divisor}) <= 1'}})
        )
        assert 'cap' in spec.program.constraints
