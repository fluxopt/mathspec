# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/operators.md`, Operators: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import re

import pytest

from mathspec import to_spec
from mathspec._resolution import Namespace
from mathspec.errors import DimensionError
from tests.fixtures import SMALL_MODEL, refusal_of, small_spec, varied, where_of


class TestRefusals:
    @pytest.mark.parametrize(
        ('operand', 'call', 'patch'),
        [
            pytest.param('q', 'sum(q, over=h, by=g[g])', {}, id='over-names-only-columns'),
            pytest.param(
                'qt',
                'sum(qt, over=[h, t], by=g[g])',
                {'dimensions.t': {}, 'variables.qt': {'dims': ['g', 'h', 't']}},
                id='over-names-a-dimension-beside-the-columns',
            ),
        ],
    )
    def test_the_rewrite_a_sum_grouped_by_the_whole_key_names_is_one_the_language_takes(self, operand, call, patch):
        message = refusal_of(**{'constraints.k': {'dims': ['g'], 'expression': f'{call} >= 0'}}, **patch)
        named = re.search(r'Write (.*?), or group', message)
        assert named is not None, f'the refusal holds out no call to write instead: {message}'
        rewrite = named.group(1).replace('...', operand)
        small_spec(**{'constraints.k': {'dims': ['g'], 'expression': f'{rewrite} >= 0'}}, **patch)

    @pytest.mark.parametrize(
        'constraints',
        [
            pytest.param({}, id='an-entry-nothing-reads'),
            pytest.param({'c': {'dims': ['g'], 'expression': 'p <= bad'}}, id='an-entry-a-constraint-reads'),
        ],
    )
    def test_a_plain_entry_that_breaks_a_dim_rule_is_refused_at_load_under_its_own_name(self, constraints):
        model = varied(SMALL_MODEL, expressions={'bad': {'expression': 'sum(k, over=g)'}}, constraints=constraints)
        with pytest.raises(DimensionError, match=r"(?m)^Named expression 'bad': sum\(over=g\)"):
            to_spec(model)


class TestEdgeCases:
    def test_a_reduction_on_a_side_leaves_the_frame_it_reduced(self):
        spec = small_spec(
            constraints={'t': {'dims': [], 'where': 'sum(c, over=g) >= k', 'expression': 'sum(p, over=g) <= k'}}
        )
        assert list(spec.constraints) == ['t'], 'a scalar constraint whose where reduces the frame it lacks loads'

    def test_a_count_reduces_the_dim_it_counts_along_away(self):
        """The count is one number per remaining coordinate, so a claim about each group needs no word for the group."""
        mask = where_of('count(q, over=h) >= 2', Namespace(small_spec()), 'probe')
        assert mask is not None
        assert sorted(mask.dims) == ['g'], "'q' is read over g and h, and h is counted away"
        assert mask.names_read == frozenset({'q'}), 'a consumer attaches what the counted condition reads'
