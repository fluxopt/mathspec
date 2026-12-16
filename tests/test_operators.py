# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/operators.md`, Operators: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

from mathspec._resolution import Namespace
from tests.fixtures import small_spec, where_of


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
