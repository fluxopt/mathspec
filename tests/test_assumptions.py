# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/assumptions.md`, Assumptions: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import pytest

from tests.fixtures import small_spec


class TestContract:
    @pytest.mark.parametrize(
        'entry',
        [
            pytest.param('c <= k', id='two-parameters'),
            pytest.param('c <= 0.5 * k', id='arithmetic-on-a-side'),
            pytest.param('sum(c, over=g) >= k', id='a-reduction-on-a-side'),
            pytest.param("g[h] == 'north' AND c > 0", id='a-mapping-and-a-connective'),
            pytest.param({'holds': 'c > 0', 'where': 'flag'}, id='a-where-of-its-own'),
            pytest.param({'holds': 'c > 0', 'description': 'costs are positive'}, id='a-description'),
        ],
    )
    def test_an_entry_the_language_admits(self, entry):
        spec = small_spec(assumptions={'sound': entry})
        assert set(spec.assumptions) == {'sound'}, 'the entry loads under the name the file wrote'
