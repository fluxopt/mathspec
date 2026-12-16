# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT


"""`docs/reference/language/absence.md`, Absence and `where`: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mathspec._typesetting import FORMATS, typeset
from tests.fixtures import (
    MASKED_PAIR,
    small_spec,
)

if TYPE_CHECKING:
    from mathspec._typesetting import FormatName


class TestContract:
    @pytest.mark.parametrize('fmt', FORMATS)
    def test_the_legend_says_where_a_parameter_has_coordinates(self, fmt: FormatName):
        spec = small_spec(**MASKED_PAIR, **{'variables.q.bounds': {'upper': 'w'}})
        row = next(line for line in typeset(spec, fmt).splitlines() if 'only where' in line)
        assert 'cal(A)' in row or 'mathcal{A}' in row, 'the legend row names the set of pairs the mask reads'
        assert row.index('only where') < row.index('where the data has no row'), 'the mask comes before the fill'
