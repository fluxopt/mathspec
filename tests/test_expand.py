# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`Spec.expand`: what it takes, what comes back, and what data still attaches to it."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mathspec import to_spec
from tests.fixtures import EXAMPLES, spec_of, varied
from tests.test_sos import CURVE
from tools.render_tex import models

#: The curve masked by one of its own values parameters, the one entry whose
#: rows sit on more than the file's own names.
MASKED = varied(
    CURVE,
    **{
        'parameters.bp_x.missing': 0,
        'parameters.bp_y.missing': 0,
        'piecewise.cost_curve.method': 'lp',
        'piecewise.cost_curve.where': 'bp_x',
        'piecewise.cost_curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=']},
    },
)

#: One directory per rule: a `before.yaml`, and the `after.yaml` it expands to,
#: written by hand. A name ending in `-piecewise` or `-sos` asks for that kind
#: alone, and any other name asks for both.
PAIRS = Path(__file__).parent / 'expand'


#: Every model the repository ships, which is what the sources invariant is
#: asserted over — the same corpus the LaTeX gate renders.
MODELS = models()


@pytest.mark.parametrize('case', sorted(PAIRS.iterdir()), ids=lambda case: case.name)
def test_a_model_expands_to_the_file_written_beside_it(case: Path):
    """Both files load and print through the same code, so `after.yaml` may leave a default out and still be compared whole: every name, bound, row and assumption."""
    kinds = [kind for kind in ('piecewise', 'sos') if case.name.endswith(f'-{kind}')]
    expanded = to_spec(case / 'before.yaml').expand(*kinds)

    assert expanded.to_yaml() == to_spec(case / 'after.yaml').to_yaml()


@pytest.mark.parametrize(
    'kinds',
    [
        pytest.param(('reformulate',), id='a-verb-rather-than-a-kind'),
        pytest.param(('piecewise', 'sos1'), id='one-known-and-one-not'),
    ],
)
def test_a_kind_this_language_does_not_have_is_refused_naming_both(kinds):
    with pytest.raises(ValueError, match=re.escape("is not a formulation. Expand 'piecewise' and 'sos'")):
        spec_of(CURVE).expand(*kinds)


#: The two methods a curve is exact for only under a condition on its numbers,
#: which is the contract an expansion must not drop.
ASSUMED = [
    pytest.param(EXAMPLES / 'piecewise_lp.yaml', id='lp'),
    pytest.param(EXAMPLES / 'piecewise.yaml', id='convex'),
]


@pytest.mark.parametrize('model', ASSUMED)
def test_what_a_curve_assumes_of_its_numbers_rides_on_the_expansion_too(model):
    """`lp` and `convex` are exact only for a curve of the right shape, which no load decides."""
    spec = spec_of(model)
    stated = spec.expand('piecewise').program.assumptions
    written_out = spec.expand().program.assumptions

    assert {'cost_curve_increasing', 'cost_curve_curvature'} <= set(stated), (
        'the breakpoints increase and the curve bends one way, both checked where the data is'
    )
    assert written_out == stated, 'and the expansion carries every condition the entry came with'
