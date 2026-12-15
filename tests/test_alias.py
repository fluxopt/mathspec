# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""A dimension that is an alias of another: the same labels under a second name, so an entry is over them twice."""

from typing import Any

import pytest

from mathspec import to_spec, typeset
from mathspec.errors import LanguageError
from tests.fixtures import SMALL_MODEL, varied

#: `g` twice: `from_g` is an alias of it, `link` a parameter over both, and a constraint reading the far end.
TWICE: dict[str, Any] = varied(
    SMALL_MODEL,
    **{
        'dimensions.from_g': {'alias': 'g'},
        'parameters.link': {'dims': ['from_g', 'g'], 'missing': 0},
        'constraints.inflow': {'dims': ['g'], 'expression': 'p == sum(link * at(p, by=from_g[g]), over=from_g)'},
    },
)


@pytest.mark.parametrize('fmt', ['markdown', 'latex', 'typst'])
def test_an_alias_prints_as_a_primed_index_over_the_same_set(fmt: str):
    """The read through the alias is the identity, so the far end prints at the primed index, not through a function."""
    out = typeset(to_spec(TWICE), fmt)
    assert "g'" in out, 'the alias is the index of g, primed'
    assert 'from_g(' not in out and 'g(' not in out.replace("g'", ''), 'the identity table prints no function'


@pytest.mark.parametrize(
    ('patch', 'message'),
    [
        pytest.param(
            {'dimensions.from_g': {'alias': 'g', 'dtype': 'int'}},
            "is an alias of 'g', and takes its dtype, labels and order from it. Delete dtype:, or set it on 'g'.",
            id='a-dtype-of-its-own',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'g', 'ordered': False}},
            'Delete ordered:',
            id='an-order-of-its-own',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'g', 'over': ['g']}},
            'Delete over:',
            id='members-of-its-own',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'nope'}},
            "Dimension 'from_g': alias: 'nope' is no declared dimension.",
            id='an-undeclared-dimension',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'from_g'}},
            "Dimension 'from_g': alias: 'from_g' is the dimension itself.",
            id='itself',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'g'}, 'dimensions.to_g': {'alias': 'from_g'}},
            "Dimension 'to_g': alias: 'from_g' is an alias of 'g' itself. Write alias: g.",
            id='an-alias-of-an-alias',
        ),
        pytest.param(
            {'dimensions.from_g': {'alias': 'g'}, 'mappings.from_g.h': {'dim': 'h'}},
            "mappings: 'from_g' is an alias of 'g', and an alias has no mappings of its own. Declare them on the "
            'dimension it is an alias of: mappings: g:.',
            id='a-mapping-under-the-alias',
        ),
    ],
)
def test_an_alias_that_says_more_or_less_than_its_dimension_is_refused(patch: dict[str, Any], message: str):
    with pytest.raises(LanguageError) as caught:
        to_spec(varied(SMALL_MODEL, **patch))
    assert message in str(caught.value)


@pytest.mark.parametrize(
    ('frame', 'expression', 'indexed'),
    [
        pytest.param(['g'], 'p == sum(sum(w, over=g), over=from_g, by=from_g[g])', "w_{g',g''}", id='under-g'),
        pytest.param(['from_g', 'g'], 'x == sum(sum(w, over=g), over=from_g)', "w_{g'',g'''}", id='under-both'),
        pytest.param(['from_g', 'g'], 'x == sum(sum(w, over=from_g), over=g)', "w_{g''',g''}", id='under-both-swapped'),
    ],
)
def test_a_sum_inside_an_entry_over_the_alias_takes_an_index_of_its_own(
    frame: list[str], expression: str, indexed: str
):
    """A sum over `g` inside a sum over its alias printed `w_{g',g'}`: its dummy took the alias's own index."""
    spec = to_spec(
        varied(
            SMALL_MODEL,
            **{
                'dimensions.from_g': {'alias': 'g'},
                'variables.w': {'dims': ['from_g', 'g']},
                'variables.x': {'dims': ['from_g', 'g']},
                'constraints.out': {'dims': frame, 'expression': expression},
            },
        )
    )
    assert indexed in typeset(spec, 'markdown'), 'each sum takes an index no dimension and no enclosing sum prints'


def test_a_condition_compares_the_label_an_alias_reads():
    """`from_g[g] == 'a'` was refused as a column of a dimension: a condition did not read the mapping the alias implies."""
    out = typeset(to_spec(varied(TWICE, **{'parameters.link.where': "from_g[g] == 'a'"})), 'markdown')
    assert "only where $`g' = " in out, 'the condition reads the label at the primed index'
