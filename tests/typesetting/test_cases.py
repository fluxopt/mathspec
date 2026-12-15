# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""A cased expression is the one named expression that prints: once, as a definition, and its uses name it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mathspec import to_latex, to_spec, typeset
from mathspec._typesetting.symbols import chosen_expressions
from tests.fixtures import DISPATCH_MODEL as DISPATCH
from tests.fixtures import varied
from tests.typesetting.fixtures import EVERY_FORMAT

if TYPE_CHECKING:
    from mathspec._typesetting import FormatName
    from mathspec._typesetting.format import Format

#: One region and the fallback. `opening` is a column and `otherwise` a scalar,
#: so the cases alone would not give a quantity its shape — the `dims` does.
BY_REGION = {
    'dims': ['snapshot', 'generator'],
    'cases': {'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max'}},
    'otherwise': 0,
}

#: The dispatch model, with a quantity defined by region and a constraint using it.
CASED = varied(
    DISPATCH,
    **{
        'expressions.headroom': BY_REGION,
        'constraints.spare': {'dims': ['snapshot', 'generator'], 'expression': 'p <= headroom'},
    },
)

#: One cased expression reached only through another's case. `opening_cost` has
#: no variable of its own — its route to one runs through `headroom`.
_NESTED = varied(
    CASED,
    **{
        'expressions.headroom.cases.opening.expression': 'p',
        'expressions.opening_cost.dims': ['snapshot', 'generator'],
        'expressions.opening_cost.cases': {
            'opening': {'when': 'position(snapshot) == 0', 'expression': 'headroom * cost'},
        },
        'expressions.opening_cost.otherwise': 0,
        'constraints.spare.expression': 'p <= opening_cost',
    },
)


@EVERY_FORMAT
def test_a_cased_expression_is_the_exception_that_keeps_its_name(name: FormatName, fmt: Format):
    """The other way round — the block inlined at each use — is what the AST does and the wrong thing to print: a block three arms tall puts whatever follows it beside its middle row."""
    rendered = typeset(CASED, name, legend=False)
    indexed = fmt.subscript(fmt.upright('headroom'), ['g', 't'])
    assert rendered.count(indexed) == 2, (
        'one use and one definition, no more — counted indexed, because Typst spells a row label and an upright '
        'symbol the same way and only the symbol carries the dims'
    )
    titles = ('Variable domains', 'Definitions', 'Objective', 'Subject to')
    assert sorted(titles, key=rendered.find) == list(titles), (
        'the definition has a section of its own, after the domains and before the objective'
    )


def test_a_variable_reached_through_another_cased_expression_still_prints_chosen():
    """The given/chosen cut follows the whole chain, not one link of it."""
    assert chosen_expressions(to_spec(_NESTED).program) == {'headroom', 'opening_cost'}, (
        'the chain is followed to its end, so both are chosen'
    )


def test_the_table_may_rename_a_named_expression_cased_or_plain():
    """Both print under their own name, so both are the table's to spell."""
    tex = to_latex(CASED, symbols={'notation': 'latex', 'names': {'headroom': r'\bar h'}}, legend=False)
    assert r'\bar h_{g,t}' in tex

    plain = varied(DISPATCH, **{'expressions.supply': 'sum(p, over=generator)'})
    tex = to_latex(plain, symbols={'notation': 'latex', 'names': {'supply': 's'}}, legend=False)
    assert 's_{t} & =' in tex, 'the definition prints under the spelling the table gave'
