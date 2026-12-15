# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Named sub-expressions and macros — YAML-defined, spec-local, expanded to core AST at load."""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from functools import partial

import pytest

from mathspec import advice, merge, override, to_markdown, to_spec, typeset, typeset_line
from mathspec._canonical import canonical_yaml
from mathspec._operators import BUILTIN_NAMES, OPERATOR_NAMES
from mathspec._resolution import Namespace
from mathspec._typesetting import FORMATS
from mathspec.errors import DimensionError, LanguageError
from mathspec.program import Axis, ExpressionReference, Multiply, ParameterReference, Sum, VariableReference
from tests.fixtures import (
    BALANCE,
    BUS_DIMS,
    BUS_FRAME,
    DISPATCH_MODEL,
    INJECTION,
    SMALL_MODEL,
    comparison_of,
    expression_of,
    section,
    spec_of,
    where_of,
)

WEIGHTED_SUM = {
    'args': ['array', 'weights'],
    'kwargs': ['over'],
    'template': 'sum(array * weights, over=over)',
}

spec = partial(spec_of, DISPATCH_MODEL)


def _resolved(text, ns):
    """*text* as its program tree, or as its two sides and the sense between them where it compares."""
    if any(op in text for op in ('<=', '>=', '==')):
        return comparison_of(text, ns, 'expression')
    return expression_of(text, ns, 'expression')


def _bodies(resolved):
    """*resolved* with every named expression's body standing bare where its name was."""
    if isinstance(resolved, ExpressionReference):
        return _bodies(resolved.body)
    if isinstance(resolved, tuple):
        return tuple(_bodies(part) for part in resolved)
    if is_dataclass(resolved) and not isinstance(resolved, type):
        return replace(resolved, **{f.name: _bodies(getattr(resolved, f.name)) for f in fields(resolved) if f.init})
    return resolved


@pytest.mark.parametrize(
    ('expressions', 'macros', 'call', 'want'),
    [
        pytest.param(
            {'gen_cost': 'p * cost'},
            {},
            'sum(gen_cost, over=generator)',
            'sum(p * cost, over=generator)',
            id='a-named-expression-splices',
        ),
        pytest.param(
            {'gen_cost': 'p * cost', 'total_cost': 'sum(gen_cost, over=generator)'},
            {},
            'total_cost + 1',
            'sum(p * cost, over=generator) + 1',
            id='named-expressions-nest',
        ),
        pytest.param(
            {'total_gen': 'sum(p, over=generator)'},
            {},
            'total_gen == load',
            'sum(p, over=generator) == load',
            id='a-comparison-at-the-top',
        ),
        pytest.param(
            {},
            {'weighted_sum': WEIGHTED_SUM},
            'weighted_sum(p, cost, over=generator)',
            'sum(p * cost, over=generator)',
            id='a-macro-expands',
        ),
        pytest.param(
            {},
            {'double': {'args': ['load'], 'template': 'load + load'}},
            'double(p)',
            'p + p',
            id='a-formal-shadows-the-model-name-it-shares',
        ),
        pytest.param(
            {'gen_cost': 'p * cost'},
            {'twice': {'args': ['x'], 'template': 'x + x'}},
            'twice(gen_cost)',
            '(p * cost) + (p * cost)',
            id='a-macro-argument-may-be-a-named-expression',
        ),
        pytest.param(
            {},
            {
                'total': {'args': ['x'], 'template': 'sum(x, over=generator)'},
                'total_cost': {'template': 'total(p * cost)'},
            },
            'total_cost()',
            'sum(p * cost, over=generator)',
            id='a-macro-body-may-call-a-macro',
        ),
        pytest.param(
            {'sc': 'm(p)'},
            {'m': {'args': ['sc'], 'template': 'sc + 1'}},
            'sc',
            'p + 1',
            id='a-formal-shadows-a-named-expression-so-it-is-not-a-cycle',
        ),
        pytest.param(
            {},
            {'tot': {'args': ['x'], 'kwargs': ['d'], 'template': 'sum(x, over=[d, snapshot])'}},
            'tot(p, d=generator)',
            'sum(p, over=[generator, snapshot])',
            id='a-formal-inside-a-list-takes-the-name-bound-to-it',
        ),
        pytest.param(
            {},
            {'tot': {'args': ['x'], 'kwargs': ['d'], 'template': 'sum(x, over=[d])'}},
            'tot(p, d=[snapshot, generator])',
            'sum(p, over=[snapshot, generator])',
            id='a-list-bound-to-a-formal-inside-a-list-is-spliced-in',
        ),
        pytest.param(
            {f'e{i}': f'e{i + 1} + 1' for i in range(80)} | {'e80': 'p'},
            {},
            'e0',
            ' + '.join(['p', *['1'] * 80]),
            id='a-long-acyclic-chain-expands',
        ),
    ],
)
def test_a_call_expands_to_core_ast(expressions, macros, call, want):
    """The math a call expands to is what `want` spells; a named expression's body arrives under the `ExpressionReference` node carrying its name, which `_bodies` inlines, as lowering does."""
    ns = Namespace(spec(expressions=expressions, macros=macros))
    assert _bodies(_resolved(call, ns)) == _resolved(want, ns)


def test_a_named_expression_arrives_under_the_node_carrying_its_name():
    ns = Namespace(spec(expressions={'gen_cost': 'p * cost'}))
    resolved = expression_of('sum(gen_cost, over=generator)', ns, 'e')
    frame = ('generator', 'snapshot')
    body = Multiply(VariableReference('p', dims=frame), ParameterReference('cost', dims=('generator',)), dims=frame)
    assert resolved == Sum(
        ExpressionReference('gen_cost', body, dims=frame), (Axis('generator'),), dims=('snapshot',)
    ), 'the body is inlined resolved and the name kept, for the typesetter to define it once'
    assert isinstance(resolved, Sum)
    assert resolved.operand is expression_of('gen_cost', ns, 'another use'), 'every use reads the one node'


@pytest.mark.parametrize(
    ('expressions', 'match'),
    [
        pytest.param({'a': 'b + 1', 'b': 'a + 1'}, 'circular expression reference: a -> b -> a', id='a-cycle'),
        pytest.param({'bad': 'p == load'}, 'holds a comparison', id='a-comparison'),
        pytest.param({'load': 'p * cost'}, 'collides with the parameter of the same name', id='a-parameter-collision'),
        pytest.param(
            {'broken': 'sum(nope, over=generator)'},
            "Named expression 'broken'",
            id='a-typo-in-a-named-expression',
        ),
    ],
)
def test_a_bad_named_expression_is_refused_at_load(expressions, match):
    with pytest.raises(LanguageError, match=match):
        spec(expressions=expressions)


@pytest.mark.parametrize(
    ('expressions', 'macros', 'chain'),
    [
        pytest.param({'a': 'b + 1', 'b': 'a + 1'}, {}, 'a -> b -> a', id='through-an-entry'),
        pytest.param(
            {'a': 'm(load)'}, {'m': {'args': ['x'], 'template': 'x + a'}}, 'a -> m -> a', id='through-a-macro'
        ),
        pytest.param(
            {'a': 'b + 1', 'b': 'm(1)'},
            {'m': {'args': ['x'], 'template': 'x + a'}},
            'a -> b -> m -> a',
            id='through-an-entry-and-a-macro',
        ),
        pytest.param(
            {
                'a': {'dims': ['snapshot'], 'cases': {'x': {'when': 'b > 0', 'expression': '1'}}, 'otherwise': '2'},
                'b': 'a + 1',
            },
            {},
            'a -> b -> a',
            id='through-the-when-of-a-case',
        ),
    ],
)
def test_a_cycle_is_reported_with_the_chain_that_closes_it(expressions, macros, chain):
    """A cycle closed through a macro was reported as `a -> a`, the macro left out, and one closed through a case's `when` was a `RecursionError`."""
    with pytest.raises(
        LanguageError, match=rf'circular expression reference: {chain}\. Remove one reference\.$'
    ) as exc:
        spec(expressions=expressions, macros=macros)
    assert str(exc.value).count('circular') == 1, 'the cycle is reported once, where it closes'


def test_a_refusal_names_its_context_once():
    with pytest.raises(LanguageError) as exc:
        spec(expressions={'a': 'a + 1'})
    assert str(exc.value).count("Named expression 'a'") == 1, 'the context is prefixed once, not once per pass'


@pytest.mark.parametrize(
    'patch',
    [
        pytest.param(
            {'macros': {'pick': {'args': ['d'], 'template': 'd'}}, 'objective': {'expression': 'sum(p, over=pick(g))'}},
            id='a-dimension',
        ),
        pytest.param(
            {
                'macros': {'one': {'args': [], 'template': '1'}},
                'constraints': {
                    'cap': {'dims': ['g'], 'expression': "shift(p, along=g, offset=-one(), edge='wrap') <= c"}
                },
            },
            id='a-signed-offset',
        ),
        pytest.param(
            {
                'macros': {'pick': {'args': ['d'], 'template': 'd'}},
                'constraints': {'cap': {'dims': ['g'], 'expression': 'p <= c'}},
                'expressions': {'price': 'dual(pick(cap))'},
            },
            id='the-constraint-of-a-dual',
        ),
    ],
)
def test_a_call_stands_wherever_its_expansion_may(patch):
    """Every call is substituted before anything reads the tree, so one may stand where an operator reads a name or a literal."""
    assert spec_of(SMALL_MODEL, **patch).program is not None, 'the spec loads, each call read as what it expands to'


def test_a_bad_call_is_listed_beside_the_other_faults_of_its_entry():
    """A call that does not fit its macro is one refusal among the entry's, on a side of a where as in an expression."""
    macros = {'dbl': {'args': ['x'], 'template': 'x * 2'}}
    with pytest.raises(LanguageError) as caught:
        spec_of(SMALL_MODEL, macros=macros, **{'variables.p.where': 'dbl(c, k) > 1 AND nope > 0'})
    message = str(caught.value)
    assert "Variable 'p': macro 'dbl' expects 1 positional argument(s)" in message, 'the bad call, under its entry'
    assert "'nope' not found" in message, 'and the fault beside it, which a raised refusal would have hidden'


@pytest.mark.parametrize(
    ('call', 'match'),
    [
        pytest.param('ws(p, over=generator)', 'expects 2 positional', id='too-few-positionals'),
        pytest.param('ws(p, cost)', 'keyword argument', id='a-missing-keyword'),
    ],
)
def test_macro_arity_errors(call, match):
    with pytest.raises(LanguageError, match=match):
        expression_of(call, Namespace(spec(macros={'ws': WEIGHTED_SUM})), 'expression')


@pytest.mark.parametrize('name', sorted(OPERATOR_NAMES))
def test_no_macro_is_named_after_an_operator(name):
    """A macro named `count` loaded, and a where string that called it read the operator (#1057)."""
    with pytest.raises(LanguageError, match=f"Macro '{name}' collides with the built-in operator '{name}'"):
        spec(macros={name: {'args': ['x'], 'template': 'x * 2'}})


@pytest.mark.parametrize(
    ('name', 'where'),
    [
        pytest.param('count', 'count(flag, over=g) >= 1', id='count'),
        pytest.param('position', 'position(g) == 0', id='position'),
    ],
)
def test_an_operator_only_a_where_string_calls_is_a_taken_name(name, where):
    assert where_of(where, Namespace(spec_of(SMALL_MODEL)), 'probe') is not None, 'the where string calls the operator'
    assert name in OPERATOR_NAMES - BUILTIN_NAMES, 'which no expression calls, and no entry is named after'


@pytest.mark.parametrize(
    ('patch', 'match'),
    [
        pytest.param(
            {'macros': {'load': {'args': ['a'], 'template': 'a'}}},
            'collides with the parameter of the same name',
            id='a-parameter',
        ),
        pytest.param(
            {'expressions': {'thing': 'p * cost'}, 'macros': {'thing': {'args': ['a'], 'template': 'a'}}},
            'collides with the named expression',
            id='a-named-expression',
        ),
        pytest.param(
            {'macros': {'sum': {'args': ['a'], 'template': 'a'}}},
            "collides with the built-in operator 'sum'",
            id='a-built-in-operator',
        ),
        pytest.param(
            {'dimensions.sum': {'dtype': 'int'}},
            "collides with the built-in operator 'sum'",
            id='a-built-in-operator-taken-by-a-dimension',
        ),
        pytest.param(
            {'dimensions.position': {'dtype': 'int'}},
            "Dimension 'position' collides with the built-in operator 'position'",
            id='an-operator-of-a-where-string-taken-by-a-dimension',
        ),
        pytest.param(
            {'macros': {'m': {'args': ['generator'], 'template': 'p * generator'}}},
            "formal 'generator' collides with declared dimension 'generator'",
            id='a-formal-named-after-a-dimension',
        ),
    ],
)
def test_macro_collisions_rejected(patch, match):
    """Helper names are reserved for every kind of entry, not just macros."""
    with pytest.raises(LanguageError, match=match):
        spec(**patch)


@pytest.mark.parametrize(
    ('macros', 'match'),
    [
        pytest.param(
            {'loop_a': {'template': 'loop_b() + 1'}, 'loop_b': {'template': 'loop_a() + 1'}},
            'calls itself through',
            id='a-cycle',
        ),
        pytest.param(
            {'m': {'args': ['a'], 'kwargs': ['a'], 'template': 'a'}},
            "formal 'a' is named twice",
            id='a-formal-both-positional-and-keyword',
        ),
        pytest.param(
            {'m': {'args': ['x'], 'kwargs': ['z', 'a', 'z'], 'template': 'x'}},
            "formal 'z' is named twice",
            id='a-keyword-named-twice',
        ),
        pytest.param(
            {'unused': {'args': ['x'], 'template': 'x * cots'}},
            r"Macro 'unused'.*'cots' not found",
            id='a-typo-in-a-template-nothing-calls',
        ),
        pytest.param(
            {'bad': {'args': ['a', 'b'], 'template': 'a == b'}},
            'holds a comparison',
            id='a-comparison-in-a-template',
        ),
        pytest.param(
            {'lag': {'args': ['x'], 'template': 'shift(x, along=snapshot, offset=nope)'}},
            r"Macro 'lag'.*'nope' not found",
            id='a-typo-in-an-amount',
        ),
        pytest.param(
            {'grouped': {'args': ['x'], 'template': 'sum(x, over=g, by=nope[h])'}},
            r"Macro 'grouped'.*sum\(by=nope\[\.\.\.\]\) does not name a dimension",
            id='a-typo-in-a-mapping-kwarg',
        ),
        pytest.param(
            {'grouped': {'args': ['x'], 'template': 'sum(x, over=g, by=[nope, also])'}},
            r"Macro 'grouped'.*sum\(by=\.\.\.\) takes columns of one dimension. Write dimension\[column\]",
            id='a-list-of-names-for-columns',
        ),
        pytest.param(
            {'grouped': {'args': ['x', 'a', 'b'], 'template': 'sum(x, over=a, by=nope[b])'}},
            r"Macro 'grouped'.*sum\(by=nope\[\.\.\.\]\) does not name a dimension or a formal argument of this macro",
            id='a-typo-in-a-mapping-beside-formal-columns',
        ),
        pytest.param(
            {'reduced': {'args': ['x'], 'template': 'sum(x, over=nope)'}},
            r"Macro 'reduced'.*sum\(over=nope\) does not name a declared dimension or a formal argument of this macro",
            id='a-typo-in-a-dimension',
        ),
        pytest.param(
            {'lag': {'args': ['x'], 'template': 'shift(x, along=snapshot, offset=0.5)'}},
            r"Macro 'lag'.*shift\(offset=...\) must be a whole number",
            id='a-fractional-offset',
        ),
    ],
)
def test_macro_templates_validated_even_when_unused(macros, match):
    """A typo in a template the model never calls is still caught at load."""
    with pytest.raises(LanguageError, match=match):
        spec(macros=macros)


def test_an_entry_nothing_reads_is_held_to_the_rules_a_use_is():
    """`sum(k)` over a scalar loaded as an unread entry, since the bare sum was only decided where the math read it."""
    with pytest.raises(
        LanguageError, match=r"Named expression 'e1': sum\(\) has no over= or by=, and its operand has no dimensions"
    ):
        spec_of(SMALL_MODEL, expressions={'e1': 'sum(k)'})


@pytest.mark.parametrize(
    ('template', 'match'),
    [
        pytest.param('x * tag', "Macro 'm': 'tag' is declared dtype: str", id='a-label-parameter-as-a-value'),
        pytest.param(
            'sum(x, over=g, by=g[nope])', r"names \['nope'\], which is no column of 'g'", id='a-typo-in-a-column'
        ),
    ],
)
def test_a_template_is_held_to_the_rules_a_call_site_is(template, match):
    """A template nothing calls was checked for names only: a label parameter or an unknown column passed load."""
    with pytest.raises(LanguageError, match=match):
        spec_of(SMALL_MODEL, macros={'m': {'args': ['x'], 'template': template}})


@pytest.mark.parametrize('fragment', ['my_python_helper', 'macros:', 'docs/about/limits.md'])
def test_an_unknown_operator_is_refused_at_load_with_the_rewrite(fragment):
    with pytest.raises(LanguageError) as exc:
        spec(constraints={'c': {'dims': ['snapshot'], 'expression': 'my_python_helper(p) <= load'}})
    assert fragment in str(exc.value)


@pytest.mark.parametrize(
    ('formals', 'template'),
    [
        pytest.param(['x', 'e'], 'shift(x, along=g, offset=1, edge=e)', id='an-edge'),
        pytest.param(['row'], 'dual(row)', id='a-constraint'),
        pytest.param(['x', 'rel', 'a', 'b'], 'sum(x, over=a, by=rel[b])', id='a-mapping-and-its-columns'),
        pytest.param(['x', 'a', 'b'], 'sum(x, over=a, by=g[b])', id='the-columns-of-a-declared-mapping'),
        pytest.param(
            ['x', 'd'], 'shift(x, along=d, offset=1, within=g[h])', id='the-dimension-a-partition-steps-along'
        ),
        pytest.param(['x', 'd'], 'sum_back(x, along=d, window=2, within=g[h])', id='the-dimension-a-window-runs-along'),
    ],
)
def test_a_formal_stands_where_a_call_site_will_bind_it(formals, template):
    """A formal has no kind until a call binds it, so the template check leaves it bare in every slot."""
    assert spec_of(SMALL_MODEL, macros={'m': {'args': formals, 'template': template}}).macros['m'].template == template


@pytest.mark.parametrize(
    ('call', 'match'),
    [
        pytest.param(
            'tot(p, d=1)',
            r"macro 'tot' writes its formal 'd' in the list \[d, snapshot\], and the call binds it to 1",
            id='a-number',
        ),
        pytest.param('tot(p, d=snapshot)', "names 'snapshot' twice", id='a-name-the-list-already-holds'),
    ],
)
def test_a_formal_inside_a_list_binds_a_name_or_a_list_of_names(call, match):
    """A list holds names, so what the call binds there is a name, or a list spliced in, and the list is checked once bound."""
    macros = {'tot': {'args': ['x'], 'kwargs': ['d'], 'template': 'sum(x, over=[d, snapshot])'}}
    with pytest.raises(LanguageError, match=match):
        expression_of(call, Namespace(spec(macros=macros)), 'expression')


def test_a_named_expression_is_resolved_once_however_many_uses(monkeypatch):
    """Every use parsed, expanded and resolved the entry again, and a cased one's arms with it."""
    from mathspec import _resolution as resolution

    resolved: list[str] = []
    named = resolution._named

    def counted(name, *args):
        resolved.append(name)
        return named(name, *args)

    monkeypatch.setattr(resolution, '_named', counted)
    spec(
        expressions={'gen_cost': 'p * cost', 'total': 'sum(gen_cost, over=generator) + sum(gen_cost, over=generator)'},
        constraints={'balance': {'dims': ['snapshot'], 'expression': 'sum(gen_cost, over=generator) >= load'}},
    )
    assert sorted(resolved) == ['gen_cost', 'total'], 'three uses of gen_cost, one resolution'


def test_a_use_of_a_refused_named_expression_names_it_rather_than_repeating_its_fault():
    with pytest.raises(LanguageError) as exc:
        spec(expressions={'a': 'b + 1', 'b': 'nope'})
    message = str(exc.value)
    assert message.count("'nope' not found") == 1, 'the fault is the entry that holds it'
    assert "Named expression 'a': named expression 'b' does not load" in message


GROUPED_MODEL = {
    'dimensions': {'generator': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
    'mappings': {'generator': {'bus': {'dim': 'bus'}}},
    'parameters': {'cap': {'dims': ['bus']}},
    'variables': {'p': {'dims': ['generator']}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
}


@pytest.mark.parametrize(
    ('template', 'call'),
    [
        pytest.param('sum(x, over=d, by=rel[col])', 'grouped(p, d=generator, rel=generator, col=bus)', id='names'),
        pytest.param('sum(x, over=d, by=cols)', 'grouped(p, d=generator, cols=generator[bus])', id='a-selection'),
    ],
)
def test_a_call_site_binds_the_mapping_and_its_columns(template, call):
    """A formal inside `rel[col]` takes the bare name the call passes, as a whole selection bound to one formal does."""
    kwargs = [k for k in ('d', 'rel', 'col', 'cols') if f'{k}=' in call]
    model = GROUPED_MODEL | {
        'macros': {'grouped': {'args': ['x'], 'kwargs': kwargs, 'template': template}},
        'constraints': {'k': {'dims': ['bus'], 'expression': f'{call} <= cap'}},
    }
    written = GROUPED_MODEL | {
        'constraints': {'k': {'dims': ['bus'], 'expression': 'sum(p, over=generator, by=generator[bus]) <= cap'}}
    }
    assert to_spec(model).program.constraints['k'] == to_spec(written).program.constraints['k'], (
        'the macro expands to the call written out'
    )


def test_a_selection_bound_into_arithmetic_is_refused():
    """A selection names columns, not values, so a formal bound to one cannot stand as a term."""
    model = GROUPED_MODEL | {
        'macros': {'plus': {'args': ['x'], 'kwargs': ['cols'], 'template': 'x + cols'}},
        'constraints': {'k': {'dims': ['generator'], 'expression': 'plus(p, cols=generator[bus]) <= 1'}},
    }
    with pytest.raises(
        LanguageError, match=r'generator\[bus\] names columns of a dimension, which is allowed only as an operator'
    ):
        to_spec(model)


def test_a_formal_inside_a_selection_takes_a_name_and_nothing_else():
    model = GROUPED_MODEL | {
        'macros': {
            'grouped': {'args': ['x'], 'kwargs': ['col'], 'template': 'sum(x, over=generator, by=generator[col])'}
        },
        'constraints': {'k': {'dims': ['bus'], 'expression': 'grouped(p, col=2) <= cap'}},
    }
    with pytest.raises(
        LanguageError, match=r"the formal 'col' is inside generator\[col\], where only a name is allowed"
    ):
        to_spec(model)


# ---------------------------------------------------------------------------
# A named expression several files add terms to.
# ---------------------------------------------------------------------------


#: A generator fleet: what it puts in is its term.
FLEET = {
    'dimensions': {**BUS_DIMS, 'generator': {'dtype': 'str'}},
    'mappings': {'generator': {'bus': {'dim': 'bus'}}},
    'variables': {'gen_p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0}}},
    'given': {'expressions': {'injection': {'dims': BUS_FRAME}}},
    'expressions': {
        'generator_injection': {
            'expression': 'sum(gen_p, over=generator, by=generator[bus])',
            'description': 'what the generators put in',
            'adds_to': 'injection',
        }
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(gen_p)'},
}

#: A demand, subtracting what it draws.
DEMAND = {
    'dimensions': BUS_DIMS,
    'parameters': {'load': {'dims': BUS_FRAME}},
    'given': {'expressions': {'injection': {'dims': BUS_FRAME}}},
    'expressions': {'demand_injection': {'expression': '-load', 'adds_to': 'injection'}},
}

#: A store, added in a second merge.
STORAGE = {
    'dimensions': {**BUS_DIMS, 'store': {'dtype': 'str'}},
    'mappings': {'store': {'bus': {'dim': 'bus'}}},
    'variables': {'store_p': {'dims': ['snapshot', 'store']}},
    'given': {'expressions': {'injection': {'dims': BUS_FRAME}}},
    'expressions': {
        'store_injection': {'expression': 'sum(store_p, over=store, by=store[bus])', 'adds_to': 'injection'}
    },
}

#: A network that defines the injection with a body of its own, its slack, and reads it.
SLACKED = {
    'dimensions': BUS_DIMS,
    'variables': {'slack': {'dims': BUS_FRAME}},
    'expressions': {'injection': {'expression': 'slack', 'description': 'the slack, and what the components add'}},
    'constraints': {'balance': {'dims': BUS_FRAME, 'expression': 'injection == 0'}},
}

#: The same network with its slack written as a term of the injection it reads.
SLACK_TERM = {
    'dimensions': BUS_DIMS,
    'variables': {'slack': {'dims': BUS_FRAME}},
    'given': {'expressions': {'injection': {'dims': BUS_FRAME, 'description': INJECTION}}},
    'expressions': {'slack_injection': {'expression': 'slack', 'adds_to': 'injection'}},
    'constraints': {'balance': {'dims': BUS_FRAME, 'expression': 'injection == 0'}},
}

#: A fleet that adds to the injection and caps it in its own math.
CAPPED = {**FLEET, 'constraints': {'capped': {'dims': BUS_FRAME, 'expression': 'injection <= 10'}}}


def _demand(target: str = 'injection', body: object = '-load', dims: list[str] = BUS_FRAME) -> dict[str, object]:
    """A demand whose `demand_injection` is *body* and adds to *target*, reading `injection` over *dims*."""
    term = {**body, 'adds_to': target} if isinstance(body, dict) else {'expression': body, 'adds_to': target}
    return {
        **DEMAND,
        'given': {'expressions': {'injection': {'dims': dims}}},
        'expressions': {'demand_injection': term},
    }


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_a_term_round_trips_with_what_it_adds_to():
    written = to_spec(DEMAND).to_dict()['expressions']['demand_injection']
    assert written == {'expression': '-load', 'adds_to': 'injection'}, 'a term is written as a mapping to carry it'
    assert to_spec(to_spec(DEMAND).to_yaml()) == to_spec(DEMAND)


@pytest.mark.parametrize(
    ('spec', 'message'),
    [
        pytest.param(
            _demand(dims=['bus']),
            r"Named expression 'demand_injection': it adds to 'injection' over \['snapshot'\], which the given "
            r"entry's dims \['bus'\] do not name",
            id='a-term-wider-than-the-entry',
        ),
        pytest.param(
            _demand(body='injection - load'),
            r"Named expression 'demand_injection': it reads 'injection', the sum it adds to",
            id='a-term-reading-the-sum',
        ),
        pytest.param(
            _demand(target='injecton'),
            r"it adds to 'injecton', which this file does not read under 'given: expressions:'.*"
            r"Did you mean 'injection'\?",
            id='a-mistyped-target',
        ),
        pytest.param(
            {
                **DEMAND,
                'given': {'expressions': {'injection': {'dims': BUS_FRAME}, 'withdrawal': {'dims': BUS_FRAME}}},
                'expressions': {
                    'demand_injection': {'expression': 'withdrawal - load', 'adds_to': 'injection'},
                    'demand_withdrawal': {'expression': 'injection + load', 'adds_to': 'withdrawal'},
                },
            },
            r"Named expression 'demand_injection': it reads 'injection', the sum it adds to, through 'withdrawal'",
            id='two-terms-reading-each-other-s-sum',
        ),
        pytest.param(
            {**_demand(target='total'), 'expressions': {**_demand(target='total')['expressions'], 'total': '-load'}},
            r"it adds to 'total', which this file defines\. Write the term into the body of 'total'",
            id='a-target-this-file-defines',
        ),
        pytest.param(
            {
                **FLEET,
                'expressions': {
                    'generator_injection': {
                        'expression': 'sum(gen_p * gen_p * gen_p, over=generator)',
                        'adds_to': 'injection',
                    }
                },
            },
            r"'generator_injection'.*degree",
            id='a-term-of-degree-three',
        ),
        pytest.param(
            {**DEMAND, 'expressions': {**DEMAND['expressions'], 'injection': '0'}},
            r"Given expression 'injection' collides with the named expression",
            id='a-reading-beside-a-definition',
        ),
    ],
)
def test_what_a_term_may_not_be_is_refused_at_load(spec, message):
    with pytest.raises(LanguageError, match=message):
        to_spec(spec)


def test_a_frame_with_no_body_names_where_a_sum_is_read():
    """A sum no file defines is read under `given:`, so a bodiless entry is refused with that rewrite."""
    spec = {**BALANCE, 'given': {}, 'expressions': {'injection': {'dims': BUS_FRAME}}}
    with pytest.raises(
        LanguageError, match=r"has neither `expression:` nor `cases:`.*'given: expressions:'.*`adds_to:`"
    ):
        to_spec(spec)


def test_the_advice_says_the_file_adds_a_term():
    (note,) = [note for note in advice(DEMAND) if note.kind == 'given']
    assert note.subject == 'injection'
    assert 'adds a term to it' in note.text
    assert 'merge()' in note.text, 'merge completes it, not a host model'


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_merging_adds_the_terms_by_name_in_the_order_given_and_keeps_them():
    composed = merge([FLEET, DEMAND, BALANCE])
    assert composed.expressions['injection'].expression == 'generator_injection + demand_injection'
    assert composed.expressions['demand_injection'].expression == '-load', 'each term stays a named expression'
    assert composed.expressions['demand_injection'].adds_to is None, 'the body now says what the term adds to'
    assert composed.program.expressions['generator_injection'].description == 'what the generators put in'
    assert not composed.given, 'every reading is folded into the definition, so the spec is fully defined'


@pytest.mark.parametrize(
    ('definer', 'body'),
    [
        pytest.param(SLACKED, 'slack + store_injection', id='a-definition-a-file-writes'),
        pytest.param(
            merge([BALANCE, DEMAND, FLEET]),
            'demand_injection + generator_injection + store_injection',
            id='a-sum-a-merge-wrote',
        ),
    ],
)
def test_a_term_follows_the_body_a_fragment_defines(definer, body):
    """A term on a name a fragment defined was refused, so a merged spec took no further term."""
    composed = merge([definer, STORAGE])
    assert composed.expressions['injection'].expression == body
    assert composed.expressions['store_injection'].adds_to is None


@pytest.mark.parametrize(
    ('stepped', 'flat', 'body'),
    [
        pytest.param(
            merge([merge([BALANCE, DEMAND, FLEET]), STORAGE]),
            merge([BALANCE, DEMAND, FLEET, STORAGE]),
            'demand_injection + generator_injection + store_injection',
            id='the-last-file-later',
        ),
        pytest.param(
            merge([merge([BALANCE]), DEMAND, FLEET, STORAGE]),
            merge([BALANCE, DEMAND, FLEET, STORAGE]),
            'demand_injection + generator_injection + store_injection',
            id='the-reader-alone-first',
        ),
        pytest.param(
            merge([merge([merge([BALANCE, FLEET]), DEMAND]), STORAGE]),
            merge([BALANCE, FLEET, DEMAND, STORAGE]),
            'generator_injection + demand_injection + store_injection',
            id='three-steps',
        ),
        pytest.param(
            merge([merge([SLACKED, FLEET]), STORAGE]),
            merge([SLACKED, FLEET, STORAGE]),
            'slack + generator_injection + store_injection',
            id='a-body-a-file-defines',
        ),
    ],
)
def test_a_sum_merged_in_steps_is_the_sum_merged_in_one(stepped, flat, body):
    """The terms join with a plain `+`, so no bracket marks which merge wrote which term."""
    assert stepped.expressions['injection'].expression == body
    assert flat.expressions['injection'].expression == body
    assert canonical_yaml(stepped) == canonical_yaml(flat)


def test_a_step_where_no_other_file_reads_the_sum_is_refused():
    """A merge closes every sum it has terms for, so the step that first closes one needs a reader."""
    with pytest.raises(LanguageError, match=r"add a term to 'injection', and no other fragment reads it"):
        merge([merge([FLEET, DEMAND]), BALANCE])


def test_a_term_on_a_cased_definition_is_refused():
    cased = {
        **SLACKED,
        'parameters': {'on': {'dims': BUS_FRAME, 'dtype': 'bool'}},
        'expressions': {
            'injection': {'dims': BUS_FRAME, 'cases': {'on': {'when': 'on', 'expression': 'slack'}}, 'otherwise': '0'}
        },
    }
    with pytest.raises(
        LanguageError,
        match=r"fragment '#1' defines 'injection' as `cases:`, and fragment '#2' adds a term to it\. "
        r".*Declare the cased body as an expression of its own, and define 'injection' as that name\.",
    ):
        merge([cased, STORAGE])


def test_a_term_adds_to_the_expression_a_constraint_shares_its_name_with():
    """Whether the term landed hung on the order of the sections on `Spec` (#848)."""
    shared = {**SLACKED, 'constraints': {'injection': {'dims': BUS_FRAME, 'expression': 'injection == 0'}}}
    composed = merge([shared, STORAGE])
    assert composed.expressions['injection'].expression == 'slack + store_injection'


def test_a_reader_that_states_less_than_the_definer_is_refused():
    narrow = {
        **DEMAND,
        'parameters': {'load': {'dims': ['bus']}},
        'given': {'expressions': {'injection': {'dims': ['bus']}}},
    }
    with pytest.raises(
        LanguageError, match=r"fragment '#2' reads the given expression 'injection'.*over \['bus', 'snapshot'\]"
    ):
        merge([SLACKED, narrow])


#: A file that reads the injection and defines a name from it.
DOUBLED = {**BALANCE, 'expressions': {'doubled': {'expression': 'injection * 2'}}}

#: A term that reads what the injection reads.
FEEDBACK = {
    'dimensions': BUS_DIMS,
    'given': {'expressions': {'injection': {'dims': BUS_FRAME}, 'doubled': {'dims': BUS_FRAME}}},
    'expressions': {'feedback': {'expression': 'doubled', 'adds_to': 'injection'}},
}


def _adding(term: str, body: str, target: str, reads: str) -> dict[str, object]:
    """A file whose *term* is *body* and adds to *target*, reading *target* and *reads*."""
    return {
        'dimensions': BUS_DIMS,
        'given': {'expressions': {target: {'dims': BUS_FRAME}, reads: {'dims': BUS_FRAME}}},
        'expressions': {term: {'expression': body, 'adds_to': target}},
    }


@pytest.mark.parametrize(
    ('fragments', 'message'),
    [
        pytest.param(
            [DOUBLED, FEEDBACK],
            r"fragment '#2' adds 'feedback' to 'injection', and 'feedback' reads 'injection' back through "
            r"'doubled' of '#1', so the sum would define itself\. .*define 'doubled' without 'injection'\.",
            id='through-a-definition',
        ),
        pytest.param(
            [
                BALANCE,
                _adding('outflow', 'withdrawal', 'injection', 'withdrawal'),
                _adding('inflow', 'injection', 'withdrawal', 'injection'),
            ],
            r"fragment '#2' adds 'outflow' to 'injection', and 'outflow' reads 'injection' back through "
            r"the sum 'withdrawal', 'inflow' of '#3'",
            id='through-another-sum',
        ),
    ],
)
def test_a_term_that_reads_its_sum_through_another_fragment_is_refused(fragments, message):
    """Each file loads alone, and the composed load named the loop but not the fragments that close it."""
    with pytest.raises(LanguageError, match=message):
        merge(fragments)


def test_a_file_adds_its_own_part_as_a_term_of_what_it_reads():
    """What a definition once carried, the slack, is a term of the network's own reading."""
    composed = merge([SLACK_TERM, FLEET, DEMAND])
    assert composed.expressions['injection'].expression == 'slack_injection + generator_injection + demand_injection'
    assert composed.expressions['injection'].description == INJECTION


def test_a_cased_term_is_added_like_any_other():
    """The sum names the term, so how the term is written is its own file's business."""
    cased = _demand(
        body={
            'dims': BUS_FRAME,
            'cases': {'peak': {'when': 'load > 5', 'expression': '-load'}},
            'otherwise': '0',
        }
    )
    composed = merge([BALANCE, cased, FLEET])
    assert composed.expressions['injection'].expression == 'demand_injection + generator_injection'
    assert composed.program.expressions['demand_injection'].in_math


@pytest.mark.parametrize(
    ('fragments', 'message'),
    [
        pytest.param(
            [FLEET, DEMAND],
            r"fragments '#1' and '#2' add a term to 'injection', and no other fragment reads it\. .*"
            r"or fix the spelling under 'given:'\.$",
            id='terms-and-nothing-else-with-no-near-miss',
        ),
        pytest.param(
            [
                BALANCE,
                {
                    **FLEET,
                    'given': {'expressions': {'injecton': {'dims': BUS_FRAME}}},
                    'expressions': {
                        'generator_injection': {**FLEET['expressions']['generator_injection'], 'adds_to': 'injecton'}
                    },
                },
            ],
            r"fragment '#2' adds a term to 'injecton', and no other fragment reads it.*Did you mean 'injection'\?",
            id='a-misspelt-given-entry',
        ),
        pytest.param(
            [
                BALANCE,
                {
                    **FLEET,
                    'given': {'expressions': {'injecton': {'dims': BUS_FRAME}}},
                    'expressions': {
                        'generator_injection': {**FLEET['expressions']['generator_injection'], 'adds_to': 'injecton'},
                        'twice': 'injecton * 2',
                    },
                },
            ],
            r"fragment '#2' adds a term to 'injecton', and no other fragment reads it.*Did you mean 'injection'\?",
            id='a-misspelt-given-entry-the-same-file-reports',
        ),
        pytest.param(
            [
                BALANCE,
                {
                    **CAPPED,
                    'given': {'expressions': {'injecton': {'dims': BUS_FRAME}}},
                    'expressions': {
                        'generator_injection': {**FLEET['expressions']['generator_injection'], 'adds_to': 'injecton'}
                    },
                    'constraints': {'capped': {'dims': BUS_FRAME, 'expression': 'injecton <= 10'}},
                },
            ],
            r"fragment '#2' adds a term to 'injecton', and no other fragment reads it.*Did you mean 'injection'\?",
            id='a-misspelt-given-entry-the-same-file-caps',
        ),
    ],
)
def test_terms_only_their_own_files_read_are_refused(fragments, message):
    """A misspelt `given:` entry loads in its own file, and is refused where nothing else reads the name."""
    with pytest.raises(LanguageError, match=message):
        merge(fragments)


def test_a_sum_a_sibling_declares_as_another_kind_names_that_kind():
    """A term on a name a sibling declares as a variable was refused as a misspelling nothing else reads."""
    network = {
        'dimensions': BUS_DIMS,
        'variables': {'injection': {'dims': BUS_FRAME}},
        'constraints': {'balance': {'dims': BUS_FRAME, 'expression': 'injection == 0'}},
    }
    with pytest.raises(
        LanguageError,
        match=r"fragment '#1' declares 'injection' as a variable, and fragment '#2' adds a term to it\. "
        r'Give the sum a name of its own',
    ):
        merge([network, DEMAND])


def test_the_composed_sum_is_read_over_the_readers_frame():
    """The frame the readers state holds the terms to it when the composed spec loads."""
    assert merge([BALANCE, FLEET, DEMAND]).expressions['injection'].dims == tuple(sorted(BUS_FRAME)), 'sorted by name'


def test_a_composed_sum_is_indexed_only_over_dims_a_term_is_indexed_over():
    """A sum built only from terms took every dim its readers state, and repeated along one no term is indexed over."""
    fixed = {
        'dimensions': BUS_DIMS,
        'variables': {'fixed_injection': {'dims': ['bus']}},
        'given': {'expressions': {'injection': {'dims': BUS_FRAME}}},
        'expressions': {'fixed': {'expression': 'fixed_injection', 'adds_to': 'injection'}},
    }
    with pytest.raises(DimensionError, match=r"Constraint 'balance': the expression does not carry \['snapshot'\]"):
        merge([BALANCE, fixed])


def test_two_definitions_collide_and_the_message_names_adds_to():
    other = {
        'dimensions': BUS_DIMS,
        'variables': {'other_slack': {'dims': BUS_FRAME}},
        'expressions': {'injection': 'other_slack'},
        'constraints': {'other_balance': {'dims': BUS_FRAME, 'expression': 'injection == 0'}},
    }
    with pytest.raises(LanguageError) as raised:
        merge([SLACKED, other])
    message = str(raised.value)
    assert "both declare the expression 'injection'" in message
    assert "At most one fragment defines a sum: the others read it under 'given: expressions:'" in message


def test_two_terms_of_one_name_collide():
    """A term is an ordinary named expression, so two fragments name theirs apart."""
    twin = {**FLEET, 'expressions': {'demand_injection': FLEET['expressions']['generator_injection']}}
    with pytest.raises(
        LanguageError,
        match=r"both declare the expression 'demand_injection', which a fragment adds to 'injection' as a term\. "
        r"Give each fragment's term a name of its own",
    ):
        merge([BALANCE, DEMAND, twin])


def test_two_readers_that_disagree_about_the_frame_are_refused():
    narrow = {**BALANCE, 'given': {'expressions': {'injection': {'dims': ['bus']}}}}
    narrow = {**narrow, 'constraints': {'balance': {'dims': ['bus'], 'expression': 'injection == 0'}}}
    with pytest.raises(LanguageError, match=r"say different things about the given expression 'injection'"):
        merge([narrow, FLEET])


@pytest.mark.parametrize(
    'body', [pytest.param({'expression': '-2 * load'}, id='a-mapping'), pytest.param('-2 * load', id='one-line')]
)
def test_a_patch_changes_a_term_s_body_and_keeps_what_it_adds_to(body):
    """A one-line patch replaced the whole entry, so the term lost its `adds_to:` and left the sum unannounced."""
    doubled = override(DEMAND, [{'expressions': {'demand_injection': body}}])
    assert doubled.expressions['demand_injection'].expression == '-2 * load'
    assert doubled.expressions['demand_injection'].adds_to == 'injection'


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_the_legend_names_the_term_the_file_adds():
    given = section(to_markdown(DEMAND), 'Given')
    assert 'an expression this file adds `demand_injection` to' in given


def test_inlining_keeps_the_definition_of_a_term():
    """A term is read only through the sum it adds to, and that reads as a symbol, so substitution never reaches the term's body: `defined()` dropped it as read by the math, and the page named a term it never defined."""
    inlined = to_markdown(DEMAND, inline_expressions=True)
    assert '#### Definitions' in inlined, 'the term is the one definition the file has'
    assert '`demand_injection` over' in inlined.split('#### Definitions')[1], (
        'the term prints under its own name, as the legend says it does'
    )


@pytest.mark.parametrize('spec', [BALANCE, FLEET], ids=['a-reader', 'a-contributor'])
def test_a_given_expression_prints_no_line_of_its_own(spec):
    """The term prints as the definition it is; the name it adds to prints in the legend."""
    with pytest.raises(LanguageError, match=r"'injection' is a given expression, which prints no line of its own"):
        typeset_line(spec, 'injection', 'latex')


def test_the_composed_sum_prints_its_terms_by_name():
    composed = merge([FLEET, DEMAND, BALANCE])
    assert typeset_line(composed, 'injection', 'typst', inline_expressions=False) == (
        'italic("injection")_(b,t) = italic("generator_injection")_(b,t) + upright("demand_injection")_(b,t) '
        'quad forall b in cal(B), t in cal(T)'
    ), 'every index prints sorted by name'


@pytest.mark.parametrize('fmt', sorted(FORMATS))
def test_a_contributor_and_a_composition_print_in_every_format(fmt):
    assert typeset(DEMAND, fmt), f'{fmt} rendered nothing for the contributor'
    assert typeset(merge([FLEET, DEMAND, BALANCE]), fmt), f'{fmt}: the composition'
