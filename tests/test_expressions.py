# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/expressions.md`, Expressions: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import operator
import os
from dataclasses import FrozenInstanceError
from random import Random
from typing import TYPE_CHECKING

import pytest

from mathspec import to_spec
from mathspec._degree import check_expression
from mathspec._grammar import parse
from mathspec._operators import AMOUNTS, BUILTINS, OPERATOR_NAMES
from mathspec._resolution import Namespace
from mathspec._syntax import (
    AndNode,
    BinaryOperatorNode,
    BooleanNode,
    ColumnsNode,
    ComparisonNode,
    FunctionCallNode,
    KeywordNode,
    NameNode,
    NotNode,
    NumberNode,
    OrNode,
    UnaryOperatorNode,
    nodes,
)
from mathspec._typesetting import to_markdown
from mathspec.errors import LanguageError, SchemaError
from mathspec.program import And, Not, Or, ParameterDefined, _conjuncts
from mathspec.spec import is_name
from tests.fixtures import (
    DISPATCH_MODEL,
    SMALL_MODEL,
    cased,
    refusal_of,
    small_expression,
    small_spec,
    varied,
    where_of,
)
from tests.grammar.compare import disagreement, report
from tests.grammar.generate import nested_shapes, strings

if TYPE_CHECKING:
    from tests.grammar.oracle import Grammar


def _loads_as_a_dimension(name: str) -> bool:
    try:
        to_spec({'dimensions': {name: {}}})
    except SchemaError:
        return False
    return True


ENTRY_NAMES: dict[str, bool] = {
    'p_max': True,
    '_x1': True,
    'Inf': True,
    'Sum': True,
    'COUNT': True,
    'and': False,
    'And': False,
    'inf': True,
    '1x': False,
} | dict.fromkeys(sorted(OPERATOR_NAMES), False)


def _flag(name: str) -> ParameterDefined:
    return ParameterDefined(name, ())


ROUNDS = int(os.environ.get('MATHSPEC_GRAMMAR_FUZZ', '1'))


CHUNKS = 16


PER_CHUNK = 400


GRAMMARS: tuple[Grammar, ...] = ('expression', 'condition')


POSITION_SPEC = to_spec(
    {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'period': {'dtype': 'int'}},
        'mappings': {'snapshot': {'period': {'dim': 'period'}}, 'period': {'snapshot': {'dim': 'snapshot'}}},
        'parameters': {'load': {'dims': ['snapshot']}},
        'variables': {'p': {'dims': ['snapshot']}},
    }
)
"""`position(dim)` needs a mapping over *that* dimension, so one over it and one into it."""


class TestContract:
    @pytest.mark.parametrize(
        ('text', 'fragment'),
        [
            pytest.param('p * q', 'which is degree 2', id='a-product-of-two-variables'),
            pytest.param('p * (c * q)', 'which is degree 2', id='a-variable-under-each-factor'),
            pytest.param('p ** 2', '`**` has a variable in its base or exponent', id='a-variable-base'),
            pytest.param('k ** p', '`**` has a variable in its base or exponent', id='a-variable-exponent'),
            pytest.param('p / q', 'the divisor contains variables', id='a-variable-divisor'),
        ],
    )
    def test_the_affine_ceiling_refuses_and_names_the_rewrite(self, text, fragment):
        with pytest.raises(LanguageError, match=r'^test: ') as exc:
            check_expression(small_expression(text), 'test', ceiling=1)
        assert fragment in str(exc.value)

    @pytest.mark.parametrize(
        ('text', 'fragment'),
        [
            pytest.param('p * q * p', 'this product is degree 3', id='a-cubic'),
            pytest.param('(p * q) * (p * q)', 'this product is degree 4', id='a-quartic'),
            pytest.param('sum(p, over=g) * sum(q, over=g)', 'outer product', id='two-reductions'),
            pytest.param(
                'sum(p, over=g, by=g[h]) * sum(q, over=g)', 'outer product', id='a-grouped-sum-is-a-reduction'
            ),
            pytest.param('(p + q) * (p + q)', 'outer product', id='two-sums-of-variables'),
            pytest.param(
                'sum_back(p, along=g, window=1) * (p - q)', 'outer product', id='a-window-against-a-difference'
            ),
        ],
    )
    def test_degree_two_is_one_term_against_one_term_and_no_more(self, text, fragment):
        with pytest.raises(LanguageError) as exc:
            check_expression(small_expression(text), 'test', ceiling=2)
        assert fragment in str(exc.value)

    @pytest.mark.parametrize(
        ('text', 'tree'),
        [
            pytest.param(
                'a + b * c',
                BinaryOperatorNode('+', NameNode('a'), BinaryOperatorNode('*', NameNode('b'), NameNode('c'))),
                id='multiplication-binds-tighter-than-addition',
            ),
            pytest.param(
                '(a + b) * c',
                BinaryOperatorNode('*', BinaryOperatorNode('+', NameNode('a'), NameNode('b')), NameNode('c')),
                id='parentheses-override-precedence',
            ),
            pytest.param(
                '-a ** 2',
                UnaryOperatorNode('-', BinaryOperatorNode('**', NameNode('a'), NumberNode(2))),
                id='a-negation-is-over-the-power-not-under-it',
            ),
            pytest.param(
                '-a * b',
                BinaryOperatorNode('*', UnaryOperatorNode('-', NameNode('a')), NameNode('b')),
                id='a-negation-binds-tighter-than-a-product',
            ),
        ],
    )
    def test_precedence(self, text, tree):
        assert parse(text) == tree

    def test_and_binds_tighter_than_or(self):
        assert parse('a OR b AND c') == OrNode(NameNode('a'), AndNode(NameNode('b'), NameNode('c')))

    @pytest.mark.parametrize(
        ('text', 'value'),
        [
            pytest.param('1e5', 1e5, id='a-bare-exponent'),
            pytest.param('2.5E-3', 2.5e-3, id='an-upper-case-negative-exponent'),
            pytest.param('1e+3', 1e3, id='a-signed-exponent'),
            pytest.param('7.e2', 700.0, id='a-trailing-point-mantissa'),
        ],
    )
    def test_scientific_notation_is_a_number(self, text, value):
        assert parse(text) == NumberNode(value)
        assert parse(f'p > {text}').right == NumberNode(value), 'a where side is the expression grammar'

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('p > 0AND q', id='a-word-after-a-number'),
            pytest.param('p > 1.AND q', id='a-word-after-a-trailing-point'),
            pytest.param('p > 1e5OR q', id='a-word-after-an-exponent'),
            pytest.param('2x <= c', id='a-name-after-a-number'),
            pytest.param('12abc', id='a-name-after-two-digits'),
        ],
    )
    def test_a_number_is_not_written_against_a_name(self, text):
        with pytest.raises(SchemaError, match='Write a space or an operator between them'):
            parse(text)

    def test_a_keyword_given_twice_is_refused(self):
        with pytest.raises(SchemaError, match='sum\\(over=\\) is given twice'):
            parse('sum(p, over=snapshot, over=generator)')

    @pytest.mark.parametrize(
        ('text', 'label'),
        [
            pytest.param(r"shift(p, edge='\xa2')", 'xa2', id='a-hex-escape-is-not-decoded'),
            pytest.param(r"shift(p, edge='\0')", '0', id='a-nul-escape-is-not-decoded'),
            pytest.param(r"shift(p, edge='a\tb')", 'a\tb', id='a-tab-escape-is-a-tab'),
            pytest.param("shift(p,  edge='a\tb')", 'a\tb', id='a-tab-is-a-tab-wherever-it-stands'),
            pytest.param(r"shift(p, edge='it\'s')", "it's", id='an-expression-label-escapes-its-quote'),
            pytest.param(r"x == 'it\'s'", "it's", id='a-where-label-escapes-its-quote'),
            pytest.param(r"shift(q, edge='it\'s') > 0", "it's", id='and-so-does-one-in-an-arithmetic-call'),
        ],
    )
    def test_a_quoted_label_reads_its_escapes_as_the_reference_states(self, text, label):
        """Numeric escapes decoded as pyparsing's f-string bug decoded them (#1039), a label took an escape in a where string and none in an expression (#1042), and a tab became spaces to the next tab stop (#1044)."""
        found = [node.value for node in nodes(parse(text)) if isinstance(node, KeywordNode)]
        assert found == [label], f'{text} holds the label {label!r}'

    @pytest.mark.parametrize(
        ('text', 'tree'),
        [
            pytest.param(
                '(ends[bus0]) == 1', ComparisonNode('==', ColumnsNode('ends', ('bus0',)), NumberNode(1)), id='a-column'
            ),
            pytest.param("g == ('wind')", ComparisonNode('==', NameNode('g'), KeywordNode('wind')), id='a-label'),
            pytest.param('NOT (NOT a)', NotNode(NotNode(NameNode('a'))), id='a-negation'),
        ],
    )
    def test_parentheses_group_any_term(self, text, tree):
        assert parse(text) == tree, 'the parentheses leave no node'

    def test_parentheses_cost_no_depth(self):
        """Sixty redundant parentheses were refused as nesting past 100 levels, when pyparsing ran out of stack (#1041)."""
        assert parse('(' * 5000 + 'x' + ')' * 5000) == NameNode('x'), (
            'five thousand parentheses around a name are the name'
        )

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param(' + '.join(['x'] * 400), id='a-long-chain-of-terms'),
            pytest.param(' AND '.join(['p'] * 400), id='a-long-chain-of-conditions'),
        ],
    )
    def test_a_tree_too_deep_to_walk_is_refused_with_its_rewrite(self, text):
        with pytest.raises(SchemaError) as caught:
            parse(text)
        message = str(caught.value)
        assert 'nests 400 deep, past the 100 levels' in message, 'the refusal names the depth and the limit'
        assert 'name a part of it under expressions: or conditions:' in message, 'and the rewrite that avoids it'

    def test_a_name_may_open_with_an_underscore(self):
        """`expressions.md` said a name opens with a letter while the schema and the grammar both admitted `_`, so the page refused what the language accepts."""
        spec = to_spec(
            varied(
                DISPATCH_MODEL, **{'parameters._reserve': {'dims': ['generator']}, 'variables.p.where': '_reserve > 0'}
            )
        )

        assert '_reserve' in spec.parameters, 'a leading underscore is a name, as NAME and the schema both say'

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('p * q', id='one-product'),
            pytest.param('sum(p * q, over=g)', id='multiplied-before-reducing'),
            pytest.param('sum(p, over=g) * q', id='one-multi-term-factor'),
            pytest.param('(p + q) * c * p', id='a-sum-against-one-term'),
            pytest.param('p * q / c', id='a-quadratic-over-a-parameter'),
            pytest.param('p * r * c', id='a-broadcast-product-of-disjoint-dims'),
            pytest.param('at(r, by=g[h]) * at(r, by=g[h])', id='two-lookups-are-one-term-each'),
        ],
    )
    def test_the_objective_takes_degree_two(self, text):
        check_expression(small_expression(text), 'test', ceiling=2)

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('p * c', id='a-parameter-coefficient'),
            pytest.param('c * k * p', id='two-coefficients'),
            pytest.param('p / c', id='a-parameter-divisor'),
            pytest.param('c ** 2', id='a-power-over-parameters'),
            pytest.param('k ** c', id='a-parameter-exponent'),
            pytest.param('sum(p * c, over=g)', id='a-reduction-of-affine-terms'),
            pytest.param('p + q', id='a-sum-of-variables'),
            pytest.param('p * (c + 1) ** 2', id='a-sum-as-a-base'),
            pytest.param('p * k ** (c + 1)', id='a-sum-as-an-exponent'),
            pytest.param('p / (c + 1)', id='a-divisor-that-adds'),
            pytest.param('p / sum(c + k, over=g)', id='an-addition-under-a-reduction-divisor'),
        ],
    )
    def test_an_affine_expression_passes_everywhere(self, text):
        check_expression(small_expression(text), 'test', ceiling=1)

    @pytest.mark.parametrize(
        ('patch', 'where'),
        [
            pytest.param({}, 'c <= 0.5 * k', id='arithmetic-on-a-side'),
            pytest.param({}, 'c / (k + 1) > 0', id='a-divisor-that-adds'),
            pytest.param({}, '(1 + k) ** c > 1', id='a-base-that-adds'),
            pytest.param({}, 'c > k', id='two-parameters'),
            pytest.param({}, '2 < c', id='a-literal-on-the-left'),
            pytest.param({'macros.half': {'args': ['x'], 'template': 'x / 2'}}, 'c <= half(k)', id='a-macro'),
            pytest.param({'expressions.e': 'c * 2'}, 'e > 0', id='a-named-expression-on-the-left'),
            pytest.param({'expressions.e': 'c * 2'}, 'k < e', id='a-named-expression-on-the-right'),
            pytest.param({'parameters.d': {'dims': ['h']}}, 'c <= at(d, by=g[h])', id='a-lookup-through-a-mapping'),
            pytest.param(
                {}, 'c - shift(c, along=g, offset=1, edge=0) <= k AND position(g) > 0', id='a-translation-with-its-edge'
            ),
        ],
    )
    def test_a_where_comparing_expressions_loads(self, patch, where):
        spec = small_spec(**patch, **{'variables.p.where': where})
        assert spec.variables['p'].where == where

    @pytest.mark.parametrize(
        ('text', 'op', 'right', 'kwargs'),
        [
            ('position(snapshot) == 0', '==', NumberNode(0), {}),
            ('position(snapshot) != 0', '!=', NumberNode(0), {}),
            ('position(snapshot) > 0', '>', NumberNode(0), {}),
            ('position(snapshot) <= -2', '<=', UnaryOperatorNode('-', NumberNode(2)), {}),
            ('position(snapshot) == -1', '==', UnaryOperatorNode('-', NumberNode(1)), {}),
            (
                'position(snapshot, within=period_of[a]) == 0',
                '==',
                NumberNode(0),
                {'within': ColumnsNode('period_of', ('a',))},
            ),
            (
                'position(snapshot, within=period_of[a, b]) == 0',
                '==',
                NumberNode(0),
                {'within': ColumnsNode('period_of', ('a', 'b'))},
            ),
        ],
        ids=[
            'first',
            'not first',
            'after the first',
            'band from the back',
            'last',
            'grouped',
            'grouped within columns',
        ],
    )
    def test_position_is_a_call_on_the_left_hand_side(self, text, op, right, kwargs):
        """`position(dim)` is the left-hand side, so every comparator reads one way (#32), and it arrives as the call the expression grammar builds; what its arguments may be is resolution's to say."""
        node = parse(text)
        assert isinstance(node, ComparisonNode)
        assert node.left == FunctionCallNode('position', (NameNode('snapshot'),), kwargs)
        assert node.op == op
        assert node.right == right

    def test_an_unreferenced_nonlinear_entry_loads_and_is_reported(self):
        """A nonlinear entry nothing reads is accepted, printed, and not in the math — the deliberate cost of checking degree where the math reads."""
        model = varied(SMALL_MODEL, expressions={'lcoe': 'c / sum(p)'})
        assert to_spec(model).program.expressions['lcoe'].in_math is False, (
            'the unread nonlinear body loads rather than being refused, and nothing in the math reads it'
        )
        assert 'lcoe' in to_markdown(model), 'and the page prints it, under its own name'


class TestRefusals:
    def test_a_parsed_node_pickles_and_stays_frozen(self):
        import pickle

        node = parse('sum(p, over=snapshot)')
        copy = pickle.loads(pickle.dumps(node))
        assert copy == node
        with pytest.raises(TypeError, match='does not support item assignment'):
            operator.setitem(copy.kwargs, 'over', NameNode('generator'))

    @pytest.mark.parametrize(
        ('text', 'rewrite'),
        [
            pytest.param('p = p_max', r'Write == for equality', id='a-lone-equals'),
            pytest.param('p ^ 2', r"power is written '\*\*', not '\^'", id='caret-for-power'),
            pytest.param('0 <= p <= p_max', r'Split the chain into two comparisons', id='a-chained-comparison'),
            pytest.param('a > 0 AND 0 < b < 1', r"'<' follows a complete comparison", id='a-chain-in-a-condition'),
        ],
    )
    def test_a_parse_failure_names_the_rewrite(self, text, rewrite):
        with pytest.raises(SchemaError, match=rewrite):
            parse(text)

    @pytest.mark.parametrize(
        ('text', 'rewrite'),
        [
            pytest.param('p_max > 0 & committable', r'Write AND', id='ampersand'),
            pytest.param('p_max > 0 && committable', r'Write AND', id='doubled-ampersand'),
            pytest.param('p_max > 0 | committable', r'Write OR', id='pipe'),
            pytest.param('p_max > 0 || committable', r'Write OR', id='doubled-pipe'),
            pytest.param('~committable', r'Write NOT before the condition', id='tilde'),
            pytest.param('!committable', r'Write NOT before the condition', id='bang'),
            pytest.param('status = 0', r'is not a comparison. Write ==', id='a-lone-equals'),
        ],
    )
    def test_a_where_parse_failure_names_the_rewrite(self, text, rewrite):
        with pytest.raises(SchemaError, match=rewrite):
            parse(text)

    def test_a_comparison_with_no_left_side_is_no_chain(self):
        with pytest.raises(SchemaError) as caught:
            parse('a > 0 AND > 1')
        assert 'follows a complete comparison' not in str(caught.value), 'no comparison stands before this one'

    def test_a_parse_failure_is_raised_every_time_it_is_asked_for(self):
        for _ in range(2):
            with pytest.raises(SchemaError, match=r"power is written '\*\*'"):
                parse('p ^ 2')

    def test_a_fault_in_an_arm_names_the_entry_and_is_reported_once(self):
        model = cased({'opening': {'when': 'position(snapshot) == 0', 'expression': 'nope'}})
        model['constraints'] = {
            name: {'dims': ['snapshot', 'generator'], 'expression': f'p <= headroom + {n}'}
            for n, name in enumerate(('cap', 'floor'))
        }
        message = refusal_of(model)
        assert message.count("'nope' not found") == 1, 'two constraints read it; the fault is reported once'
        assert "Named expression 'headroom', case 'opening'" in message
        for name in ('cap', 'floor'):
            assert f"Constraint '{name}': named expression 'headroom' does not load" in message, (
                'a use site names the entry it could not read, and does not repeat its fault'
            )

    @pytest.mark.parametrize(
        'patch',
        [
            pytest.param({'constraints.balance.expression': ' + '.join(['p'] * 400) + ' >= load'}, id='a-constraint'),
            pytest.param({'objective.expression': ' + '.join(['sum(p)'] * 400)}, id='the-objective'),
            pytest.param({'variables.p.where': ' AND '.join(['p_max > 0'] * 400)}, id='a-where-string'),
        ],
    )
    def test_an_expression_too_deep_to_walk_fails_as_a_language_error(self, patch):
        with pytest.raises(LanguageError, match='past the 100 levels'):
            to_spec(varied(DISPATCH_MODEL, **patch))

    def test_an_unrelated_parse_failure_says_nothing_about_positions(self):
        with pytest.raises(SchemaError) as excinfo:
            parse('p_max >')
        assert 'position()' not in str(excinfo.value)


class TestEdgeCases:
    def test_the_five_words_are_words_in_every_string(self):
        """`AND`, `OR`, `NOT`, `True` and `False` were names in an expression and words in a where string (#1054)."""
        assert parse('not true') == NotNode(BooleanNode(True))
        assert parse('p <= true') == ComparisonNode('<=', NameNode('p'), BooleanNode(True)), (
            'the literal, on a side of a constraint too'
        )
        assert parse('p <= 1 and q <= 2') == AndNode(
            ComparisonNode('<=', NameNode('p'), NumberNode(1)), ComparisonNode('<=', NameNode('q'), NumberNode(2))
        ), 'and the connective, between two comparisons of an expression'

    @pytest.mark.parametrize(('text', 'expected'), ENTRY_NAMES.items(), ids=list(ENTRY_NAMES))
    def test_is_name_agrees_with_to_spec_on_an_entry_name(self, text, expected):
        """`is_name('count')` was True, yet `to_spec` refuses a dimension named `count`, which is an operator (#1084)."""
        assert is_name(text) is expected
        assert _loads_as_a_dimension(text) is expected, f'{text!r}: is_name and to_spec part'

    @pytest.mark.parametrize(
        ('rewrite', 'error', 'match'),
        [
            pytest.param(
                lambda node: setattr(node, 'op', '>='), FrozenInstanceError, 'cannot assign', id='a-comparison-sense'
            ),
            pytest.param(
                lambda node: operator.setitem(node.left.kwargs, 'over', NameNode('snapshot')),
                TypeError,
                'does not support item assignment',
                id='a-reduction-axis',
            ),
        ],
    )
    def test_a_parsed_expression_cannot_be_rewritten_under_another_pass(self, rewrite, error, match):
        """A pass handed a parsed tree could rewrite the operand another one reads (#197)."""
        node = parse('sum(p * cost, over=generator) == load')
        with pytest.raises(error, match=match):
            rewrite(node)

    def test_inf_is_a_name(self):
        """The language has no infinity, so `inf` is a name like any other (#863)."""
        assert parse('p <= inf').right == NameNode('inf')

    @pytest.mark.parametrize(
        ('text', 'rewrite'),
        [
            pytest.param('p <= .inf', 'declare missing: absent', id='dot-inf'),
            pytest.param('p >= -.inf', 'declare missing: absent', id='minus-dot-inf'),
            pytest.param('p <= 1e999', 'Write a smaller number', id='past-the-largest-float'),
        ],
    )
    def test_a_spelling_of_infinity_is_refused(self, text, rewrite):
        """`.inf` is no token, and a number past the largest float would be infinity (#863)."""
        with pytest.raises(SchemaError, match=rewrite):
            parse(text)

    @pytest.mark.parametrize(
        ('condition', 'expected'),
        [
            (_flag('a'), ['a']),
            (And(_flag('a'), _flag('b')), ['a', 'b']),
            (And(And(_flag('a'), _flag('b')), _flag('c')), ['a', 'b', 'c']),
        ],
        ids=['single', 'pair', 'chain'],
    )
    def test_conjuncts_flattens_the_and_spine(self, condition, expected):
        """A chain the grammar left-folds into nested `And`s comes back flat (#312)."""
        assert [n.name for n in _conjuncts(condition)] == expected

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('NOT', id='a-bare-not'),
            pytest.param('x AND AND', id='and-after-and'),
            pytest.param('p > 0 OR or', id='lower-case-or'),
            pytest.param('f(x, and=1)', id='a-keyword-named-and'),
        ],
    )
    def test_a_reserved_word_is_refused_as_a_name(self, text):
        """These read an entry named ``NOT``, ``AND`` or ``or``, where ``NOT x`` reads the word (#1040)."""
        with pytest.raises(SchemaError, match='which the language reserves in any case'):
            parse(text)

    @pytest.mark.parametrize('chunk', range(CHUNKS))
    def test_written_and_mutated_strings_read_as_the_oracle_reads_them(self, chunk):
        found = []
        for round_ in range(ROUNDS):
            for grammar, text in strings(Random(f'{round_}:{chunk}'), PER_CHUNK):
                if line := disagreement(grammar, text):
                    found.append(line)
        assert not found, report(found)

    @pytest.mark.parametrize('grammar', GRAMMARS)
    def test_each_way_of_nesting_stops_where_the_oracle_stops(self, grammar):
        found = [
            line for n in range(98, 103) for text in nested_shapes(grammar, n) if (line := disagreement(grammar, text))
        ]
        assert not found, report(found)

    def test_the_amount_words_cover_every_operator_with_an_amount(self):
        """An operator added to `BUILTINS` alone fails as a `KeyError` inside resolution (#401)."""
        keys = frozenset(name for name, builtin in BUILTINS.items() if builtin.required_value_kwargs)
        assert frozenset(AMOUNTS) == keys, (
            f'missing rows: {sorted(keys - set(AMOUNTS))}; stray rows: {sorted(set(AMOUNTS) - keys)}'
        )

    @pytest.mark.parametrize(
        ('mask', 'fragments'),
        [
            ('position(load) == 0', ["counts along a dimension's coordinates", "'load' is a parameter"]),
            ('position(nope) == 0', ["'nope' is not declared"]),
            (
                'position(snapshot, within=load[snapshot]) == 0',
                ['position(within=load[...]) does not name a dimension', "Declare the mapping under 'mappings:'"],
            ),
            (
                'position(snapshot, within=period[snapshot]) == 0',
                ["no key column over 'snapshot'", "Its key is ['period']"],
            ),
        ],
        ids=['a parameter', 'undeclared', 'within= is not a mapping', 'within= is over another dim'],
    )
    def test_a_position_the_language_cannot_resolve_is_refused(self, mask: str, fragments: list[str]):
        """`position(dim)` — the conversion #32 put on the left-hand side."""
        with pytest.raises(LanguageError) as caught:
            where_of(mask, Namespace(POSITION_SPEC), 'the mask')
        for fragment in fragments:
            assert fragment in str(caught.value)

    def test_a_count_over_a_list_reduces_every_dim_in_it_away(self):
        mask = where_of('count(q, over=[h, g]) >= 1', Namespace(small_spec()), 'probe')
        assert mask is not None
        assert mask.dims == (), "'q' is read over g and h, and both are counted away"
        assert mask.root.over == ('g', 'h'), 'the dims of the count are sorted, whatever the order written'

    def test_a_list_of_models_is_not_a_model(self):
        """Composition is Python's, not the file's (#30) — and the refusal is the package's own, so the CLI's one except catches it."""
        with pytest.raises(SchemaError, match='to_spec takes one file, one dict or one Spec, not a list'):
            to_spec([DISPATCH_MODEL, DISPATCH_MODEL])

    def test_a_parameter_named_inf_is_a_bound(self):
        """`inf` is an ordinary name, so a declared parameter `inf` bounds a variable (#863)."""
        spec = to_spec(
            varied(SMALL_MODEL, **{'parameters.inf': {'dims': ['g']}, 'variables.p.bounds': {'upper': 'inf'}})
        )
        assert spec.program.variables['p'].upper is not None, 'the bound reads the parameter'

    def test_a_call_carries_its_positional_and_keyword_arguments(self):
        node = parse('sum(p * cost, over=generator)')
        assert len(node.args) == 1, 'one positional argument; the keyword is not among them'
        assert isinstance(node.args[0], BinaryOperatorNode), 'the argument is an expression, not just a name'
        assert 'over' in node.kwargs

    @pytest.mark.parametrize(
        'condition',
        [
            Or(_flag('a'), _flag('b')),
            Not(_flag('a')),
            Or(And(_flag('a'), _flag('b')), _flag('c')),
            Not(And(_flag('a'), _flag('b'))),
        ],
        ids=['or', 'not', 'or-of-and', 'not-of-and'],
    )
    def test_conjuncts_does_not_split_or_or_not(self, condition):
        assert _conjuncts(condition) == (condition,), 'a non-AND top node is its own only conjunct'
