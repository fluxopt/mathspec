# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT


"""`docs/reference/language/expressions.md`, Expressions: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import dataclasses
import itertools
import operator
import os
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import FrozenInstanceError
from random import Random
from typing import Any

import pytest

from mathspec import to_spec
from mathspec._degree import check_binary, check_expression
from mathspec._grammar import NAME, RESERVED, _parser, parse
from mathspec._operators import AMOUNTS, BUILTINS, OPERATOR_NAMES
from mathspec._resolution import Namespace
from mathspec._spelling import spelled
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
from mathspec.errors import LanguageError, SchemaError
from mathspec.program import And, ParameterDefined, _conjuncts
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
from tests.grammar.generate import TOKEN, example_strings, nested_shapes, strings
from tests.grammar.oracle import Grammar, Refused, oracle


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


NAME_FIELDS = frozenset({'name', 'table', 'columns', 'names'})


NUMBER = re.compile(r'[0-9]+\.?[0-9]*(?:[eE][+-]?[0-9]+)?')


WORD = re.compile(NAME)


def package(text: str) -> object:
    """What the package's parser makes of *text*, past its memo, in the oracle's terms."""
    try:
        return parse.__wrapped__(text)
    except SchemaError as error:
        return Refused('too deep' if 'levels the language admits' in str(error) else 'syntax')


def shape(node: object) -> object:
    """*node* as nested tuples of type names and values, so a keyword's order and a number's type count too."""
    if isinstance(node, Refused):
        return ('refused', 'too deep' if node.why == 'out of stack' else node.why)
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return (type(node).__name__, *(shape(getattr(node, field.name)) for field in dataclasses.fields(node)))
    if isinstance(node, Mapping):
        return tuple((key, shape(value)) for key, value in node.items())
    if isinstance(node, tuple):
        return tuple(shape(item) for item in node)
    return (type(node).__name__, repr(node))


def names_in(node: object) -> Iterator[str]:
    """Every name *node* holds: of an entry, a callee, a keyword, a dimension table or a column."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            yield key
            yield from names_in(value)
    elif isinstance(node, tuple):
        for item in node:
            yield from names_in(item)
    elif dataclasses.is_dataclass(node) and not isinstance(node, type):
        for field in dataclasses.fields(node):
            value = getattr(node, field.name)
            if field.name in NAME_FIELDS and isinstance(value, str):
                yield value
            elif field.name in NAME_FIELDS and isinstance(value, tuple):
                yield from value
            else:
                yield from names_in(value)


def rearranged(grammar: Grammar, text: str) -> bool:
    """Whether the package read *text*, which the oracle refuses, out of tokens the oracle knows."""
    tokens = _parser().lex(text)
    return isinstance(oracle(grammar, ' '.join(text[token.start_pos : token.end_pos] for token in tokens)), Refused)


def against_a_name(text: str) -> bool:
    """Whether *text* writes a number directly before a name, by the generator's own tokens."""
    tokens = TOKEN.findall(text)
    return any(NUMBER.fullmatch(left) and WORD.fullmatch(right) for left, right in itertools.pairwise(tokens))


def excused(grammar: Grammar, text: str, old: object, new: object) -> bool:
    """Whether the two part in one of the ways the module docstring names."""
    if isinstance(old, Refused) and old.why == 'out of stack':
        return True
    if old == Refused('syntax') and not isinstance(new, Refused):
        return rearranged(grammar, text)
    if isinstance(old, Refused) or new == Refused('too deep'):
        return False
    if new == Refused('syntax') and against_a_name(text):
        return True
    return any(name.upper() in {word.upper() for word in RESERVED} for name in names_in(old))


def disagreement(grammar: Grammar, text: str) -> str | None:
    """Where the package and the oracle part on *text*, outside the excused differences, as a line to print."""
    old, new = oracle(grammar, text), package(text)
    if shape(old) == shape(new) or excused(grammar, text, old, new):
        return None
    return f'{grammar} {text!r}\n    oracle:  {old!r}\n    package: {new!r}'


def _report(found: list[str]) -> str:
    shown = '\n'.join(found[:12])
    return f'{len(found)} strings read differently, the first {min(len(found), 12)}:\n{shown}'


#: `position(dim)` needs a mapping over *that* dimension, so one over it and one into it.
POSITION_SPEC = to_spec(
    {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'period': {'dtype': 'int'}},
        'mappings': {'snapshot': {'period': {'dim': 'period'}}, 'period': {'snapshot': {'dim': 'snapshot'}}},
        'parameters': {'load': {'dims': ['snapshot']}},
        'variables': {'p': {'dims': ['snapshot']}},
    }
)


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

    def test_a_keyword_given_twice_is_refused(self):
        with pytest.raises(SchemaError, match='sum\\(over=\\) is given twice'):
            parse('sum(p, over=snapshot, over=generator)')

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

    def test_not_takes_one_comparison(self):
        assert parse('NOT a > 0 AND b') == AndNode(
            NotNode(ComparisonNode('>', NameNode('a'), NumberNode(0))), NameNode('b')
        )
        with pytest.raises(SchemaError, match='Cannot parse'):
            parse('NOT NOT a')

    def test_a_where_side_is_held_to_the_depth_an_expression_is(self):
        with pytest.raises(SchemaError, match='nests 121 deep'):
            parse(' + '.join(['p'] * 120) + ' > 0')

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

    def test_the_strings_reach_both_trees_and_refusals(self):
        count: Counter[tuple[Grammar, bool]] = Counter()
        for grammar, text in strings(Random('reach'), PER_CHUNK):
            count[grammar, isinstance(oracle(grammar, text), Refused)] += 1
        for grammar in GRAMMARS:
            trees, refusals = count[grammar, False], count[grammar, True]
            assert trees >= PER_CHUNK // 4, f'{grammar}: {trees} of {PER_CHUNK} strings parse, under a quarter'
            assert refusals >= PER_CHUNK // 4, (
                f'{grammar}: {refusals} of {PER_CHUNK} strings are refused, under a quarter'
            )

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

    @pytest.mark.parametrize(
        ('context', 'opening'),
        [
            pytest.param("Constraint 'k'", r"^Constraint 'k': both factors", id='a-context-prefixes-the-sentence'),
            pytest.param('', r'^both factors', id='an-empty-one-leaves-it-bare'),
        ],
    )
    def test_the_context_starts_the_sentence_and_an_empty_one_leaves_it_bare(self, context, opening):
        with pytest.raises(LanguageError, match=opening):
            check_binary(small_expression('p * q'), context, ceiling=1)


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

    def test_an_exponent_may_be_negated_and_a_negation_stacked(self):
        assert parse('2 ** -1').right == UnaryOperatorNode('-', NumberNode(1))
        assert parse('--x') == UnaryOperatorNode('-', UnaryOperatorNode('-', NameNode('x')))

    def test_a_keyword_may_stand_before_a_positional_argument(self):
        assert parse('sum(over=g, p)') == parse('sum(p, over=g)')
        assert parse('shift(along=t, offset=1, a > 0)') == parse('shift(a > 0, along=t, offset=1)')

    def test_a_symbol_needs_no_space_around_it(self):
        assert parse('p>0 AND q<1 OR(r)') == parse('p > 0 AND q < 1 OR (r)')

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

    def test_and_binds_tighter_than_or(self):
        assert parse('a OR b AND c') == OrNode(NameNode('a'), AndNode(NameNode('b'), NameNode('c')))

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
        ('text', 'right'),
        [
            ("g == 'wind'", KeywordNode('wind')),
            ('g == "wind"', KeywordNode('wind')),
            ("g == 'combined-cycle'", KeywordNode('combined-cycle')),
            ("g == 'CCGT 400MW'", KeywordNode('CCGT 400MW')),
            ("t > '2030-01-01'", KeywordNode('2030-01-01')),
            ("g == 'it\\'s'", KeywordNode("it's")),
            ('g == wind', NameNode('wind')),
        ],
        ids=['single', 'double', 'hyphen', 'space', 'date', 'escaped quote', 'bare'],
    )
    def test_a_quoted_right_hand_side_is_a_label(self, text, right):
        """Quoting says "label, not name" (#460): unquoted, `combined-cycle` or `CCGT 400MW` was unsayable, and a bare word may name an entry."""
        node = parse(text)
        assert isinstance(node, ComparisonNode)
        assert node.right == right

    def test_a_mapping_column_is_named_in_brackets(self):
        assert parse('ends[bus0] != ends[bus1]') == ComparisonNode(
            '!=', ColumnsNode('ends', ('bus0',)), ColumnsNode('ends', ('bus1',))
        )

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

    def test_a_bracketed_condition_is_still_a_condition(self):
        assert isinstance(parse('(a > 0) AND b'), AndNode)

    def test_a_condition_is_an_argument_of_a_call(self):
        assert parse('count(c > 0, over=g) >= 2') == ComparisonNode(
            '>=',
            FunctionCallNode('count', (ComparisonNode('>', NameNode('c'), NumberNode(0)),), {'over': NameNode('g')}),
            NumberNode(2),
        )

    def test_a_where_operator_the_language_has_is_never_refused(self):
        assert parse('status != 0') == ComparisonNode('!=', NameNode('status'), NumberNode(0.0))
        assert parse('p_max < 5') == ComparisonNode('<', NameNode('p_max'), NumberNode(5.0))

    @pytest.mark.parametrize(
        ('text', 'printed'),
        [
            pytest.param('p + q', 'p + q', id='a-sum-of-two-leaves-needs-no-brackets'),
            pytest.param('p + q * r', 'p + (q * r)', id='an-operator-operand-is-bracketed'),
            pytest.param('(p + q) * r', '(p + q) * r', id='and-so-is-the-one-the-file-bracketed'),
            pytest.param('-p', '-p', id='a-sign-on-a-leaf-stands-bare'),
            pytest.param('-(p + q)', '-(p + q)', id='and-brackets-what-it-negates'),
            pytest.param('sum(p, over=t) >= 0', 'sum(p, over=t) >= 0', id='a-call-carries-its-kwargs'),
            pytest.param('sum(p, by=[a, b]) >= 0', 'sum(p, by=[a, b]) >= 0', id='a-list-kwarg-keeps-its-brackets'),
            pytest.param("shift(p, along=t, edge='wrap') >= 0", "shift(p, along=t, edge='wrap') >= 0", id='a-keyword'),
            pytest.param('p >= q * r', 'p >= q * r', id='a-comparison-takes-its-sides-bare'),
            pytest.param('p >= 2', 'p >= 2', id='a-whole-number-keeps-no-fraction'),
            pytest.param('p >= 2.5', 'p >= 2.5', id='and-a-fractional-one-keeps-its-own'),
        ],
    )
    def test_a_node_prints_as_the_file_writes_it(self, text, printed):
        assert str(parse(text)) == printed, 'the spelling is the one a file could be written with'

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
        'label', ["it's", 'a\\b', 'a\tb', 'two\nlines', ''], ids=['quote', 'backslash', 'tab', 'newline', 'empty']
    )
    def test_a_label_prints_as_text_that_reads_back_as_the_label(self, label):
        printed = str(KeywordNode(label))
        assert parse(f'x == {printed}') == ComparisonNode('==', NameNode('x'), KeywordNode(label)), (
            f'{label!r} printed as {printed}, which reads back as another label'
        )

    def test_parentheses_cost_no_depth(self):
        """Sixty redundant parentheses were refused as nesting past 100 levels, when pyparsing ran out of stack (#1041)."""
        assert parse('(' * 5000 + 'x' + ')' * 5000) == NameNode('x'), (
            'five thousand parentheses around a name are the name'
        )

    def test_every_string_in_the_examples_reads_as_the_oracle_reads_it(self):
        found = [line for text in example_strings() for grammar in GRAMMARS if (line := disagreement(grammar, text))]
        assert not found, _report(found)

    @pytest.mark.parametrize('chunk', range(CHUNKS))
    def test_written_and_mutated_strings_read_as_the_oracle_reads_them(self, chunk):
        found = []
        for round_ in range(ROUNDS):
            for grammar, text in strings(Random(f'{round_}:{chunk}'), PER_CHUNK):
                if line := disagreement(grammar, text):
                    found.append(line)
        assert not found, _report(found)

    @pytest.mark.parametrize('grammar', GRAMMARS)
    def test_each_way_of_nesting_stops_where_the_oracle_stops(self, grammar):
        found = [
            line for n in range(98, 103) for text in nested_shapes(grammar, n) if (line := disagreement(grammar, text))
        ]
        assert not found, _report(found)

    def test_the_examples_give_the_generator_real_strings(self):
        parsed = Counter(
            grammar
            for text in example_strings()
            for grammar in GRAMMARS
            if not isinstance(oracle(grammar, text), Refused)
        )
        assert parsed['expression'] >= 300, f'{parsed["expression"]} example strings parse as expressions, under 300'
        assert parsed['condition'] >= 300, f'{parsed["condition"]} example strings parse as conditions, under 300'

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

    def test_a_signed_literal_is_a_number_on_a_side(self):
        spec = small_spec(**{'variables.p.where': 'c > -1 AND c < 10'})
        assert spec.variables['p'].where == 'c > -1 AND c < 10'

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

    def test_a_count_over_a_list_reduces_every_dim_in_it_away(self):
        mask = where_of('count(q, over=[h, g]) >= 1', Namespace(small_spec()), 'probe')
        assert mask is not None
        assert mask.dims == (), "'q' is read over g and h, and both are counted away"
        assert mask.root.over == ('g', 'h'), 'the dims of the count are sorted, whatever the order written'

    def test_a_list_of_models_is_not_a_model(self):
        """Composition is Python's, not the file's (#30) — and the refusal is the package's own, so the CLI's one except catches it."""
        with pytest.raises(SchemaError, match='to_spec takes one file, one dict or one Spec, not a list'):
            to_spec([DISPATCH_MODEL, DISPATCH_MODEL])

    def test_a_text_whose_last_line_ends_like_a_file_name_is_still_text(self):
        model = to_spec(DISPATCH_MODEL)
        assert to_spec(model.to_yaml().rstrip('\n') + '\ndescription: see notes.yaml') != model

    def test_a_parameter_named_inf_is_a_bound(self):
        """`inf` is an ordinary name, so a declared parameter `inf` bounds a variable (#863)."""
        spec = to_spec(
            varied(SMALL_MODEL, **{'parameters.inf': {'dims': ['g']}, 'variables.p.bounds': {'upper': 'inf'}})
        )
        assert spec.program.variables['p'].upper is not None, 'the bound reads the parameter'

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
        ('expression', 'text'),
        [
            pytest.param('p - c * p', 'p - (c * p)', id='a-difference'),
            pytest.param('-p / 2', '(-p) / 2', id='a-sign'),
            pytest.param('sum(p, over=g, by=g[h])', 'sum(p, over=[g], by=g[h])', id='a-sum-through-a-mapping'),
            pytest.param('at(r, by=g[h])', 'at(r, by=g[h])', id='a-lookup'),
            pytest.param('at(r, by=g[h], missing=0)', 'at(r, by=g[h], missing=0)', id='a-filled-lookup'),
            pytest.param(
                "shift(p, along=g, offset=1, edge='wrap', within=g[h])",
                "shift(p, along=g, offset=1, edge='wrap', within=g[h])",
                id='a-shift-within-a-group',
            ),
            pytest.param(
                'shift(p, along=g, offset=2, edge=0)', 'shift(p, along=g, offset=2, edge=0)', id='a-filled-edge'
            ),
            pytest.param('sum_back(p, along=g, window=3)', 'sum_back(p, along=g, window=3)', id='a-window'),
        ],
    )
    def test_an_operand_is_spelled_as_a_file_writes_it(self, expression: str, text: str):
        model: dict[str, Any] = varied(SMALL_MODEL, **{'expressions.e': expression})
        assert spelled(to_spec(model).program.expressions['e'].expression) == text
