# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""The normal form: one text for every file that means the same thing."""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

import mathspec as ms
from mathspec.__main__ import main
from mathspec._canonical import canonical_condition, canonical_text, laid_out, normalised
from mathspec._grammar import parse
from mathspec._syntax import (
    AndNode,
    BinaryOperatorNode,
    BooleanNode,
    ComparisonNode,
    FunctionCallNode,
    NameNode,
    NotNode,
    NumberNode,
    OrNode,
    UnaryOperatorNode,
)
from mathspec._yaml import dump_yaml
from tests.fixtures import DISPATCH_MODEL, EXAMPLES, SMALL_MODEL, SPECS, raw_of, varied

if TYPE_CHECKING:
    from mathspec._syntax import ParsedNode


FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'every_program_node.yaml'
GOLDEN_MODEL = Path(__file__).resolve().parent / 'typesetting' / 'golden' / 'model.yaml'


def _dumped(**patch: object) -> str:
    return ms.to_spec(varied(DISPATCH_MODEL, **patch)).to_yaml(canonical=True)


@pytest.mark.parametrize(
    ('written', 'canonical'),
    [
        pytest.param('a + c + b', 'a\n+ b\n+ c', id='the-terms-of-a-sum-are-sorted'),
        pytest.param('c * a * b', '(a * b) * c', id='and-the-factors-of-a-product'),
        pytest.param('b - a', '-a\n+ b', id='a-term-carries-its-sign-as-it-moves'),
        pytest.param('a + -b', 'a\n- b', id='and-a-sign-written-twice-is-folded-once'),
        pytest.param('a - (b - c)', 'a\n- (b - c)', id='a-bracketed-group-stays-one-term'),
        pytest.param('b - a - c', '-a\n+ b\n- c', id='terms-sort-under-the-signs-they-keep'),
        pytest.param('2 * 3 * a', '(2 * 3) * a', id='a-constant-is-never-folded-into-another'),
        pytest.param('b / a', 'b / a', id='a-division-is-not-reordered'),
        pytest.param('b ** a', 'b ** a', id='nor-is-an-exponent'),
        pytest.param('shift(p, edge=0, along=t)', 'shift(p, along=t, edge=0)', id='a-calls-kwargs-are-sorted'),
        pytest.param('at(q, by=r) - p', 'at(q, by=r)\n- p', id='a-call-sorts-as-the-text-it-prints'),
        pytest.param("at(q, missing='absent', by=r)", 'at(q, by=r)', id='at-says-absent-by-leaving-missing-out'),
        pytest.param('at(q, missing=0, by=r)', 'at(q, by=r, missing=0)', id='and-keeps-any-other-missing'),
        pytest.param("look(q, missing='absent')", "look(q, missing='absent')", id='and-any-other-call-keeps-it'),
    ],
)
def test_an_expression_is_written_one_way(written, canonical):
    assert canonical_text(written) == canonical, 'the normal form of the expression, whole'


def test_a_positional_argument_keeps_the_place_the_file_gave_it():
    """`sum(a, b)` is not `sum(b, a)` for any operator that takes two operands, so position is meaning and only keywords are sorted."""
    assert canonical_text('max(b, a)') == 'max(b, a)', 'the arguments stand where they were written'


def test_an_expression_of_one_term_stays_on_one_line():
    dumped = _dumped(**{'constraints.balance.expression': 'sum(p, over=generator) == load'})
    assert 'expression: sum(p, over=generator) == load' in dumped, 'nothing to break across lines'


def test_a_sum_is_broken_one_term_to_a_line():
    """What a term-per-line layout buys: a changed term is one line of a diff rather than a rewritten expression."""
    dumped = _dumped(**{'constraints.balance.expression': 'sum(p, over=generator) - load + 1 == 0'})
    assert '\n      1\n      - load\n      + sum(p, over=generator)\n      == 0\n' in dumped, (
        'the block scalar holds one term per line, each under its own sign, and the comparison closes it'
    )


def test_the_entries_of_a_section_are_sorted_by_name():
    dumped = ms.to_spec(
        varied(DISPATCH_MODEL, **{'constraints.a_cap.dims': [], 'constraints.a_cap.expression': 'sum(p) >= 0'})
    ).to_yaml(canonical=True)
    assert dumped.index('a_cap:') < dumped.index('balance:'), 'a section reads in name order, not file order'


#: The order the form writes the sections in, whatever order the file wrote
#: them in. It is the order of the fields on `Spec`, pinned here so that a
#: reordered field is a failing test rather than a quiet change to every diff.
SECTIONS = [
    'version',
    'description',
    'given',
    'dimensions',
    'mappings',
    'parameters',
    'conditions',
    'variables',
    'expressions',
    'objective',
    'constraints',
    'sos',
    'piecewise',
    'assumptions',
    'macros',
]


def _written_backwards(raw: object, depth: int = 3) -> object:
    """*raw* with every mapping down to *depth* levels written in reverse order."""
    if depth == 0 or not isinstance(raw, dict):
        return raw
    return {key: _written_backwards(value, depth - 1) for key, value in reversed(raw.items())}


@pytest.mark.parametrize('path', SPECS, ids=lambda path: path.stem)
def test_every_section_is_sorted_by_name(path):
    data = yaml.safe_load(ms.to_spec(path).to_yaml(canonical=True))
    for section, entries in data.items():
        if isinstance(entries, dict) and section != 'objective':
            assert list(entries) == sorted(entries), f'{path.name}: `{section}` reads in name order'


def test_a_macro_passed_missing_absent_keeps_it_in_the_form():
    """The form dropped `missing='absent'` from every call, so a macro that takes `missing` lost the keyword it requires and the canonical text was refused."""
    spec = ms.to_spec(
        varied(
            SMALL_MODEL,
            **{
                'parameters.d': {'dims': ['h']},
                'macros.look': {'args': ['x'], 'kwargs': ['missing'], 'template': 'at(x, by=g[h], missing=missing)'},
                'constraints.cap': {'dims': ['g'], 'expression': "p <= look(d, missing='absent')"},
            },
        )
    )
    text = spec.to_yaml(canonical=True)
    assert ms.to_spec(text).to_yaml(canonical=True) == text, 'the form loads and is a fixed point of itself'


@pytest.mark.parametrize(
    ('source', 'key', 'written', 'respelled'),
    [
        pytest.param(
            raw_of(EXAMPLES / 'operators' / 'sum_list.yaml'),
            'constraints.carrier_total.expression',
            'sum(p, over=[snapshot, generator]) <= limit',
            'sum(p, over=[generator, snapshot]) <= limit',
            id='the-names-in-over',
        ),
        pytest.param(
            raw_of(EXAMPLES / 'operators' / 'sum_by_column_lists.yaml'),
            'constraints.slot_cap.expression',
            'sum(p, over=[generator, period], by=slot_of[bus, technology]) <= cap',
            'sum(p, over=[generator, period], by=slot_of[technology, bus]) <= cap',
            id='the-columns-of-a-mapping',
        ),
        pytest.param(
            DISPATCH_MODEL,
            'variables.p.where',
            'p_max > 0 and cost > 0',
            'cost > 0 AND p_max > 0',
            id='the-operands-of-and-and-the-case-of-the-keyword',
        ),
        pytest.param(
            DISPATCH_MODEL,
            'constraints.balance.where',
            'load > 1 OR load < 0',
            '(load < 0) or load>1',
            id='the-operands-of-or-the-brackets-and-the-spacing',
        ),
        pytest.param(
            DISPATCH_MODEL,
            'variables.p.where',
            'p_max + cost > 0',
            'cost + p_max > 0',
            id='the-terms-on-a-side-of-a-comparison',
        ),
        pytest.param(
            DISPATCH_MODEL,
            'conditions.cheap',
            'cost < 1 AND NOT p_max',
            'not p_max and cost < 1',
            id='a-condition-entry-written-as-a-string',
        ),
        pytest.param(
            DISPATCH_MODEL,
            'assumptions.a_fraction',
            {'holds': 'p_max >= 0 AND p_max <= 1', 'where': 'p_max AND cost'},
            {'holds': 'p_max <= 1 and p_max >= 0', 'where': 'cost and p_max'},
            id='an-assumption-and-its-where',
        ),
        pytest.param(
            DISPATCH_MODEL,
            'parameters.cost.where',
            'p_max > 0 and p_max < 9',
            '(p_max<9) AND p_max > 0',
            id='the-where-of-a-parameter',
        ),
        pytest.param(
            raw_of(EXAMPLES / 'commitment.yaml'),
            'expressions.previous_status.cases.boundary.when',
            'committable and position(snapshot) == 0',
            'position(snapshot) == 0 AND committable',
            id='the-when-of-a-case',
        ),
        pytest.param(DISPATCH_MODEL, 'parameters.cost.missing', 1, 1.0, id='a-missing-value-of-a-float-parameter'),
        pytest.param(
            raw_of(GOLDEN_MODEL),
            'parameters.load.missing',
            {'by': 'bus[zone]', 'fill': {'south': 'absent', 'north': 0}, 'otherwise': 2},
            {'by': 'bus[zone]', 'fill': {'north': 0.0, 'south': 'absent'}, 'otherwise': 2.0},
            id='a-reading-per-label-of-a-float-parameter',
        ),
        pytest.param(
            DISPATCH_MODEL,
            'variables.p',
            {'dims': ['snapshot', 'generator'], 'where': 'p_max > 0', 'missing': 0},
            {'dims': ['snapshot', 'generator'], 'where': 'p_max > 0', 'missing': 0.0},
            id='a-missing-value-of-a-continuous-variable',
        ),
        pytest.param(
            DISPATCH_MODEL,
            'variables.p',
            {'dims': ['snapshot', 'generator'], 'where': 'p_max > 0', 'domain': 'integer', 'missing': 1},
            {'dims': ['snapshot', 'generator'], 'where': 'p_max > 0', 'domain': 'integer', 'missing': 1.0},
            id='a-missing-value-of-an-integer-variable',
        ),
    ],
)
def test_two_spellings_of_one_spec_write_one_canonical_text(source, key, written, respelled):
    """A list of names and the columns of a mapping in a call name a set, and the program reads them sorted."""
    texts = {ms.to_spec(varied(source, **{key: text})).to_yaml(canonical=True) for text in (written, respelled)}
    assert len(texts) == 1, 'one canonical text for both spellings'


@pytest.mark.parametrize(
    ('written', 'canonical'),
    [
        pytest.param('b and a', 'a AND b', id='and-is-sorted-and-upper-case'),
        pytest.param('c or (b or a)', 'a OR b OR c', id='a-chain-of-or-is-flattened'),
        pytest.param('(b or a) and c', '(a OR b) AND c', id='an-or-under-an-and-keeps-its-brackets'),
        pytest.param('c or b and a', 'a AND b OR c', id='an-and-under-an-or-needs-none'),
        pytest.param('not (b and a)', 'NOT (a AND b)', id='not-brackets-a-connective'),
        pytest.param('not a > 0', 'NOT (a > 0)', id='not-brackets-a-comparison'),
        pytest.param('not (not a)', 'NOT (NOT a)', id='and-another-not'),
        pytest.param('true or a', 'True OR a', id='a-literal'),
        pytest.param("tag == 'it\\'s'", "tag == 'it\\'s'", id='a-quoted-label-keeps-its-escape'),
        pytest.param('lk[h] == h', 'lk[h] == h', id='a-column-of-a-mapping'),
        pytest.param('count(b or a, over=t) >= 2', 'count(a OR b, over=t) >= 2', id='a-count'),
        pytest.param('count(a, over=t, by=g) >= 1', 'count(a, by=g, over=t) >= 1', id='a-calls-kwargs-are-sorted'),
    ],
)
def test_a_condition_is_printed_one_way(written, canonical):
    assert canonical_condition(written) == canonical, 'the normal form of the condition, whole'


def test_the_shell_writes_the_form_a_reviewer_diffs(tmp_path, capsys):
    """The command is the whole point of the form: a reviewer works in a shell and a version control diff, not in Python."""
    model = tmp_path / 'spec.yaml'
    model.write_text(ms.to_spec(DISPATCH_MODEL).to_yaml())
    assert main(['canonical', str(model)]) == 0, 'a spec the language accepts exits 0'
    assert capsys.readouterr().out == ms.to_spec(model).to_yaml(canonical=True), 'stdout is the form, whole'


def test_the_shell_refuses_a_spec_the_language_refuses(tmp_path, capsys):
    model = tmp_path / 'broken.yaml'
    model.write_text('constraints: {k: {dims: [], expression: "p >= "}}\n')
    assert main(['canonical', str(model)]) == 1, 'a refused file is exit status 1'
    assert capsys.readouterr().err, 'and its message on stderr'


def test_diff_prints_the_changed_line_and_exits_1(tmp_path, capsys):
    before, after = tmp_path / 'before.yaml', tmp_path / 'after.yaml'
    before.write_text(ms.to_spec(DISPATCH_MODEL).to_yaml())
    after.write_text(ms.to_spec(varied(DISPATCH_MODEL, **{'objective.expression': 'sum(2 * p * cost)'})).to_yaml())
    assert main(['diff', str(before), str(after)]) == 1, 'two specs that differ exit 1, as diff does'
    out = capsys.readouterr().out
    assert out.startswith(f'--- {before}\n+++ {after}\n'), 'a unified diff, headed by the two paths'
    changed = [line for line in out.splitlines() if line.startswith(('-', '+')) and not line.startswith(('---', '+++'))]
    assert changed == ['-  expression: sum(cost * p)', '+  expression: sum((2 * cost) * p)'], (
        'the one line that changed, in the canonical form, and nothing else'
    )


@pytest.mark.parametrize('broken', ['before', 'after'])
def test_diff_exits_2_when_either_file_is_refused(tmp_path, capsys, broken):
    paths = {'before': tmp_path / 'before.yaml', 'after': tmp_path / 'after.yaml'}
    for name, path in paths.items():
        path.write_text(
            'constraints: {k: {dims: [], expression: "p >= "}}\n'
            if name == broken
            else ms.to_spec(DISPATCH_MODEL).to_yaml()
        )
    assert main(['diff', str(paths['before']), str(paths['after'])]) == 2, 'a refused file exits 2, as diff does'
    captured = capsys.readouterr()
    assert captured.err, 'with the message on stderr'
    assert captured.out == '', 'and no diff on stdout'


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

#: The leaves a generated tree draws from. Two names that share a prefix and one
#: that sorts last make an ordering mistake visible.
LEAVES = ['a', 'b', 'c', 'd', 'long_name']


def _tree(rng: random.Random, depth: int = 0) -> ParsedNode:
    """One random expression tree, every node kind an expression can carry."""
    if depth >= 4 or rng.random() < 0.28:
        return rng.choice([NameNode(rng.choice(LEAVES)), NumberNode(float(rng.randint(1, 5)))])
    roll = rng.random()
    if roll < 0.12:
        return UnaryOperatorNode(rng.choice(['-', '+']), _tree(rng, depth + 1))
    if roll < 0.24:
        args = tuple(_tree(rng, depth + 2) for _ in range(rng.randint(1, 2)))
        keywords = rng.sample(['over', 'by', 'along', 'within'], rng.randint(0, 3))
        return FunctionCallNode(
            rng.choice(['sum', 'at', 'shift']), args, {key: NameNode(rng.choice(LEAVES)) for key in keywords}
        )
    return BinaryOperatorNode(rng.choice(['+', '-', '*', '/', '**']), _tree(rng, depth + 1), _tree(rng, depth + 1))


def _value(node: ParsedNode, env: dict[str, float]) -> float:
    """What the tree computes, for the one question a normal form must answer the same."""
    if isinstance(node, NumberNode):
        return node.value
    if isinstance(node, NameNode):
        return env[node.name]
    if isinstance(node, UnaryOperatorNode):
        return -_value(node.operand, env) if node.op == '-' else _value(node.operand, env)
    if isinstance(node, FunctionCallNode):
        return sum(_value(argument, env) for argument in node.args)
    assert isinstance(node, BinaryOperatorNode), f'{node} is not a kind this evaluator was given'
    left, right = _value(node.left, env), _value(node.right, env)
    return {'+': left + right, '-': left - right, '*': left * right, '/': left / right, '**': left**right}[node.op]


def test_every_spelling_of_one_sum_writes_one_text():
    """Written in any order, with any term negated, one sum writes one text — which is the whole claim the form makes, over every permutation rather than the one a test author would have picked."""
    for seed in range(150):
        rng = random.Random(seed)
        terms = [str(_tree(rng, 2)) for _ in range(rng.randint(3, 4))]
        signs = [rng.choice(['+', '-']) for _ in terms]
        written = set()
        for order in itertools.permutations(range(len(terms))):
            head, *rest = order
            text = f'-({terms[head]})' if signs[head] == '-' else f'({terms[head]})'
            text += ''.join(f' {signs[i]} ({terms[i]})' for i in rest)
            written.add(canonical_text(text))
        assert len(written) == 1, f'seed {seed}: one sum wrote {len(written)} texts: {sorted(written)}'


#: The names a generated condition draws from, each read as true or false.
FLAGS = ['a', 'b', 'c', 'long_flag']


def _condition_tree(rng: random.Random, depth: int = 0) -> str:
    """One random condition over the flags, written with any case and any brackets a file could use."""
    if depth >= 4 or rng.random() < 0.3:
        return rng.choice([*FLAGS, 'true', 'False'])
    roll = rng.random()
    if roll < 0.2:
        return f'{rng.choice(["not", "NOT"])} ({_condition_tree(rng, depth + 1)})'
    word = rng.choice(['and', 'AND', 'or', 'OR'])
    return f'({_condition_tree(rng, depth + 1)}) {word} ({_condition_tree(rng, depth + 1)})'


def _truth(node: object, env: dict[str, bool]) -> bool:
    if isinstance(node, NameNode):
        return env[node.name]
    if isinstance(node, BooleanNode):
        return node.value
    if isinstance(node, NotNode):
        return not _truth(node.operand, env)
    if isinstance(node, AndNode):
        return _truth(node.left, env) and _truth(node.right, env)
    assert isinstance(node, OrNode), f'{node} is not a kind this evaluator was given'
    return _truth(node.left, env) or _truth(node.right, env)


# ---------------------------------------------------------------------------
# The layout every spec this package writes shares: short lists and value maps on one line.
# ---------------------------------------------------------------------------


LONG = 'a description that runs past the hundred columns a line of lists holds to, and keeps going after it for a while'


@pytest.mark.parametrize(
    ('data', 'written'),
    [
        pytest.param({'dims': ['snapshot', 'generator']}, 'dims: [snapshot, generator]\n', id='a-list-of-names'),
        pytest.param({'dims': []}, 'dims: []\n', id='an-empty-list'),
        pytest.param({'bounds': {'lower': 0, 'upper': 'p_max'}}, 'bounds: {lower: 0, upper: p_max}\n', id='bounds'),
        pytest.param(
            {'p': {'dims': ['snapshot'], 'domain': 'binary'}},
            'p: {dims: [snapshot], domain: binary}\n',
            id='a-declaration-of-words',
        ),
        pytest.param(
            {'links': [['p', 'bp_x'], ['cost', 'bp_y']]},
            'links: [[p, bp_x], [cost, bp_y]]\n',
            id='a-list-of-short-lists',
        ),
        pytest.param(
            {'p': {'dims': ['snapshot'], 'description': 'output of a generator'}},
            'p:\n  dims: [snapshot]\n  description: output of a generator\n',
            id='a-declaration-with-a-description-keeps-a-key-to-a-line',
        ),
        pytest.param(
            {'balance': {'expression': 'p - load == 0'}},
            'balance:\n  expression: p - load == 0\n',
            id='a-declaration-with-an-expression-of-several-words-keeps-a-key-to-a-line',
        ),
        pytest.param(
            {'objective': {'sense': 'minimize', 'expression': 'sum(p)'}},
            'objective:\n  sense: minimize\n  expression: sum(p)\n',
            id='an-expression-of-one-word-keeps-a-key-to-a-line',
        ),
        pytest.param(
            {'labels': ['München', 'Zürich', 'Göteborg', 'Kraków', 'Łódź', 'Málaga', 'Thessaloníki', 'Ålesund']},
            'labels: [München, Zürich, Göteborg, Kraków, Łódź, Málaga, Thessaloníki, Ålesund]\n',
            id='a-name-with-an-accent-counts-as-its-characters',
        ),
        pytest.param({'labels': ['a' * 90]}, f'labels: [{"a" * 90}]\n', id='a-line-of-100-characters-holds-its-list'),
        pytest.param(
            {'labels': ['a' * 91]}, f'labels:\n- {"a" * 91}\n', id='a-line-of-101-characters-is-one-item-to-a-line'
        ),
        pytest.param(
            {'p': {'labels': ['a' * 89]}},
            f'p:\n  labels:\n  - {"a" * 89}\n',
            id='the-indent-and-the-key-count-toward-the-line',
        ),
        pytest.param({'p': {'description': LONG}}, f'p:\n  description: {LONG}\n', id='a-long-line-is-not-wrapped'),
        pytest.param(
            {'expression': 'p\n- load\n== 0'},
            'expression: |-\n  p\n  - load\n  == 0\n',
            id='a-multi-line-string-is-a-block-scalar',
        ),
        pytest.param(
            {'links': [['p\n+ q', 'bp_x']]},
            'links:\n- - |-\n    p\n    + q\n  - bp_x\n',
            id='nor-is-a-list-holding-a-multi-line-string',
        ),
        pytest.param(
            {'p': {'description': 'Output of a unit. It is never negative.'}},
            'p:\n  description: >-\n    Output of a unit.\n    It is never negative.\n',
            id='prose-is-one-sentence-to-a-line',
        ),
        pytest.param(
            {'p': {'description': 'Output, e.g. the power a unit sends.'}},
            'p:\n  description: Output, e.g. the power a unit sends.\n',
            id='an-abbreviation-does-not-end-a-sentence',
        ),
        pytest.param(
            {'p': {'description': 'Output of a unit.  It is never negative.'}},
            'p:\n  description: Output of a unit.  It is never negative.\n',
            id='two-spaces-between-sentences-keep-the-text-on-one-line',
        ),
        pytest.param(
            {'p': {'description': 'Output of a unit. It is never negative. '}},
            "p:\n  description: 'Output of a unit. It is never negative. '\n",
            id='a-trailing-space-keeps-the-text-on-one-line',
        ),
    ],
)
def test_the_layout(data, written):
    """Each case under a file's description, as a spec's sections sit under its root, which is a block mapping."""
    assert dump_yaml({'description': 'one case', **data}) == f'description: one case\n{written}', (
        'the text written, whole'
    )


@pytest.mark.parametrize('path', SPECS, ids=lambda path: path.stem)
def test_every_spec_written_back_out_reads_as_itself(path):
    """A folded description reads back as the one-line string it was, so the spec is equal, not merely alike."""
    spec = ms.to_spec(path)
    assert ms.to_spec(spec.to_yaml()) == spec


def _top(rng: random.Random) -> ParsedNode:
    node = _tree(rng)
    return ComparisonNode(rng.choice(['<=', '>=', '==']), node, _tree(rng, 2)) if rng.random() < 0.3 else node


def test_the_form_is_a_fixed_point_on_any_tree_at_all():
    """2000 generated trees print to text the grammar reads back as the same tree."""
    for seed in range(2000):
        node = _top(random.Random(seed))
        printed = laid_out(normalised(node))
        assert normalised(parse(printed)) == normalised(node), (
            f'seed {seed}: `{node}` printed as `{printed}`, which reads back as another tree'
        )
