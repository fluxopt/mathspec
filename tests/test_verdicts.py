# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Each entry under `tests/verdicts/`: a model, and what `to_spec` says of it — it loads, or it is refused in these words."""

from __future__ import annotations

import importlib
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from mathspec import errors
from mathspec._resolution import Namespace
from mathspec._validation import to_spec
from mathspec._yaml import read_yaml
from tests import fixtures

if TYPE_CHECKING:
    from mathspec.program import Expression

ROOT = Path(__file__).resolve().parent.parent
MERGE = 'tag:yaml.org,2002:merge'

WORDS = frozenset(
    {'why', 'spec', 'patch', 'where', 'expression', 'dims', 'says', 'matches', 'unsaid', 'message', 'raises', 'rewrite'}
)
"""`spec` and `patch` make the model, `where` and `expression` are resolved against it, `dims` are what the expression
is over, `rewrite` is the patch the refusal suggests, which loads, and the rest is the refusal: `matches` is a pattern
searched for in it, as `pytest.raises(match=...)` searches."""
REFUSAL = frozenset({'says', 'matches', 'unsaid', 'message', 'raises'})
TIERS = ('contract', 'refusals', 'edge')
"""A row's tier, as the classes of a test module name it: what the page promises, what it refuses, and its edge cases.
`-k Contract`, `-k Refusals` and `-k EdgeCases` select one tier across the suite, rows and tests alike."""


def _entries(tier: str) -> list[Any]:
    entries = []
    for path in sorted((ROOT / 'tests' / 'verdicts').glob('*.yaml')):
        document = read_yaml(path)
        assert set(document) <= set(TIERS), f'{path.name} holds a section the runner does not read'
        overridden = _overridden(path.read_text(encoding='utf-8'))
        assert not overridden, (
            f'{path.name}: a `<<:` merge sets {overridden}, and the row sets it again. Write the row out.'
        )
        for name, entry in (document.get(tier) or {}).items():
            label = f'{path.stem}/{tier}/{name}'
            _checked(label, entry)
            entries.append(pytest.param(path.stem, entry, id=label))
    return entries


def _checked(label: str, entry: dict[str, Any]) -> None:
    """Refuse a row whose words claim nothing, so a green run means each row checked what it says."""
    assert set(entry) <= WORDS, f'{label}: {sorted(set(entry) - WORDS)} is no word of a verdict'
    assert set(entry) & {'spec', 'patch', 'where', 'expression'}, (
        f'{label} names no model, patch, where: or expression:, so it claims only that the small model loads'
    )
    for word in ('says', 'matches', 'unsaid', 'message'):
        if word in entry:
            fragments = _listed(entry[word])
            assert fragments and all(fragments), f'{label}: an empty {word}: holds the refusal to nothing'
    assert 'dims' not in entry or 'expression' in entry, f'{label}: dims: are what an expression: is over'
    assert 'rewrite' not in entry or REFUSAL & set(entry), (
        f'{label}: a rewrite: answers a refusal, and the row has none'
    )


def _overridden(text: str) -> list[str]:
    """The keys a row sets beside a `<<:` merge that also sets them: PyYAML lets the row win without a word."""
    found = []
    for node in _rows(yaml.compose(text, Loader=yaml.SafeLoader)):
        merged = {key.value for value in _merges(node) for key, _ in value.value}
        found += sorted(merged & {key.value for key, _ in node.value if key.tag != MERGE})
    return found


def _rows(document: yaml.Node | None) -> list[yaml.MappingNode]:
    if not isinstance(document, yaml.MappingNode):
        return []
    tiers = [value for key, value in document.value if key.value in TIERS and isinstance(value, yaml.MappingNode)]
    return [row for tier in tiers for _, row in tier.value if isinstance(row, yaml.MappingNode)]


def _merges(node: yaml.MappingNode) -> list[yaml.MappingNode]:
    values = [value for key, value in node.value if key.tag == MERGE]
    flat = [item for value in values for item in (value.value if isinstance(value, yaml.SequenceNode) else [value])]
    return [item for item in flat if isinstance(item, yaml.MappingNode)]


def _model(spec: str | dict[str, Any] | None, module: str) -> dict[str, Any]:
    """`spec:` is a mapping, a path from the repository root, or the name of a model in `tests/fixtures.py` or in the test module of the page, and not of two models."""
    if spec is None:
        return fixtures.SMALL_MODEL
    if isinstance(spec, dict):
        return spec
    if not spec.isupper():
        return read_yaml(ROOT / spec)
    shared = getattr(fixtures, spec, None)
    local = getattr(importlib.import_module(f'tests.test_{module.replace("-", "_")}'), spec, None)
    assert shared is None or local is None or shared is local, (
        f'{spec} names a model in tests/fixtures.py and another in the test module of {module}. Rename one.'
    )
    model = local if shared is None else shared
    assert model is not None, f'{spec} names no model in tests/fixtures.py or in the test module of {module}'
    return fixtures.raw_of(model) if isinstance(model, str) else model


def _listed(value: str | list[str] | None) -> list[str]:
    return [value] if isinstance(value, str) else value or []


def _load(model: dict[str, Any], entry: dict[str, Any]) -> Expression | None:
    """Load *model*, then resolve the row's `where:` and `expression:` against it, so a rewrite meets them too."""
    spec = to_spec(model)
    if 'where' in entry:
        mask = fixtures.where_of(entry['where'], Namespace(spec), 'probe')
        assert mask is not None, 'the condition decides some rows, so it is a mask rather than nothing'
    if 'expression' in entry:
        return fixtures.expression_of(entry['expression'], Namespace(spec), 'probe')
    return None


def verdict(module: str, entry: dict[str, Any]) -> None:
    """Check one row of the page *module*: its model loads, or is refused in its words and loads once rewritten."""
    model = fixtures.varied(_model(entry.get('spec'), module), **entry.get('patch', {}))
    refused = REFUSAL & set(entry)
    raises = pytest.raises(getattr(errors, entry.get('raises', 'LanguageError'))) if refused else nullcontext()
    with raises as caught:
        resolved = _load(model, entry)
    if 'dims' in entry:
        assert resolved is not None
        assert sorted(resolved.dims) == sorted(entry['dims']), 'the expression is over the dims it reads, and no other'
    if not refused:
        return
    if 'raises' in entry:
        assert type(caught.value).__name__ == entry['raises'], f'{entry["raises"]}, the class of what is wrong'
    message = str(caught.value)
    if 'message' in entry:
        assert message == entry['message']
    for fragment in _listed(entry.get('says')):
        assert fragment in message, f'the refusal says {fragment!r}: {message}'
    if 'matches' in entry:
        assert re.search(entry['matches'], message), f'the refusal matches {entry["matches"]!r}: {message}'
    for fragment in _listed(entry.get('unsaid')):
        assert fragment not in message, f'the refusal does not say {fragment!r}: {message}'
    if 'rewrite' in entry:
        _load(fixtures.varied(model, **entry['rewrite']), entry)


class TestContract:
    @pytest.mark.parametrize(('module', 'entry'), _entries('contract'))
    def test_a_verdict(self, module: str, entry: dict[str, Any]):
        verdict(module, entry)


class TestRefusals:
    @pytest.mark.parametrize(('module', 'entry'), _entries('refusals'))
    def test_a_verdict(self, module: str, entry: dict[str, Any]):
        verdict(module, entry)


class TestEdgeCases:
    @pytest.mark.parametrize(('module', 'entry'), _entries('edge'))
    def test_a_verdict(self, module: str, entry: dict[str, Any]):
        verdict(module, entry)


def _page(root: Path, text: str) -> None:
    page = root / 'tests' / 'verdicts'
    page.mkdir(parents=True)
    (page / 'named.yaml').write_text(text, encoding='utf-8')


@pytest.mark.parametrize(
    'row',
    [
        pytest.param('{}', id='an-empty-row'),
        pytest.param('{ why: a reason and nothing else }', id='a-why-alone'),
        pytest.param("{ patch: { variables.p.dims: [zzz] }, says: '' }", id='an-empty-says'),
        pytest.param('{ patch: { variables.p.dims: [zzz] }, says: null }', id='a-null-says'),
        pytest.param('{ patch: { variables.p.dims: [zzz] }, says: [] }', id='no-fragment-to-say'),
        pytest.param("{ patch: { variables.p.dims: [zzz] }, unsaid: [nope, ''] }", id='an-empty-fragment-unsaid'),
        pytest.param('{ patch: { variables.p.where: g }, dims: [g] }', id='dims-with-no-expression'),
        pytest.param('{ patch: {}, rewrite: { variables.p.dims: [nope] } }', id='a-rewrite-with-no-refusal'),
        pytest.param('{ patch: { variables.p.dims: [zzz] }, sayz: zzz }', id='a-word-the-runner-does-not-read'),
    ],
)
def test_a_row_that_claims_nothing_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str):
    """Each of these ran green while checking nothing beyond a load or a refusal of any kind."""
    _page(tmp_path, f'refusals:\n  row: {row}\n')
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    with pytest.raises(AssertionError, match='named/refusals/row'):
        _entries('refusals')


def test_a_merge_the_row_overrides_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`<<:` let the row's own key win without a word, so a merged `says:` could be emptied unseen."""
    _page(tmp_path, 'refusals:\n  base: &base { patch: {}, says: the base }\n  row: { <<: *base, says: other }\n')
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    with pytest.raises(AssertionError, match=r"\['says'\]"):
        _entries('refusals')


def test_a_rewrite_meets_the_expression_that_was_refused():
    """A rewrite was loaded without the row's `expression:`, so a refusal of the expression took any rewrite."""
    entry = {'expression': 'nope * 2', 'says': "'nope' not found"}
    with pytest.raises(errors.LanguageError):
        verdict('named', {**entry, 'rewrite': {'parameters.other': {'dims': ['g']}}})
    verdict('named', {**entry, 'rewrite': {'parameters.nope': {'dims': ['g']}}})


def test_a_name_that_two_models_hold_is_refused(monkeypatch: pytest.MonkeyPatch):
    """The fixtures model won, so a page that defined its own model under the same name read the shared one."""
    module = importlib.import_module('tests.test_named')
    monkeypatch.setattr(module, 'SMALL_MODEL', {**fixtures.SMALL_MODEL}, raising=False)
    with pytest.raises(AssertionError, match='Rename one'):
        _model('SMALL_MODEL', 'named')


def test_a_model_is_read_the_way_the_package_reads_it(tmp_path: Path):
    """`raw_of` read YAML 1.1, so a dimension named `no` reached a test as `False` while `to_spec` saw the string."""
    words = ['no', 'se', 'on', 'off', 'yes', 'n', 'y']
    text = 'dimensions:\n' + ''.join(f'  {word}: {{dtype: str}}\n' for word in words)
    path = tmp_path / 'm.yaml'
    path.write_text(text)

    assert fixtures.raw_of(path) == read_yaml(path), 'a path is read by the same loader the product uses'
    assert list(fixtures.raw_of(text)['dimensions']) == words, 'and so is a YAML string'
