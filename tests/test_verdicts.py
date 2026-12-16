# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Each entry under `tests/verdicts/`: a model, and what `to_spec` says of it — it loads, or it is refused in these words."""

from __future__ import annotations

import importlib
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from mathspec import errors
from mathspec._resolution import Namespace
from mathspec._validation import to_spec
from mathspec._yaml import read_yaml
from tests import fixtures

ROOT = Path(__file__).resolve().parent.parent

WORDS = frozenset(
    {'why', 'spec', 'patch', 'where', 'expression', 'dims', 'says', 'matches', 'unsaid', 'message', 'raises', 'rewrite'}
)
"""`spec` and `patch` make the model, `where` and `expression` are resolved against it, `dims` are what the expression
is over, `rewrite` is the patch the refusal suggests, which loads, and the rest is the refusal: `matches` is a pattern
searched for in it, as `pytest.raises(match=...)` searches."""
REFUSAL = frozenset({'says', 'matches', 'unsaid', 'message', 'raises'})
TIERS = ('contract', 'refusals', 'edge')
"""A row's tier, as the classes of a test module name it: what the page promises, what it refuses, and its edge cases."""


def _entries() -> list[Any]:
    entries = []
    for path in sorted((ROOT / 'tests' / 'verdicts').glob('*.yaml')):
        document = read_yaml(path)
        assert set(document) <= {'models', *TIERS}, f'{path.name} holds a section the runner does not read'
        for tier in TIERS:
            for name, entry in (document.get(tier) or {}).items():
                label = f'{path.stem}/{tier}/{name}'
                assert set(entry) <= WORDS, f'{label}: {sorted(set(entry) - WORDS)} is no word of a verdict'
                entries.append(pytest.param(path.stem, entry, id=label))
    return entries


def _model(spec: str | dict[str, Any] | None, module: str) -> dict[str, Any]:
    """`spec:` is a mapping, a path from the repository root, or the name of a model in `tests/fixtures.py` or in the test module of the page."""
    if spec is None:
        return fixtures.SMALL_MODEL
    if isinstance(spec, dict):
        return spec
    if not spec.isupper():
        return read_yaml(ROOT / spec)
    model = getattr(fixtures, spec, None)
    if model is None:
        model = getattr(importlib.import_module(f'tests.test_{module.replace("-", "_")}'), spec)
    return fixtures.raw_of(model) if isinstance(model, str) else model


def _listed(value: str | list[str] | None) -> list[str]:
    return [value] if isinstance(value, str) else value or []


@pytest.mark.parametrize(('module', 'entry'), _entries())
def test_a_verdict(module: str, entry: dict[str, Any]):
    model = fixtures.varied(_model(entry.get('spec'), module), **entry.get('patch', {}))
    refused = REFUSAL & set(entry)
    raises = pytest.raises(getattr(errors, entry.get('raises', 'LanguageError'))) if refused else nullcontext()
    with raises as caught:
        spec = to_spec(model)
        if 'where' in entry:
            mask = fixtures.where_of(entry['where'], Namespace(spec), 'probe')
            assert mask is not None, 'the condition decides some rows, so it is a mask rather than nothing'
        if 'expression' in entry:
            resolved = fixtures.expression_of(entry['expression'], Namespace(spec), 'probe')
    if 'dims' in entry:
        assert sorted(resolved.dims) == sorted(entry['dims']), 'the expression is over the dims it reads, and no other'
    if not refused:
        return
    if 'raises' in entry:
        assert type(caught.value).__name__ == entry['raises'], f'{entry["raises"]}, the class of what is wrong'
    message = str(caught.value)
    if 'message' in entry:
        assert message == entry['message']
    for fragment in _listed(entry.get('says')):
        assert fragment in message, message
    if 'matches' in entry:
        assert re.search(entry['matches'], message), message
    for fragment in _listed(entry.get('unsaid')):
        assert fragment not in message, message
    if 'rewrite' in entry:
        to_spec(fixtures.varied(model, **entry['rewrite']))
