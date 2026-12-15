# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""Each entry under `tests/verdicts/`: a model, and what `to_spec` says of it — it loads, or it is refused in these words."""

from __future__ import annotations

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

#: `spec` and `patch` make the model, `where` is a condition resolved against it, and the rest is the refusal.
WORDS = frozenset({'why', 'spec', 'patch', 'where', 'says', 'unsaid', 'message', 'raises'})
REFUSAL = frozenset({'says', 'unsaid', 'message', 'raises'})


def _entries() -> list[Any]:
    entries = []
    for path in sorted((ROOT / 'tests' / 'verdicts').glob('*.yaml')):
        document = read_yaml(path)
        assert set(document) <= {'models', 'verdicts'}, f'{path.name} holds a section the runner does not read'
        for name, entry in document['verdicts'].items():
            assert set(entry) <= WORDS, f'{path.stem}/{name}: {sorted(set(entry) - WORDS)} is no word of a verdict'
            entries.append(pytest.param(entry, id=f'{path.stem}/{name}'))
    return entries


def _model(spec: str | dict[str, Any] | None) -> dict[str, Any]:
    """`spec:` is a mapping, the name of a model in `tests/fixtures.py`, or a path from the repository root."""
    if spec is None:
        return fixtures.SMALL_MODEL
    if isinstance(spec, dict):
        return spec
    return getattr(fixtures, spec) if spec.isupper() else read_yaml(ROOT / spec)


def _listed(value: str | list[str] | None) -> list[str]:
    return [value] if isinstance(value, str) else value or []


@pytest.mark.parametrize('entry', _entries())
def test_a_verdict(entry: dict[str, Any]):
    model = fixtures.varied(_model(entry.get('spec')), **entry.get('patch', {}))
    refused = REFUSAL & set(entry)
    raises = pytest.raises(getattr(errors, entry.get('raises', 'LanguageError'))) if refused else nullcontext()
    with raises as caught:
        spec = to_spec(model)
        if 'where' in entry:
            mask = fixtures.where_of(entry['where'], Namespace(spec), 'probe')
            assert mask is not None, 'the condition decides some rows, so it is a mask rather than nothing'
    if not refused:
        return
    message = str(caught.value)
    if 'message' in entry:
        assert message == entry['message']
    for fragment in _listed(entry.get('says')):
        assert fragment in message, message
    for fragment in _listed(entry.get('unsaid')):
        assert fragment not in message, message
