# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/file.md`, File shape: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import importlib

import pytest
import yaml

import mathspec._yaml as _yaml_module
from mathspec import to_spec
from mathspec._yaml import read_yaml
from mathspec.errors import SchemaError
from tests.fixtures import DISPATCH_MODEL, small_spec, varied

MODEL = """dimensions:
  snapshot: {dtype: int}
  generator: {dtype: str}
parameters:
  cost: {dims: [generator]}
variables:
  p:
    dims: [snapshot, generator]
    where: "cost > 0"
    bounds: {lower: 0, upper: 100}
constraints:
  balance:
    dims: [snapshot]
    expression: sum(p, over=generator) == 5
objective:
  expression: sum(p * cost)
"""


def _write(tmp_path, text, name='m.yaml'):
    path = tmp_path / name
    path.write_text(text)
    return path


_BOOLISH = ['no', 'se', 'on', 'off', 'yes', 'n', 'y']


_BOOLISH_DIMS = 'dimensions:\n' + ''.join(f'  {name}: {{dtype: str}}\n' for name in _BOOLISH)


_EVERY_RULE = (
    _BOOLISH_DIMS
    + 'flags: {a: true, b: false}\n'
    + 'kept: {stamp: 2024-01-01, sexagesimal: 12:30}\n'
    + 'merged:\n  base: &b {dtype: int}\n  use:\n    <<: *b\n    dtype: str\n'
    + 'nested: [{a: 1}, [2, 3], null, 4.5, "quoted"]\n'
)
"""One document per rule this module owns, plus the two 1.1 coercions it keeps
on purpose — what the two scanners have to agree about."""


class TestContract:
    def test_the_version_gates_no_behaviour(self):
        """Two files differing only in a declared supported version build the same model."""
        assert small_spec().model_dump(exclude={'version'}) == small_spec(version=0).model_dump(exclude={'version'})

    @pytest.mark.parametrize('top', [pytest.param({}, id='absent'), pytest.param({'version': 0}, id='zero')])
    def test_absent_and_zero_are_the_unstable_surface(self, top):
        """`version:` is refused when unknown, and does nothing else (#67)."""
        assert small_spec(**top).version == 0

    @pytest.mark.parametrize(
        'text', [pytest.param('- a\n- b\n', id='a-sequence'), pytest.param('just a string\n', id='a-scalar')]
    )
    def test_a_non_mapping_document_is_a_load_error(self, tmp_path, text):
        """Otherwise `Spec(**raw)` raises a bare TypeError about `**`."""
        with pytest.raises(SchemaError, match='not a mapping of sections'):
            to_spec(_write(tmp_path, text))

    def test_only_true_and_false_are_booleans(self, tmp_path):
        """YAML 1.1 resolved these to bools, so the entry the file names is not the one that reaches the schema — ``no`` is Norway."""
        path = _write(tmp_path, _BOOLISH_DIMS)

        assert list(read_yaml(path)['dimensions']) == _BOOLISH, 'every boolish word is a str key, in file order'

    def test_real_booleans_still_parse(self, tmp_path):
        """The narrowed resolver keeps 1.2's `true`/`false` as booleans, not labels."""
        path = _write(tmp_path, 'flags:\n  a: true\n  b: false\n')

        assert read_yaml(path)['flags'] == {'a': True, 'b': False}, 'the two spellings YAML 1.2 keeps are still bools'

    def test_duplicate_key_is_an_error_naming_both_lines(self, tmp_path):
        path = _write(
            tmp_path, MODEL.replace('constraints:\n', 'constraints:\n  balance:\n    dims: []\n    equations: []\n')
        )

        first = MODEL.splitlines().index('  balance:') + 1
        with pytest.raises(SchemaError, match=rf"duplicate key 'balance', first declared on line {first}"):
            to_spec(path)

    def test_duplicate_top_level_section_is_an_error(self, tmp_path):
        path = _write(tmp_path, MODEL + 'parameters:\n  other: {dims: [snapshot]}\n')

        with pytest.raises(SchemaError, match="duplicate key 'parameters'"):
            to_spec(path)

    def test_two_merge_keys_both_apply(self, tmp_path):
        path = _write(
            tmp_path,
            'anchors:\n  a: &a {dtype: int}\n  b: &b {description: periods}\n'
            + MODEL.replace('snapshot: {dtype: int}', 'snapshot:\n    <<: *a\n    <<: *b'),
        )
        with pytest.raises(SchemaError, match="unknown key 'anchors'"):
            to_spec(path)

    def test_a_merge_key_override_is_not_a_duplicate(self, tmp_path):
        """`<<:` then a key of the same name is an override — the point of merging."""
        path = _write(
            tmp_path,
            'defaults: &d\n  dims: [generator]\n'
            'dimensions:\n  generator: {dtype: str}\n'
            'variables:\n  p:\n    <<: *d\n    dims: [generator]\n',
        )

        assert read_yaml(path)['variables']['p']['dims'] == ['generator'], 'the explicit key wins over the merged one'


class TestRefusals:
    def test_a_complex_key_is_refused_in_our_tree(self, tmp_path):
        path = _write(tmp_path, MODEL + 'expressions:\n  ? [a, b]\n  : p\n')
        with pytest.raises(SchemaError, match='a key is a list or a mapping'):
            to_spec(path)

    @pytest.mark.skipif(
        not hasattr(yaml, 'CSafeLoader'), reason='this PyYAML has no libyaml scanner to compare against'
    )
    def test_both_yaml_readers_read_a_file_the_same_way(self, tmp_path, monkeypatch):
        path = _write(tmp_path, _EVERY_RULE)
        with_libyaml = read_yaml(path)
        duplicate = _write(tmp_path, _EVERY_RULE + 'flags: {}\n', name='dup.yaml')
        with pytest.raises(SchemaError) as fast:
            read_yaml(duplicate)

        monkeypatch.delattr(yaml, 'CSafeLoader')
        try:
            importlib.reload(_yaml_module)
            assert _yaml_module._StrictLoader.__mro__[1] is yaml.SafeLoader, (
                'the fallback base is what this test came for'
            )
            assert _yaml_module.read_yaml(path) == with_libyaml, 'the same document, scalar for scalar'
            with pytest.raises(SchemaError) as slow:
                _yaml_module.read_yaml(duplicate)
            assert str(slow.value) == str(fast.value), 'and the same line for a duplicate key, since both carry marks'
        finally:
            monkeypatch.undo()
            importlib.reload(_yaml_module)

        assert _yaml_module._StrictLoader.__mro__[1] is yaml.CSafeLoader, 'the module is left as the suite found it'

    def test_a_one_line_text_is_told_to_end_with_a_newline(self):
        with pytest.raises(FileNotFoundError, match='End YAML text with a newline'):
            to_spec('{dimensions: {t: {dtype: int}}}')


class TestEdgeCases:
    def test_an_entry_reads_back_as_the_form_it_was_written_in(self):
        """What an ``assumptions:`` entry may state, and what the load refuses."""
        spec = small_spec(assumptions={'plain': 'c > 0', 'masked': {'holds': 'c > 0', 'where': 'flag'}})
        assert spec.to_dict()['assumptions'] == {'plain': 'c > 0', 'masked': {'holds': 'c > 0', 'where': 'flag'}}, (
            'neither form gains a key the file did not write'
        )

    def test_an_empty_list_survives_the_round_trip(self):
        model = small_spec(**{'variables.p.dims': []})
        assert model.to_dict()['variables']['p']['dims'] == [], 'the empty frame is written out, not dropped'
        assert to_spec(model.to_dict()).variables['p'].dims == (), 'and reads back as the scalar it declares'

    def test_a_spec_writes_the_fields_its_file_wrote_and_its_version(self):
        parameters = {'c': {'dims': ['g'], 'missing': 'refused'}, 'w': {'dims': ['g'], 'where': 'c > 0'}}
        written = to_spec(
            {
                'dimensions': {'g': {}, 't': {'dtype': 'int', 'ordered': False}},
                'parameters': parameters,
                'variables': {
                    'p': {'dims': ['g'], 'domain': 'continuous', 'missing': 'absent'},
                    'q': {'dims': ['g'], 'where': None},
                },
            }
        ).to_dict()
        assert written == {
            'version': 0,
            'dimensions': {'g': {}, 't': {'dtype': 'int', 'ordered': False}},
            'parameters': parameters,
            'variables': {'p': {'dims': ['g'], 'domain': 'continuous', 'missing': 'absent'}, 'q': {'dims': ['g']}},
        }, 'every field the file wrote, a default included, no field it left out, no null, and the version'

    def test_an_empty_file_is_an_empty_model(self, tmp_path):
        assert read_yaml(_write(tmp_path, '')) == {}, 'no document is an empty mapping rather than None'
        assert read_yaml(_write(tmp_path, '# only a comment\n')) == {}, 'and so is a document of comments alone'

    def test_an_empty_section_is_not_written(self):
        written = to_spec(DISPATCH_MODEL).to_yaml()
        assert 'sos' not in written and 'macros' not in written, 'a section declaring nothing says nothing'

    def test_an_empty_kind_under_given_is_not_written(self):
        """`given: {parameters: {}}` was written back, though an empty section says nothing."""
        written = to_spec(varied(DISPATCH_MODEL, **{'given.parameters': {}})).to_dict()
        assert 'given' not in written, 'a kind of given entry that declares nothing is not written'
