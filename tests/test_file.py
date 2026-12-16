# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""`docs/reference/language/file.md`, File shape: what it promises, what it refuses, and its edge cases."""

from __future__ import annotations

import importlib

import pytest
import yaml
from pydantic import ValidationError

import mathspec._yaml as _yaml_module
from mathspec import to_spec
from mathspec._yaml import parse_yaml, read_yaml
from mathspec.errors import SchemaError
from tests.fixtures import DISPATCH_MODEL, OPERATOR_PROBES, raw_of, small_spec, varied

#: Every kind of thing a spec holds: an entry, a field two levels down, a list,
#: a section, the given sections, the cases of an expression, and a mapping
#: under its subject.
_PROBED = {
    **DISPATCH_MODEL,
    'mappings': {'generator': {'backup': {'dim': 'generator'}}},
    'expressions': {
        'price': {
            'dims': ['generator'],
            'cases': {'cheap': {'when': 'cost < 1', 'expression': 'cost'}},
            'otherwise': '2 * cost',
        }
    },
}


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


#: One document per rule this module owns, plus the two 1.1 coercions it keeps
#: on purpose — what the two scanners have to agree about.
_EVERY_RULE = (
    _BOOLISH_DIMS
    + 'flags: {a: true, b: false}\n'
    + 'kept: {stamp: 2024-01-01, sexagesimal: 12:30}\n'
    + 'merged:\n  base: &b {dtype: int}\n  use:\n    <<: *b\n    dtype: str\n'
    + 'nested: [{a: 1}, [2, 3], null, 4.5, "quoted"]\n'
)


class TestContract:
    def test_a_one_line_text_is_told_to_end_with_a_newline(self):
        with pytest.raises(FileNotFoundError, match='End YAML text with a newline'):
            to_spec('{dimensions: {t: {dtype: int}}}')


class TestRefusals:
    @pytest.mark.parametrize(
        'write',
        [
            pytest.param(lambda s: setattr(s, 'description', 'edited'), id='a-top-level-field'),
            pytest.param(lambda s: setattr(s.variables['p'], 'where', 'p_max > 1'), id='a-field-of-an-entry'),
            pytest.param(lambda s: setattr(s.variables['p'].bounds, 'upper', 1), id='a-field-two-levels-down'),
            pytest.param(lambda s: s.variables['p'].dims.append('extra'), id='a-name-appended-to-a-list'),
            pytest.param(lambda s: s.parameters.__setitem__('extra', s.parameters['cost']), id='an-entry-added'),
            pytest.param(lambda s: s.parameters.pop('cost'), id='an-entry-removed'),
            pytest.param(lambda s: s.given.parameters.__setitem__('extra', None), id='a-given-entry-added'),
            pytest.param(lambda s: s.expressions['price'].cases.pop('cheap'), id='a-case-removed'),
            pytest.param(lambda s: s.mappings['generator'].pop('backup'), id='a-mapping-removed'),
        ],
    )
    def test_a_loaded_spec_cannot_be_written_to(self, write):
        spec = to_spec(_PROBED)
        before = spec.to_yaml()
        with pytest.raises((ValidationError, TypeError, AttributeError)):
            write(spec)
        assert spec.to_yaml() == before, 'the spec still reads as it loaded'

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

    def test_a_complex_key_is_refused_in_our_tree(self, tmp_path):
        path = _write(tmp_path, MODEL + 'expressions:\n  ? [a, b]\n  : p\n')
        with pytest.raises(SchemaError, match='a key is a list or a mapping'):
            to_spec(path)

    def test_two_merge_keys_both_apply(self, tmp_path):
        path = _write(
            tmp_path,
            'anchors:\n  a: &a {dtype: int}\n  b: &b {description: periods}\n'
            + MODEL.replace('snapshot: {dtype: int}', 'snapshot:\n    <<: *a\n    <<: *b'),
        )
        with pytest.raises(SchemaError, match="unknown key 'anchors'"):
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

    @pytest.mark.parametrize(
        'text', [pytest.param('- a\n- b\n', id='a-sequence'), pytest.param('just a string\n', id='a-scalar')]
    )
    def test_a_non_mapping_document_is_a_load_error(self, tmp_path, text):
        """Otherwise `Spec(**raw)` raises a bare TypeError about `**`."""
        with pytest.raises(SchemaError, match='not a mapping of sections'):
            to_spec(_write(tmp_path, text))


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

    def test_the_canonical_form_writes_no_default(self):
        spelled = {
            'dimensions': {'g': {'dtype': 'str', 'ordered': False}},
            'variables': {'p': {'dims': ['g'], 'domain': 'continuous'}},
        }
        left_out = {'dimensions': {'g': {}}, 'variables': {'p': {'dims': ['g']}}}
        assert to_spec(spelled).to_yaml(canonical=True) == to_spec(left_out).to_yaml(canonical=True), (
            'every default is left out of the canonical form'
        )
        assert (
            to_spec(left_out).to_yaml(canonical=True)
            == 'version: 0\ndimensions:\n  g: {}\nvariables:\n  p: {dims: [g]}\n'
        ), 'an entry that sets no field still declares it, and the version is written'

    def test_the_tests_read_a_model_the_way_the_package_does(self, tmp_path):
        path = _write(tmp_path, _BOOLISH_DIMS)

        assert raw_of(path) == read_yaml(path), 'a path is read by the same loader the product uses'
        assert list(raw_of(_BOOLISH_DIMS)['dimensions']) == _BOOLISH, 'and so is a YAML string'

    def test_an_empty_file_is_an_empty_model(self, tmp_path):
        assert read_yaml(_write(tmp_path, '')) == {}, 'no document is an empty mapping rather than None'
        assert read_yaml(_write(tmp_path, '# only a comment\n')) == {}, 'and so is a document of comments alone'

    @pytest.mark.parametrize('top', [pytest.param({}, id='absent'), pytest.param({'version': 0}, id='zero')])
    def test_absent_and_zero_are_the_unstable_surface(self, top):
        """`version:` is refused when unknown, and does nothing else (#67)."""
        assert small_spec(**top).version == 0

    def test_the_version_gates_no_behaviour(self):
        """Two files differing only in a declared supported version build the same model."""
        assert small_spec().model_dump(exclude={'version'}) == small_spec(version=0).model_dump(exclude={'version'})

    def test_a_loaded_model_passes_through_as_itself(self):
        model = to_spec(DISPATCH_MODEL)
        assert to_spec(model) is model

    @pytest.mark.parametrize('name', ['m.yaml', 'dispatch', 'model.yaml.j2'], ids=str)
    def test_a_string_without_a_newline_is_read_as_a_file_whatever_it_is_called(self, tmp_path, name):
        path = tmp_path / name
        path.write_text(to_spec(DISPATCH_MODEL).to_yaml())
        assert to_spec(str(path)).to_dict() == to_spec(path).to_dict()

    def test_a_string_with_a_newline_is_read_as_the_yaml_itself(self):
        model = to_spec(DISPATCH_MODEL)
        assert to_spec(model.to_yaml()) == model

    @pytest.mark.parametrize('probe', OPERATOR_PROBES, ids=[p.stem for p in OPERATOR_PROBES])
    def test_to_dict_reproduces_the_model(self, probe):
        model = to_spec(probe)
        assert to_spec(model.to_dict()) == model

    def test_to_yaml_reproduces_the_model(self):
        model = to_spec(DISPATCH_MODEL)
        assert to_spec(parse_yaml(model.to_yaml())) == model

    def test_an_empty_section_is_not_written(self):
        written = to_spec(DISPATCH_MODEL).to_yaml()
        assert 'sos' not in written and 'macros' not in written, 'a section declaring nothing says nothing'

    def test_an_empty_kind_under_given_is_not_written(self):
        """`given: {parameters: {}}` was written back, though an empty section says nothing."""
        written = to_spec(varied(DISPATCH_MODEL, **{'given.parameters': {}})).to_dict()
        assert 'given' not in written, 'a kind of given entry that declares nothing is not written'

    def test_an_entry_whose_only_field_is_null_still_declares_it(self):
        """`g: {description: null}` wrote back as nothing, so the written file named a dimension it did not declare."""
        spec = to_spec({'dimensions': {'g': {'description': None}}, 'parameters': {'p': {'dims': ['g']}}})
        assert spec.to_dict()['dimensions'] == {'g': {}}, 'the null goes and the entry stays'
        assert to_spec(spec.to_dict()) == spec

    def test_only_true_and_false_are_booleans(self, tmp_path):
        """YAML 1.1 resolved these to bools, so the entry the file names is not the one that reaches the schema — ``no`` is Norway."""
        path = _write(tmp_path, _BOOLISH_DIMS)

        assert list(read_yaml(path)['dimensions']) == _BOOLISH, 'every boolish word is a str key, in file order'

    def test_real_booleans_still_parse(self, tmp_path):
        """The narrowed resolver keeps 1.2's `true`/`false` as booleans, not labels."""
        path = _write(tmp_path, 'flags:\n  a: true\n  b: false\n')

        assert read_yaml(path)['flags'] == {'a': True, 'b': False}, 'the two spellings YAML 1.2 keeps are still bools'

    def test_the_loader_yields_plain_types(self, tmp_path):
        """No loader wrapper may reach the schema or the AST."""
        raw = read_yaml(_write(tmp_path, MODEL))
        assert type(raw) is dict

        spec = to_spec(raw)
        assert all(type(name) is str for name in spec.dimensions), 'an entry is keyed by a plain str'
        assert type(spec.variables['p'].dims) is tuple, (
            'a list in the file is a tuple once loaded, so nothing appends to it'
        )
        assert all(type(d) is str for d in spec.variables['p'].dims)

    def test_a_merge_key_override_is_not_a_duplicate(self, tmp_path):
        """`<<:` then a key of the same name is an override — the point of merging."""
        path = _write(
            tmp_path,
            'defaults: &d\n  dims: [generator]\n'
            'dimensions:\n  generator: {dtype: str}\n'
            'variables:\n  p:\n    <<: *d\n    dims: [generator]\n',
        )

        assert read_yaml(path)['variables']['p']['dims'] == ['generator'], 'the explicit key wins over the merged one'
