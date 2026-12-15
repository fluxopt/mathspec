# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""What `to_spec` refuses with no data attached, and how it says so."""

from __future__ import annotations

import copy
import importlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, get_args

import pytest
import yaml
from pydantic import ValidationError

import mathspec._yaml as _yaml_module
from mathspec import advice, to_spec
from mathspec._boundedness import unbounded_notes
from mathspec._degree import check_binary, check_expression
from mathspec._exclusivity import CELL_BUDGET
from mathspec._operators import BUILTIN_NAMES
from mathspec._resolution import Namespace
from mathspec._spelling import spelled
from mathspec._typesetting import FORMATS, to_markdown, typeset, typeset_line
from mathspec._yaml import parse_yaml, read_yaml
from mathspec.errors import DimensionError, LanguageError, SchemaError
from mathspec.program import AdviceKind, Cases, Join, Reach, walk
from tests.fixtures import (
    DISPATCH_MODEL,
    EXAMPLES,
    SMALL_MODEL,
    SPECS,
    expression_of,
    raw_of,
    spec_of,
    varied,
    where_of,
)

if TYPE_CHECKING:
    from mathspec._typesetting import FormatName
    from mathspec.spec import Spec


def _spec(**patch) -> Spec:
    return to_spec(varied(SMALL_MODEL, **patch))


def _refusal(model: dict[str, Any] = SMALL_MODEL, **patch: Any) -> str:
    """The message `to_spec` refuses *model* patched with — and it has to refuse."""
    with pytest.raises(LanguageError) as caught:
        to_spec(varied(model, **patch))
    return str(caught.value)


def _kwarg_model(expression: str, dims: list[str] | None = None) -> dict[str, Any]:
    """A model over (snapshot, generator), with `zone` a mapping into `bus`."""
    return {
        'dimensions': {
            'snapshot': {'dtype': 'int', 'ordered': True},
            'bus': {'dtype': 'str'},
            'generator': {'dtype': 'str'},
        },
        'mappings': {'generator': {'bus': {'dim': 'bus'}}},
        'parameters': {'load': {'dims': ['snapshot']}},
        'variables': {'p': {'dims': ['snapshot', 'generator']}},
        'constraints': {'c': {'dims': ['snapshot'] if dims is None else dims, 'expression': expression}},
    }


class TestDimensionKwargs:
    """A dim kwarg that names nothing is a silent no-op, not an error — `sum(p, over=snapshto)` used to load."""

    @pytest.mark.parametrize(
        ('expression', 'fragments'),
        [
            pytest.param(
                'sum(p, over=snapshto) == load', ('correct the spelling', 'sum(over=snapshto)'), id='sum-over-typo'
            ),
            pytest.param(
                'sum(p, over=[generator, snapshto]) == 1',
                ('correct the spelling', 'sum(over=snapshto)'),
                id='sum-over-a-list-with-a-typo',
            ),
            pytest.param(
                'sum(p, over=generator, by=bus) == load',
                ("'bus' is a dimension with no members and no mappings", "Columns over 'bus': ['generator[bus]']"),
                id='by-names-a-dimension',
            ),
            pytest.param(
                'sum(p, over=generator, by=generatr[bus]) == load',
                ('does not name a dimension', "Did you mean 'generator'?"),
                id='by-dimension-typo',
            ),
            pytest.param(
                'shift(p, along=snapshto, offset=1) == load',
                ('does not name a declared dimension',),
                id='shift-over-typo',
            ),
        ],
    )
    def test_a_dim_kwarg_typo_is_rejected(self, expression, fragments):
        message = _refusal(_kwarg_model(expression))
        for fragment in fragments:
            assert fragment in message

    @pytest.mark.parametrize(
        ('dtype', 'where', 'match'),
        [
            ('datetime', 'g > 0', 'compares against 1970-01-01'),
            ('str', 'g == 3', 'matches no label'),
            ('int', "g > 'x'", 'matches nothing'),
            ('datetime', "g > 'not-a-date'", 'is not an ISO date'),
        ],
    )
    def test_a_where_comparison_must_match_the_declared_dtype(self, dtype, where, match):
        """The same guard one construct over (#460): polars reads `snapshot > 0` on a datetime as "after the epoch" and silently drops every earlier coordinate."""
        with pytest.raises(LanguageError, match=match):
            _spec(**{'dimensions.g': {'dtype': dtype}, 'variables.p.where': where})


_ONE_OF = {'dimensions.h': {'one_of': ['north', 'south']}}


class TestADimensionWithOneOf:
    """A dimension that lists its labels under ``one_of`` refuses a condition naming another (#519)."""

    @pytest.mark.parametrize(
        'patch',
        [
            pytest.param({'variables.r.where': "h == 'west'"}, id='a-dimension-equal-to-a-label'),
            pytest.param({'variables.r.where': "h != 'west'"}, id='a-dimension-not-equal-to-a-label'),
            pytest.param({'variables.r.where': 'h == west'}, id='an-unquoted-label'),
            pytest.param({'variables.p.where': "g[h] == 'west'"}, id='a-mapping-column-over-the-dimension'),
            pytest.param({'variables.p.where': "g[h] != 'west'"}, id='a-named-mapping-column'),
            pytest.param({'conditions.west': "h == 'west'"}, id='a-named-condition'),
            pytest.param({'assumptions.west': {'holds': "g[h] != 'west'"}}, id='an-assumption'),
        ],
    )
    def test_a_label_not_in_one_of_is_refused(self, patch):
        message = _refusal(**_ONE_OF, **patch)
        assert "'west' is not a label of 'h', which allows only ['north', 'south']" in message, message
        assert "add 'west' to the one_of of 'h'" in message, message

    @pytest.mark.parametrize(
        'entry',
        [
            pytest.param({'one_of': ['north', 'south']}, id='a-one-of'),
            pytest.param({'dtype': 'str'}, id='no-one-of'),
        ],
    )
    def test_the_spec_written_back_out_reads_as_itself(self, entry):
        spec = _spec(**{'dimensions.h': entry})
        assert to_spec(parse_yaml(spec.to_yaml())) == spec
        assert ('one_of' in spec.to_yaml()) == ('one_of' in entry), 'one_of is written only where the file lists one'


#: `position(dim)` needs a mapping over *that* dimension, so one over it and one into it.
POSITION_SPEC = to_spec(
    {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'period': {'dtype': 'int'}},
        'mappings': {'snapshot': {'period': {'dim': 'period'}}, 'period': {'snapshot': {'dim': 'snapshot'}}},
        'parameters': {'load': {'dims': ['snapshot']}},
        'variables': {'p': {'dims': ['snapshot']}},
    }
)


class TestPositionResolves:
    """`position(dim)` — the conversion #32 put on the left-hand side."""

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
    def test_it_refuses(self, mask: str, fragments: list[str]):
        with pytest.raises(LanguageError) as excinfo:
            where_of(mask, Namespace(POSITION_SPEC), 'the mask')
        for fragment in fragments:
            assert fragment in str(excinfo.value)


class TestAWhereSideIsReadInResolution:
    """The grammar hands a comparison's sides over as arithmetic, and the language decides here what a side may be."""

    def test_a_signed_literal_is_a_number_on_a_side(self):
        """`-1` is the expression grammar's literal, so a where reads it as it reads any number."""
        spec = _spec(**{'variables.p.where': 'c > -1 AND c < 10'})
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
            pytest.param(
                {'parameters.d': {'dims': ['h']}},
                'c <= at(d, by=g[h])',
                id='a-lookup-through-a-mapping',
            ),
            pytest.param(
                {}, 'c - shift(c, along=g, offset=1, edge=0) <= k AND position(g) > 0', id='a-translation-with-its-edge'
            ),
        ],
    )
    def test_a_where_comparing_expressions_loads(self, patch, where):
        spec = _spec(**patch, **{'variables.p.where': where})
        assert spec.variables['p'].where == where

    @pytest.mark.parametrize('fmt', sorted(FORMATS))
    def test_a_lone_case_comparing_expressions_loads(self, fmt: FormatName):
        """A `cases:` with one case that compared expressions was refused as if it could overlap its `otherwise` (#794)."""
        spec = to_spec(
            varied(
                SMALL_MODEL,
                expressions={
                    'e': {'dims': ['g'], 'cases': {'wide': {'when': 'c > 2 * k', 'expression': 'c'}}, 'otherwise': 0}
                },
            )
        )
        assert to_spec(spec.to_yaml()).program == spec.program, 'the when string reads back to the same mask'
        printed = typeset_line(spec, 'e', fmt).replace('\\_', '_')
        assert '> 2' in printed and 'otherwise' in printed, f'{fmt} prints the comparison and its otherwise'


class TestATermIsHeldToItsPlaceInResolution:
    """The grammar reads a term wherever a term may stand, and what a place does not take is refused here."""

    @pytest.mark.parametrize(
        ('where', 'plain'),
        [
            pytest.param("tag == ('north')", "tag == 'north'", id='parentheses-around-a-label'),
            pytest.param("(g[h]) == 'north'", "g[h] == 'north'", id='parentheses-around-a-column'),
            pytest.param(
                'shift(along=g, offset=1, flag)', 'shift(flag, along=g, offset=1)', id='a-keyword-before-the-condition'
            ),
        ],
    )
    def test_a_spelling_the_grammar_reads_is_the_condition_it_spells(self, where, plain):
        ns = Namespace(_spec())
        assert where_of(where, ns, 'probe') == where_of(plain, ns, 'probe'), 'the same mask as the plain spelling'


class TestAConditionIsAnOperand:
    """``count``, ``shift`` and ``at`` over a condition — the three calls that read one rather than arithmetic."""

    @pytest.mark.parametrize(
        'where',
        [
            pytest.param('count(flag, over=g) >= 2', id='a-bare-mask'),
            pytest.param('count(c > 0, over=g) == 0', id='a-comparison'),
            pytest.param('count(flag AND NOT shift(flag, along=g, offset=1), over=g) == 1', id='a-run-start'),
            pytest.param('count(c > 0, over=g) == 0 OR count(c < 0, over=g) == 0', id='two-counts-under-or'),
            pytest.param('shift(flag, along=g, offset=1)', id='a-translated-mask'),
            pytest.param('shift(flag, along=g, offset=-1)', id='a-translation-forwards'),
            pytest.param('count(shift(flag, along=g, offset=1), over=g) >= 1', id='a-translation-under-a-count'),
            pytest.param('at(r, by=g[h])', id='a-mask-read-through-a-mapping'),
            pytest.param("flag AND NOT at(h == 'north', by=g[h])", id='a-read-under-connectives'),
            pytest.param('count(at(r, by=g[h]), over=g) >= 1', id='a-read-under-a-count'),
            pytest.param('count(q, over=[g, h]) >= 1', id='a-count-over-a-list'),
        ],
    )
    def test_a_shape_the_language_admits(self, where):
        mask = where_of(where, Namespace(_spec()), 'probe')
        assert mask is not None, 'the condition decides some rows, so it is a mask rather than nothing'

    @pytest.mark.parametrize(
        ('where', 'dims', 'reads', 'shown'),
        [
            pytest.param(
                'at(has_curve, by=cost_of[curve])',
                ['cost_of'],
                {'has_curve', 'cost_of'},
                {'has_curve', 'curve'},
                id='the-key-that-arrives-is-a-dimension-with-members',
            ),
            pytest.param(
                'at(has_cost, by=curve[flow, effect])',
                ['curve'],
                {'has_cost', 'curve'},
                {'has_cost', 'flow', 'effect'},
                id='the-read-names-several-columns',
            ),
        ],
    )
    def test_a_read_names_several_columns_as_an_expression_does(self, where, dims, reads, shown):
        """A where string reads several columns of one dimension table, as an expression does (#781)."""
        spec = to_spec(
            {
                'dimensions': {name: {'dtype': 'str'} for name in ('curve', 'effect', 'flow')}
                | {'cost_of': {'over': ['flow', 'effect'], 'missing': 'refused'}},
                'mappings': {
                    'cost_of': {'curve': {'dim': 'curve'}},
                    'curve': {'flow': {'dim': 'flow'}, 'effect': {'dim': 'effect'}},
                },
                'parameters': {
                    'has_curve': {'dims': ['curve'], 'dtype': 'bool'},
                    'has_cost': {'dims': ['flow', 'effect'], 'dtype': 'bool'},
                },
                'variables': {'x': {'dims': dims}},
                'constraints': {'k': {'dims': dims, 'where': where, 'expression': 'x >= 0'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
            }
        )
        mask = spec.program.constraints['k'].where
        assert mask is not None
        assert sorted(mask.dims) == dims, 'the read lands on the columns the other end names'
        assert mask.names_read == reads, 'a tool attaches the dimension table as well as the operand'
        assert to_spec(spec.to_yaml()).program == spec.program, 'the where string reads back to the same mask'
        for fmt in ('markdown', 'latex', 'typst'):
            printed = typeset_line(spec, 'k', fmt).replace('\\_', '_')
            assert all(name in printed for name in shown), (
                f'{fmt} prints the operand and the mapping it is read through'
            )

    @staticmethod
    def _read_beside(other: str) -> dict[str, Any]:
        """A case on `at(r, by=g[h])` beside a case on *other*, over `g`."""
        return {
            'expressions': {
                'pick': {
                    'dims': ['g'],
                    'cases': {
                        'mapped': {'when': 'at(r, by=g[h])', 'expression': '1'},
                        'other': {'when': other, 'expression': '2'},
                    },
                    'otherwise': '0',
                }
            },
            'constraints': {'cap': {'dims': ['g'], 'expression': 'p <= pick'}},
        }

    def test_a_read_through_a_mapping_and_its_negation_load_in_a_case_when(self):
        """A coordinate reads one row of the mapping, so a case split by the read is decided at load."""
        assert _spec(**self._read_beside('not at(r, by=g[h])')).expressions['pick'].cases, 'the two cases load'

    def test_a_count_over_a_list_reduces_every_dim_in_it_away(self):
        """Over a list, the count is of the combinations of their labels, one number per remaining coordinate."""
        mask = where_of('count(q, over=[h, g]) >= 1', Namespace(_spec()), 'probe')
        assert mask is not None
        assert mask.dims == (), "'q' is read over g and h, and both are counted away"
        assert mask.root.over == ('g', 'h'), 'the dims of the count are sorted, whatever the order written'


class TestRulesDecidedWithoutData:
    """Every refusal the schema or the resolver makes with no data attached, one row each."""

    @pytest.mark.parametrize(
        ('operand', 'call', 'patch'),
        [
            pytest.param('q', 'sum(q, over=h, by=g[g])', {}, id='over-names-only-columns'),
            pytest.param(
                'qt',
                'sum(qt, over=[h, t], by=g[g])',
                {'dimensions.t': {}, 'variables.qt': {'dims': ['g', 'h', 't']}},
                id='over-names-a-dimension-beside-the-columns',
            ),
        ],
    )
    def test_the_rewrite_a_sum_grouped_by_the_whole_key_names_is_one_the_language_takes(self, operand, call, patch):
        """A refusal that names a call is holding out a rewrite, so the rewrite has to load."""
        message = _refusal(**{'constraints.k': {'dims': ['g'], 'expression': f'{call} >= 0'}}, **patch)
        named = re.search(r'Write (.*?), or group', message)
        assert named is not None, f'the refusal holds out no call to write instead: {message}'
        rewrite = named.group(1).replace('...', operand)
        _spec(**{'constraints.k': {'dims': ['g'], 'expression': f'{rewrite} >= 0'}}, **patch)


class TestAssumptions:
    """What an ``assumptions:`` entry may state, and what the load refuses."""

    def test_an_entry_round_trips_as_the_form_it_was_written_in(self):
        """A bare string stays one, and a mapping keeps only the keys it carried."""
        spec = _spec(assumptions={'plain': 'c > 0', 'masked': {'holds': 'c > 0', 'where': 'flag'}})
        assert spec.to_dict()['assumptions'] == {'plain': 'c > 0', 'masked': {'holds': 'c > 0', 'where': 'flag'}}, (
            'neither form gains a key the file did not write'
        )


class TestTheFrontDoor:
    def test_a_list_of_models_is_not_a_model(self):
        """Composition is Python's, not the file's (#30) — and the refusal is the package's own, so the CLI's one except catches it."""
        with pytest.raises(SchemaError, match='to_spec takes one file, one dict or one Spec, not a list'):
            to_spec([DISPATCH_MODEL, DISPATCH_MODEL])

    def test_a_text_whose_last_line_ends_like_a_file_name_is_still_text(self):
        model = to_spec(DISPATCH_MODEL)
        assert to_spec(model.to_yaml().rstrip('\n') + '\ndescription: see notes.yaml') != model

    def test_a_one_line_text_is_told_to_end_with_a_newline(self):
        """A str with no newline is a path, so a one-line flow mapping is a file that does not exist — and the message says why."""
        with pytest.raises(FileNotFoundError, match='End YAML text with a newline'):
            to_spec('{dimensions: {t: {dtype: int}}}')

    def test_a_text_that_is_not_a_model_says_how_a_string_was_read(self):
        with pytest.raises(SchemaError, match=r'YAML text: the file holds a .*, not a mapping of sections'):
            to_spec('- dimensions\n- variables\n')

    def test_an_empty_list_survives_the_round_trip(self):
        """`dims: []` is a scalar entry, not an absence — stripping it would put the variable on every dim it names."""
        model = _spec(**{'variables.p.dims': []})
        assert model.to_dict()['variables']['p']['dims'] == [], 'the empty frame is written out, not dropped'
        assert to_spec(model.to_dict()).variables['p'].dims == (), 'and reads back as the scalar it declares'

    def test_a_spec_writes_the_fields_its_file_wrote_and_its_version(self):
        """A spec wrote back some defaults its file left out, such as `domain: continuous`, and dropped others its file wrote, such as `ordered: false`."""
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


#: A model with room for a cased expression: two dimensions, so an arm can be
#: narrower than the frame, and a variable, so an arm can reach one.
CASED_BASE = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'generator': {}},
    'parameters': {'p_max': {'dims': ['generator']}, 'load': {'dims': ['snapshot']}},
    'variables': {'p': {'dims': ['snapshot', 'generator']}},
}

#: The one region of a quantity whose `otherwise` carries everything else.
OPENING = {'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max'}}


def _headroom(entry: dict[str, Any]) -> dict[str, Any]:
    """`CASED_BASE` with *entry* as its one named expression, `headroom`."""
    return {**copy.deepcopy(CASED_BASE), 'expressions': {'headroom': entry}}


def _cased(cases: dict[str, Any] | None = None, **entry: Any) -> dict[str, Any]:
    """`_headroom` over a cased entry: `OPENING` or *cases*, an `otherwise:` of 0, and *entry* on top."""
    return _headroom(
        {
            'dims': ['snapshot', 'generator'],
            'cases': OPENING if cases is None else cases,
            'otherwise': 0,
            **entry,
        }
    )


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
def test_a_loaded_spec_cannot_be_written_to(write):
    """A spec edited after load would write out a file its program was never lowered from."""
    spec = to_spec(_PROBED)
    before = spec.to_yaml()
    with pytest.raises((ValidationError, TypeError, AttributeError)):
        write(spec)
    assert spec.to_yaml() == before, 'the spec still reads as it loaded'


class TestExpressionCases:
    """`cases:` on a named expression — the entry, and the shape it must have."""

    def test_it_round_trips(self):
        """The mapping form goes back out as it came in, `otherwise:` and all."""
        spec = to_spec(_cased(description='what is spare'))
        assert to_spec(spec.to_dict()).to_yaml() == spec.to_yaml()

    def test_two_cases_may_not_claim_one_coordinate(self):
        """Proved before any data is attached, so the arms are read apart rather than in order."""
        cases = {
            'gas': {'when': "generator == 'gas'", 'expression': 'p_max'},
            'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max * 2'},
        }
        with pytest.raises(SchemaError, match="cases 'gas' and 'opening' both claim the value where"):
            to_spec(_cased(cases))

    def test_cases_spelled_apart_load(self):
        """The same three regions, with the second narrowed by the negation of the first."""
        cases = {
            'gas': {'when': "generator == 'gas'", 'expression': 'p_max'},
            'opening': {'when': "generator != 'gas' and position(snapshot) == 0", 'expression': 'p_max * 2'},
        }
        assert list(to_spec(_cased(cases)).expressions['headroom'].cases) == ['gas', 'opening'], (
            'both cases load, in the order the file wrote them'
        )

    def test_the_frame_must_name_declared_dimensions(self):
        with pytest.raises(SchemaError, match="references undeclared dimension 'region'"):
            to_spec(_cased(dims=['snapshot', 'region']))

    def test_a_fault_in_an_arm_names_the_entry_and_is_reported_once(self):
        """The entry is resolved once, and the fault is in one place."""
        model = _cased({'opening': {'when': 'position(snapshot) == 0', 'expression': 'nope'}})
        model['constraints'] = {
            name: {'dims': ['snapshot', 'generator'], 'expression': f'p <= headroom + {n}'}
            for n, name in enumerate(('cap', 'floor'))
        }
        message = _refusal(model)
        assert message.count("'nope' not found") == 1, 'two constraints read it; the fault is reported once'
        assert "Named expression 'headroom', case 'opening'" in message
        for name in ('cap', 'floor'):
            assert f"Constraint '{name}': named expression 'headroom' does not load" in message, (
                'a use site names the entry it could not read, and does not repeat its fault'
            )


class TestANumberIsAnExpression:
    """`expression: 0` is a constant, and YAML reads it as an int rather than a string."""

    def test_it_survives_the_round_trip_as_the_string_it_became(self):
        model = _spec(**{'expressions.always': {'expression': 1.5}})
        assert to_spec(model.to_dict()).expressions['always'].expression == '1.5'


class TestAnEntryIsNamed:
    """An entry's key must be a name the expression grammar could write."""

    SECTIONS = (
        'dimensions',
        'parameters',
        'variables',
        'expressions',
        'macros',
        'constraints',
        'piecewise',
        'sos',
    )

    ENTRIES: ClassVar[dict[str, Any]] = {
        'dimensions': {'dtype': 'str'},
        'parameters': {'dims': ['g']},
        'variables': {'dims': ['g']},
        'expressions': {'expression': 'c'},
        'macros': {'args': ['x'], 'template': 'x * 2'},
        'constraints': {'dims': ['g'], 'expression': 'p <= c'},
        'piecewise': {'along': 'g', 'dims': [], 'links': {'p': ['p', 'c'], 'q': ['q', 'c']}, 'method': 'convex'},
        'sos': {'variable': 'p', 'along': 'g', 'type': 1},
    }

    def _named(self, section: str, name: str) -> dict[str, Any]:
        model = copy.deepcopy(SMALL_MODEL)
        model.setdefault(section, {})[name] = self.ENTRIES[section]
        return model

    @pytest.mark.parametrize('name', ['and', 'OR', 'Not', 'true', 'False'])
    @pytest.mark.parametrize('section', SECTIONS)
    def test_a_word_of_the_language_is_no_name(self, section: str, name: str):
        """An entry named `true` or `false` loaded, and a read of it was the literal (#1054)."""
        message = _refusal(self._named(section, name))
        assert f'{section}: {name!r} is not a name.' in message, 'the section and the name the file wrote'
        assert 'It may not be one of AND, OR, NOT, True and False' in message, 'and the rule the name breaks'


@pytest.mark.parametrize(
    'patch',
    [
        pytest.param({'constraints.balance.expression': ' + '.join(['p'] * 400) + ' >= load'}, id='a-constraint'),
        pytest.param({'objective.expression': ' + '.join(['sum(p)'] * 400)}, id='the-objective'),
        pytest.param({'variables.p.where': ' AND '.join(['p_max > 0'] * 400)}, id='a-where-string'),
    ],
)
def test_an_expression_too_deep_to_walk_fails_as_a_language_error(patch):
    """`to_spec` documents `Raises: LanguageError`, and these raised `RecursionError` — the interpreter's stack, not the language's refusal."""
    with pytest.raises(LanguageError, match='past the 100 levels'):
        to_spec(varied(DISPATCH_MODEL, **patch))


def _chain(n: int, *, deepest_first: bool) -> dict[str, str]:
    """*n* named expressions, each reading the one before; the body of `e{n-1}` resolves `2n - 1` deep with every entry written in."""
    entries = {'e0': 'load'} | {f'e{i}': f'e{i - 1} + 1' for i in range(1, n)}
    return dict(reversed(list(entries.items()))) if deepest_first else entries


@pytest.mark.parametrize('deepest_first', [True, False], ids=['declared-deepest-first', 'declared-deepest-last'])
def test_a_chain_of_named_expressions_is_held_to_the_resolved_depth_and_costs_no_stack(deepest_first):
    """A chain of entries recursed once per entry, so a long one raised `RecursionError`, or the parser's refusal about a tree that was not deep."""
    chain = _chain(150, deepest_first=deepest_first)
    constraint = {'dims': ['snapshot'], 'expression': 'sum(p, over=generator) <= e149'}
    spec = to_spec(varied(DISPATCH_MODEL, expressions=chain, **{'constraints.c': constraint}))
    to_markdown(spec.program and spec)

    with pytest.raises(LanguageError, match='nests 301 levels deep, with its named expressions written in') as caught:
        to_spec(varied(DISPATCH_MODEL, expressions=_chain(151, deepest_first=deepest_first)))
    assert 'the limit is 300' in str(caught.value)
    assert "Named expression 'e150'" in str(caught.value), 'refused at the first entry past the depth, by name'

    with pytest.raises(LanguageError, match='the limit is 300'):
        to_spec(varied(DISPATCH_MODEL, expressions=_chain(400, deepest_first=deepest_first)))


def test_each_entry_is_resolved_once_however_many_readers(monkeypatch):
    """Loading, lowering and typesetting a model resolve each expression and where string once (#401)."""
    from mathspec import _lowering as lowering
    from mathspec import _resolution as resolution

    seen: list[tuple[str, str]] = []

    def recorded(door):
        def record(*args, **kwargs):
            seen.append((door.__name__, args[2]))
            return door(*args, **kwargs)

        return record

    doors = (resolution.resolve_expression, resolution.resolve_constraint_text, resolution.resolve_condition_text)
    for module in (lowering, resolution):
        for door in doors:
            monkeypatch.setattr(module, door.__name__, recorded(door))

    spec = to_spec(
        varied(
            DISPATCH_MODEL,
            **{
                'variables.p.where': 'p_max > 0',
                'expressions.headroom': {
                    'dims': ['snapshot', 'generator'],
                    'cases': {'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max'}},
                    'otherwise': 'p_max - p',
                },
                'constraints.spare': {'dims': ['snapshot', 'generator'], 'expression': 'p <= headroom'},
                'dimensions.bp': {'dtype': 'int', 'ordered': True},
                'parameters.bp_x': {'dims': ['generator', 'bp']},
                'parameters.bp_y': {'dims': ['generator', 'bp']},
                'variables.op_cost': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0}},
                'piecewise.curve': {
                    'along': 'bp',
                    'dims': ['snapshot', 'generator'],
                    'links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y']},
                },
            },
        )
    )
    _ = spec.program
    to_markdown(spec)

    assert sorted(seen) == [
        ('resolve_condition_text', "Assumption 'curve_complete'"),
        ('resolve_condition_text', "Assumption 'curve_complete', where"),
        ('resolve_condition_text', "Constraint 'balance'"),
        ('resolve_condition_text', "Constraint 'spare'"),
        ('resolve_condition_text', "Named expression 'headroom', case 'opening'"),
        ('resolve_condition_text', "Variable 'op_cost'"),
        ('resolve_condition_text', "Variable 'p'"),
        ('resolve_condition_text', "piecewise 'curve' where"),
        ('resolve_constraint_text', "Constraint 'balance'"),
        ('resolve_constraint_text', "Constraint 'spare'"),
        ('resolve_expression', "Named expression 'headroom', case 'opening'"),
        ('resolve_expression', "Named expression 'headroom', otherwise"),
        ('resolve_expression', 'The objective'),
        ('resolve_expression', "Variable 'p' bounds.upper"),
        ('resolve_expression', "piecewise 'curve' link 'op_cost'"),
        ('resolve_expression', "piecewise 'curve' link 'p'"),
    ], 'every expression and condition position once, under the context validation reads it in, and nothing after'


@pytest.mark.parametrize(
    'constraints',
    [
        pytest.param({}, id='an-entry-nothing-reads'),
        pytest.param({'c': {'dims': ['g'], 'expression': 'p <= bad'}}, id='an-entry-a-constraint-reads'),
    ],
)
def test_a_plain_entry_that_breaks_a_dim_rule_is_refused_at_load_under_its_own_name(constraints):
    """An entry nothing read loaded and failed only when printed, and one a constraint read was refused under the constraint's name."""
    model = varied(SMALL_MODEL, expressions={'bad': {'expression': 'sum(k, over=g)'}}, constraints=constraints)
    with pytest.raises(DimensionError, match=r"(?m)^Named expression 'bad': sum\(over=g\)"):
        to_spec(model)


def test_a_parameter_named_inf_is_a_bound():
    """`inf` is an ordinary name, so a declared parameter `inf` bounds a variable (#863)."""
    spec = to_spec(varied(SMALL_MODEL, **{'parameters.inf': {'dims': ['g']}, 'variables.p.bounds': {'upper': 'inf'}}))
    assert spec.program.variables['p'].upper is not None, 'the bound reads the parameter'


#: A parameter over the pairs of `g` and `h` that a dimension with members lists, with a fill.
_MASKED = {
    'dimensions.pair': {'over': ['g', 'h'], 'missing': 'absent'},
    'parameters.w': {'dims': ['g', 'h'], 'where': 'pair[g, h]', 'missing': 1},
}


def test_a_masked_parameter_is_not_read_as_its_fill_outside_the_mask():
    """Outside its mask a parameter is absent, so a comparison on it is false there, whatever `missing:` says."""
    cases = {
        'low': {'when': 'NOT cost > -1', 'expression': 1},
        'high': {'when': 'NOT cost < 1', 'expression': 2},
    }
    patch = {
        'parameters.cost': {'dims': ['g', 'h'], 'missing': 0},
        'expressions.level': {'dims': ['g', 'h'], 'cases': cases, 'otherwise': 0},
    }
    assert _spec(**patch).program.expressions['level'] is not None, 'unmasked, a missing row reads 0 and no case holds'
    masked = {**patch, **_MASKED, 'parameters.cost': {**patch['parameters.cost'], 'where': 'pair[g, h]'}}
    assert "cases 'high' and 'low' both claim the value where cost has no row" in _refusal(**masked)


@pytest.mark.parametrize('fmt', FORMATS)
def test_the_legend_says_where_a_parameter_has_coordinates(fmt: FormatName):
    """The mask decides which rows of the data count, so a reader of the legend sees it beside the dims."""
    spec = _spec(**_MASKED, **{'variables.q.bounds': {'upper': 'w'}})
    row = next(line for line in typeset(spec, fmt).splitlines() if 'only where' in line)
    assert 'cal(A)' in row or 'mathcal{A}' in row, 'the legend row names the set of pairs the mask reads'
    assert row.index('only where') < row.index('where the data has no row'), 'the mask comes before the fill'


#: `c` reads a missing row by the label the mapping `h` gives its `g`.
_BY = {'by': 'g[h]', 'fill': {'north': 0, 'south': -1}, 'otherwise': 1}

#: The labels of `h`, which a `fill:` is checked against.
_LABELS = {'dimensions.h.one_of': ['north', 'south']}


_NOT_ABOVE_NOR_BELOW = {
    'expressions.level': {
        'dims': ['g'],
        'cases': {'low': {'when': 'NOT c > -1', 'expression': 1}, 'high': {'when': 'NOT c < 1', 'expression': 2}},
        'otherwise': 0,
    }
}


@pytest.mark.parametrize(
    'missing',
    [
        pytest.param(_BY, id='a-value-per-label'),
        pytest.param({'by': 'g[h]', 'fill': {'north': 2}, 'otherwise': 1}, id='a-value-at-a-label-and-otherwise'),
        pytest.param({'by': 'g[h]', 'fill': {'north': 2}}, id='refused-otherwise'),
    ],
)
def test_cases_apart_under_every_reading_of_a_missing_row_load(missing):
    """A missing row of a `missing: {by: ...}` parameter reads as each of its readings, not as no row."""
    _spec(**_LABELS, **_NOT_ABOVE_NOR_BELOW, **{'parameters.c.missing': missing})


_UP = {
    'dimensions': {'kind': {'one_of': ['x', 'y']}, 'tech': {}},
    'mappings': {'tech': {'kind': {'dim': 'kind'}, 'parent': {'dim': 'tech'}}},
    'variables': {'p': {'dims': ['tech']}},
    'constraints': {'c': {'dims': ['tech'], 'expression': 'p >= e'}},
}


def _up(fill: dict[str, Any], otherwise: Any, a: str, b: str) -> dict[str, Any]:
    """`_UP` with `cap` read per label of `tech[kind]`, and cases `a` and `b` over `tech`."""
    cases = {'a': {'when': a, 'expression': 1}, 'b': {'when': b, 'expression': 2}}
    return varied(
        _UP,
        **{
            'parameters.cap': {
                'dims': ['tech'],
                'missing': {'by': 'tech[kind]', 'fill': fill, 'otherwise': otherwise},
            },
            'expressions.e': {'dims': ['tech'], 'cases': cases, 'otherwise': 0},
        },
    )


@pytest.mark.parametrize(
    ('a', 'b'),
    [
        pytest.param(
            'at(not cap and cap == 0, by=tech[parent])', 'at(not cap and cap == 1, by=tech[parent])', id='one-parent'
        ),
        pytest.param(
            'at(not cap, by=tech[parent]) and at(cap == 0, by=tech[parent])',
            'at(not cap, by=tech[parent]) and at(cap == 1, by=tech[parent])',
            id='one-parent-read-twice',
        ),
    ],
)
def test_cases_apart_at_one_other_coordinate_load(a, b):
    """Two reads through the same rows reach one coordinate, which has one label and so one reading."""
    to_spec(_up({'x': 0}, 1, a, b))


def test_cases_apart_under_readings_of_several_parameters_load():
    """A missing row of each parameter reads as each of its readings, which adds to the regions and does not multiply."""
    by = 'gen[carrier]'
    parameters = {
        'p_nom_max': {'by': by, 'fill': {'solar': 100, 'wind': 200, 'gas': 'absent'}, 'otherwise': 0},
        'p_nom_min': {'by': by, 'fill': {'solar': 0, 'wind': 0}, 'otherwise': 'absent'},
        'cost': {'by': by, 'fill': {'solar': 0, 'wind': 0, 'gas': 50}},
    }
    cases = {
        'a': {'when': 'p_nom_max > 0 and p_nom_max < 1000 and p_nom_min > 0 and cost < 10', 'expression': 1},
        'b': {'when': 'p_nom_max > 0 and p_nom_min > 0 and p_nom_min < 5 and cost >= 10', 'expression': 2},
    }
    to_spec(
        {
            'dimensions': {'carrier': {'one_of': ['solar', 'wind', 'gas', 'hydro']}, 'gen': {}},
            'mappings': {'gen': {'carrier': {'dim': 'carrier'}}},
            'parameters': {name: {'dims': ['gen'], 'missing': missing} for name, missing in parameters.items()},
            'expressions': {'e': {'dims': ['gen'], 'cases': cases, 'otherwise': 0}},
        }
    )


@pytest.mark.parametrize(
    ('fill', 'otherwise'),
    [pytest.param({'x': 0}, 1, id='per-label'), pytest.param(None, 0, id='plain')],
)
def test_cases_over_the_budget_without_the_readings_get_the_plain_message(fill, otherwise):
    """Where the pair is over the budget with one cell per missing row, the readings are not why, and go unnamed."""
    names = ['q0', 'q1', 'q2', 'q3']
    when = ' and '.join(f'{n} != {v}' for n in names for v in range(5))
    cases = {
        'a': {'when': f'{when} and cap > 0.5', 'expression': 1},
        'b': {'when': f'{when} and cap < 0.5', 'expression': 2},
    }
    missing = otherwise if fill is None else {'by': 'tech[kind]', 'fill': fill, 'otherwise': otherwise}
    message = _refusal(
        _UP,
        **{
            'parameters': {**{n: {'dims': ['tech']} for n in names}, 'cap': {'dims': ['tech'], 'missing': missing}},
            'expressions.e': {'dims': ['tech'], 'cases': cases, 'otherwise': 0},
        },
    )
    assert f'exceeds the budget of {CELL_BUDGET}. Split this into fewer, wider cases' in message, 'the plain message'


def test_a_budget_message_names_a_parameter_read_at_two_coordinates_once():
    """The message named `cap` and `cap through tech[parent]`, a parameter twice and in the form of a path."""
    labels = [f'l{i}' for i in range(8)]
    unequal = ' and '.join(f'cap != {i}.5' for i in range(12))
    a = f'at({unequal}, by=tech[parent]) and {unequal} and q > 0'
    b = f'at({unequal} and cap > 100, by=tech[parent]) and {unequal} and cap > 100 and q < 0'
    spec = varied(
        _up({label: i for i, label in enumerate(labels[:-1])}, 7, a, b),
        **{'dimensions.kind.one_of': labels, 'parameters.q': {'dims': ['tech']}},
    )
    message = _refusal(spec)
    assert "because a missing row of 'cap' reads as one of several values" in message


def test_cases_that_an_absent_reading_lets_both_claim_are_refused():
    """A label read as `absent` leaves the row with no value, which satisfies both `NOT` cases."""
    missing = {'by': 'g[h]', 'fill': {'north': 0, 'south': 'absent'}, 'otherwise': 1}
    message = _refusal(**_LABELS, **_NOT_ABOVE_NOR_BELOW, **{'parameters.c.missing': missing})
    assert "cases 'high' and 'low' both claim the value where c has no row" in message


@pytest.mark.parametrize(
    ('declared', 'read'),
    [
        pytest.param({'dim': 'h'}, 'refused', id='left-out-is-refused'),
        pytest.param({'dim': 'h', 'missing': 'refused'}, 'refused', id='refused'),
        pytest.param({'dim': 'h', 'missing': 'absent'}, 'absent', id='absent'),
    ],
)
def test_a_mapping_says_whether_every_label_of_its_subject_needs_a_label(declared, read):
    """Each mapping carries its own `missing:`, so one mapping of a dimension may give no label where another must."""
    table = to_spec(varied(SMALL_MODEL, **{'mappings.g.second': declared})).program.dimension_tables['g']
    assert table.missing_at(['second']) == read
    assert table.missing_at(['h']) == 'refused', 'the reading of one mapping leaves the other as declared'
    assert table.partial == (('second',) if read == 'absent' else ()), (
        'the dimension table lists the mappings that may give none'
    )


@pytest.mark.parametrize(
    ('declared', 'read'),
    [
        pytest.param({'over': ['g', 'h']}, 'absent', id='left-out-is-absent'),
        pytest.param({'over': ['g', 'h'], 'missing': 'absent'}, 'absent', id='absent'),
        pytest.param({'over': ['g', 'h'], 'missing': 'refused'}, 'refused', id='refused'),
    ],
)
def test_a_dimension_with_members_says_whether_every_combination_is_listed(declared, read):
    """The view keyed by the members carries the `missing:` of the dimension, and the view keyed by it has every row."""
    table = to_spec(varied(SMALL_MODEL, **{'dimensions.pair': declared})).program.dimension_tables['pair']
    assert table.flat is not None and table.flat.missing == read
    assert table.missing == 'refused', 'a label of the dimension is a row of its own table'


@pytest.mark.parametrize(
    'section',
    [
        pytest.param(
            {'constraints.cap': {'dims': ['g'], 'where': 'c > 0', 'expression': 'p / c <= 1'}}, id='above-zero'
        ),
        pytest.param({'constraints.cap': {'dims': ['g'], 'where': 'c', 'expression': 'p / c <= 1'}}, id='has-a-row'),
        pytest.param(
            {'constraints.cap': {'dims': ['g'], 'where': 'c != 0', 'expression': 'p / c <= 1'}}, id='not-zero'
        ),
        pytest.param(
            {'constraints.cap': {'dims': ['g'], 'where': 'flag AND c < -1', 'expression': 'p / c <= 1'}},
            id='in-a-conjunction',
        ),
        pytest.param(
            {
                'conditions.priced': 'c > 0',
                'constraints.cap': {'dims': ['g'], 'where': 'priced', 'expression': 'p / c <= 1'},
            },
            id='a-named-condition',
        ),
        pytest.param(
            {
                'expressions.e': {
                    'dims': ['g'],
                    'cases': {'on': {'when': 'c > 0', 'expression': '1 / c'}},
                    'otherwise': '0',
                }
            },
            id='a-case',
        ),
        pytest.param(
            {
                'expressions.e': {
                    'dims': ['g'],
                    'cases': {'on': {'when': 'c > 0', 'expression': 'c'}},
                    'otherwise': '1',
                },
                'constraints.cap': {'dims': ['g'], 'expression': 'p / e <= 1'},
            },
            id='a-case-in-the-divisor',
        ),
        pytest.param(
            {
                'variables.y': {'dims': ['g'], 'where': 'c > 0'},
                'constraints.cap': {'dims': [], 'expression': 'sum(y / c, over=g) <= 1'},
            },
            id='a-masked-numerator',
        ),
        pytest.param(
            {
                'variables.y': {'dims': ['g'], 'where': 'c > 0'},
                'constraints.cap': {'dims': [], 'expression': 'sum(k / c * y, over=g) <= 1'},
            },
            id='a-masked-factor',
        ),
    ],
)
def test_a_divisor_guarded_against_a_missing_row_loads(section):
    """A missing row of a `missing: 0` divisor was refused even where a `where:`, a case or a mask left it out."""
    assert to_spec(varied(SMALL_MODEL, **{'parameters.c.missing': 0, **section})) is not None


#: One dimension every construct below reads the order of, and a breakpoint
#: dimension for the two formulations; neither declares its order.
UNORDERED: dict[str, Any] = {
    'dimensions': {'t': {'dtype': 'int'}, 'bp': {'dtype': 'int'}},
    'parameters': {
        'on': {'dims': ['t'], 'dtype': 'bool'},
        'bp_x': {'dims': ['bp']},
        'bp_y': {'dims': ['bp']},
    },
    'variables': {
        'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 1}},
        'y': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 1}},
        'z': {'dims': ['bp'], 'bounds': {'lower': 0, 'upper': 1}},
    },
}

_READS_ORDER = [
    pytest.param(
        {'constraints.c': {'dims': ['t'], 'expression': 'x <= shift(x, along=t, offset=1, edge=0)'}},
        't',
        id='shift',
    ),
    pytest.param(
        {'constraints.c': {'dims': ['t'], 'expression': 'x <= sum_back(y, along=t, window=2)'}},
        't',
        id='sum_back',
    ),
    pytest.param(
        {'constraints.c': {'dims': ['t'], 'where': 'shift(on, along=t, offset=1)', 'expression': 'x <= 0'}},
        't',
        id='a-where-shift',
    ),
    pytest.param(
        {'constraints.c': {'dims': ['t'], 'where': 'position(t) == 0', 'expression': 'x <= 0'}},
        't',
        id='position',
    ),
    pytest.param({'conditions.first': 'position(t) == 0'}, 't', id='a-mask-condition'),
    pytest.param(
        {
            'conditions.lit': 'on',
            'constraints.c': {'dims': ['t'], 'where': 'shift(lit, along=t, offset=1)', 'expression': 'x <= 0'},
        },
        't',
        id='a-shifted-mask',
    ),
    pytest.param(
        {'piecewise.curve': {'along': 'bp', 'dims': ['t'], 'links': {'x': ['x', 'bp_x'], 'y': ['y', 'bp_y']}}},
        'bp',
        id='a-piecewise-curve',
    ),
    pytest.param({'sos.s': {'variable': 'z', 'along': 'bp', 'type': 2}}, 'bp', id='a-type-2-set'),
]


#: `t` and `bp` as aliases, so their order is that of the dimension each aliases.
_ALIASED_ORDER = {'t': 'time', 'bp': 'point'}


@pytest.mark.parametrize('aliased', [pytest.param(False, id='declared'), pytest.param(True, id='an-alias')])
@pytest.mark.parametrize(('patch', 'dimension'), _READS_ORDER)
def test_a_construct_that_reads_order_along_an_unordered_dimension_is_refused(patch, dimension, aliased):
    """The order an unordered dimension has is the data's row order, which is not part of the model."""
    aliases = {alias: {'alias': target} for alias, target in _ALIASED_ORDER.items()}
    targets = {target: {'dtype': 'int'} for target in _ALIASED_ORDER.values()}
    model = varied(UNORDERED, dimensions={**aliases, **targets}) if aliased else UNORDERED
    owner = _ALIASED_ORDER[dimension] if aliased else dimension
    named = f"'{dimension}', an alias of '{owner}'" if aliased else f"'{dimension}'"
    message = _refusal(model, **patch)
    assert f'reads the order of {named}, which is not declared ordered' in message, message
    assert f"'{owner}: {{ordered: true}}' under dimensions:" in message, 'the refusal names the rewrite'


def test_the_canonical_form_writes_no_default():
    """Two files that differ only in a default they write out state one spec, so they write one canonical text."""
    spelled = {
        'dimensions': {'g': {'dtype': 'str', 'ordered': False}},
        'variables': {'p': {'dims': ['g'], 'domain': 'continuous'}},
    }
    left_out = {'dimensions': {'g': {}}, 'variables': {'p': {'dims': ['g']}}}
    assert to_spec(spelled).to_yaml(canonical=True) == to_spec(left_out).to_yaml(canonical=True), (
        'every default is left out of the canonical form'
    )
    assert (
        to_spec(left_out).to_yaml(canonical=True) == 'version: 0\ndimensions:\n  g: {}\nvariables:\n  p: {dims: [g]}\n'
    ), 'an entry that sets no field still declares it, and the version is written'


#: The shift a divisor below is 0 at the edge of, wherever it stands in the divisor.
EDGE_ZERO = 'shift(c, along=g, offset=1, edge=0)'


@pytest.mark.parametrize(
    ('divisor', 'patch'),
    [
        pytest.param(EDGE_ZERO, {}, id='the-shift'),
        pytest.param('shift(c, along=g, offset=-1, edge=0)', {}, id='a-shift-ahead'),
        pytest.param(f'2 * {EDGE_ZERO}', {}, id='a-factor'),
        pytest.param(f'-{EDGE_ZERO}', {}, id='negated'),
        pytest.param(f'{EDGE_ZERO} / 2', {}, id='a-numerator'),
        pytest.param(f'{EDGE_ZERO} ** 2', {}, id='a-base'),
        pytest.param(f'sum({EDGE_ZERO}, over=g)', {}, id='summed'),
        pytest.param(f'shift({EDGE_ZERO}, along=g, offset=1, edge=1)', {}, id='shifted-again'),
        pytest.param(f'{EDGE_ZERO} + {EDGE_ZERO}', {}, id='every-addend'),
        pytest.param('e', {'expressions.e': EDGE_ZERO}, id='a-named-expression'),
        pytest.param(
            'e',
            {
                'expressions.e': {
                    'dims': ['g'],
                    'cases': {'on': {'when': 'flag', 'expression': EDGE_ZERO}},
                    'otherwise': '1',
                }
            },
            id='a-case',
        ),
        pytest.param(
            'at(shift(d, along=h, offset=1, edge=0), by=g[h])', {'parameters.d': {'dims': ['h']}}, id='a-lookup'
        ),
    ],
)
def test_a_divisor_a_shift_fills_with_zero_is_refused(divisor, patch):
    """`shift(c, edge=0)` loaded as a divisor, so the row at the edge divided by the 0 that `edge=0` stands for."""
    message = _refusal(**patch, **{'constraints.cap': {'dims': ['g'], 'expression': f'p / ({divisor}) <= 1'}})
    vacates = (
        'the divisor is 0 where shift(along=g, edge=0) vacates',
        'the divisor is 0 where shift(along=h, edge=0) vacates',
    )
    assert any(v in message for v in vacates), message
    assert "Write edge='wrap', or an edge= value other than 0" in message, 'the refusal names the rewrite'


def _cap(expression: str, **patch: Any) -> dict[str, Any]:
    """`SMALL_MODEL` with a parameter `d` over `h` and a constraint `cap` over `g` that states *expression*."""
    return {'parameters.d': {'dims': ['h']}, 'constraints.cap': {'dims': ['g'], 'expression': expression}, **patch}


@pytest.mark.parametrize(
    ('expression', 'fill'),
    [
        pytest.param('p <= at(d, by=g[h], missing=0)', 0.0, id='zero'),
        pytest.param('p <= at(d, by=g[h], missing=2.5)', 2.5, id='another-number-over-data'),
        pytest.param('p <= at(d, by=g[h], missing=-1)', -1.0, id='a-negative-number'),
        pytest.param('p + at(r, by=g[h], missing=0) <= 1', 0.0, id='zero-over-a-variable'),
        pytest.param("p <= at(d, by=g[h], missing='absent')", None, id='absent-says-what-leaving-it-out-says'),
        pytest.param('p <= at(d, by=g[h])', None, id='left-out'),
    ],
)
def test_a_lookup_states_what_stands_where_it_reads_nothing(expression, fill):
    """`at(x, by=…, missing=)` loads, and the lookup it builds carries the fill (#1093)."""
    program = to_spec(varied(SMALL_MODEL, **_cap(expression))).program
    (join,) = (n for n in walk(program.constraints['cap'].lhs, program.constraints['cap'].rhs) if isinstance(n, Join))
    assert join.fill == fill
    assert program.footprint.fills == (frozenset() if fill is None else {'g'}), (
        'the footprint names a filled dimension table'
    )


#: A unit with ports and periods, a set of each pair, a variable over each set, `z` over the whole frame, and a
#: price looked up at the region of each unit.
_TWO_SETS: dict[str, Any] = {
    'dimensions': {
        'unit': {},
        'port': {},
        'period': {},
        'region': {},
        'connection': {'over': ['unit', 'port']},
        'assignment': {'over': ['unit', 'period']},
    },
    'variables': {
        'sent': {'dims': ['connection']},
        'busy': {'dims': ['assignment']},
        'z': {'dims': ['unit', 'port', 'period']},
    },
    'mappings': {'unit': {'region': {'dim': 'region'}}},
    'parameters': {'price': {'dims': ['region']}, 'cost': {'dims': ['connection']}},
}
_SENT = 'at(sent, by=connection[port, unit])'
_BUSY = 'at(busy, by=assignment[period, unit])'


def _exclusive(where: str, expression: str) -> dict[str, Any]:
    return varied(
        _TWO_SETS,
        **{'constraints.exclusive': {'dims': ['unit', 'port', 'period'], 'where': where, 'expression': expression}},
    )


@pytest.mark.parametrize(
    ('where', 'expression', 'fragments'),
    [
        pytest.param(
            'connection[port, unit] OR assignment[period, unit]',
            f'{_SENT} + {_BUSY} <= 1',
            (
                "where: is an OR, and a branch of it does not test 'connection[port, unit]', where "
                'at(sent, by=connection[port, unit]) is absent and the row with it. That branch adds no row there. '
                'Keep those rows at 0 with at(sent, by=connection[port, unit], missing=0), or test '
                "'connection[port, unit]' in every branch.",
                "a branch of it does not test 'assignment[period, unit]'",
            ),
            id='each-branch-tests-one-set-the-other-spread-needs',
        ),
        pytest.param(
            'connection[port, unit] OR assignment[period, unit]',
            f'z + 2 * {_SENT} <= 1',
            ("a branch of it does not test 'connection[port, unit]'",),
            id='one-spread-under-a-product',
        ),
    ],
)
def test_an_or_whose_branch_an_unfilled_spread_cannot_reach_is_refused(where, expression, fragments):
    """`where: A OR B` with an `at` spread onto each set kept only the rows of A AND B, and nothing said so (#1092)."""
    with pytest.raises(LanguageError) as caught:
        to_spec(_exclusive(where, expression))
    for fragment in fragments:
        assert fragment in str(caught.value), str(caught.value)


@pytest.mark.parametrize(
    ('where', 'expression'),
    [
        pytest.param(
            'connection[port, unit] OR assignment[period, unit]',
            'at(sent, by=connection[port, unit], missing=0) + at(busy, by=assignment[period, unit], missing=0) <= 1',
            id='both-filled',
        ),
        pytest.param(
            'connection[port, unit] OR assignment[period, unit]',
            'sum(sent, over=connection, by=connection[port, unit]) '
            '+ sum(busy, over=assignment, by=assignment[period, unit]) <= 1',
            id='both-summed',
        ),
        pytest.param(
            "connection[port, unit] AND assignment[period, unit] OR connection[port, unit] AND unit == 'u1'",
            f'z + {_SENT} <= 1',
            id='every-branch-tests-the-set',
        ),
        pytest.param(
            'connection[port, unit] AND assignment[period, unit]',
            f'{_SENT} + {_BUSY} <= 1',
            id='no-or',
        ),
        pytest.param(
            'connection[port, unit] OR assignment[period, unit]',
            f'z + sum({_SENT}, over=port) <= 1',
            id='a-spread-under-a-sum',
        ),
        pytest.param("unit == 'u1'", f'z + {_SENT} <= 1', id='a-where-that-is-no-or'),
        pytest.param("connection[port, unit] OR unit == 'u1'", f'z + {_SENT} <= 1', id='a-branch-on-a-label'),
        pytest.param(
            "connection[port, unit] AND unit == 'u2' OR unit == 'u1'",
            f'z + {_SENT} <= 1',
            id='a-branch-on-a-label-beside-one-on-the-set',
        ),
        pytest.param(
            'at(cost, by=connection[port, unit]) > 0 OR assignment[period, unit] AND connection[port, unit]',
            f'z + {_SENT} <= 1',
            id='a-branch-on-data',
        ),
        pytest.param(
            'connection[port, unit] OR assignment[period, unit]',
            'z + at(price, by=unit[region]) <= 1',
            id='a-lookup-that-spreads-nothing',
        ),
    ],
)
def test_an_or_every_branch_of_which_has_a_row_loads(where, expression):
    """A branch on labels or data narrows as a plain `where:` does; it was refused as if it tested another set."""
    assert 'exclusive' in to_spec(_exclusive(where, expression)).program.constraints


def test_a_spread_in_a_divisor_is_told_to_test_its_set_not_to_fill():
    """The refusal suggested missing=0, which the divisor rule refuses: each message pointed at the other."""
    with pytest.raises(LanguageError) as caught:
        to_spec(
            _exclusive(
                'connection[port, unit] OR assignment[period, unit]', 'z / at(cost, by=connection[port, unit]) <= 1'
            )
        )
    message = str(caught.value)
    assert "Test 'connection[port, unit]' in every branch." in message, message
    assert 'missing=0' not in message, 'a divisor filled with 0 is refused'


#: A dimension with members and a mapping, and entries over the dimension and over its members.
_PLACED: dict[str, Any] = {
    'dimensions': {
        'generator': {},
        'period': {},
        'zone': {},
        'bus': {},
        'placement': {'over': ['generator', 'period']},
    },
    'mappings': {'placement': {'zone': {'dim': 'zone'}}},
    'parameters': {'price': {'dims': ['zone', 'period']}, 'limit': {'dims': ['zone']}, 'size': {'dims': ['generator']}},
    'variables': {
        'built': {'dims': ['placement']},
        'p': {'dims': ['generator', 'period'], 'where': 'placement[generator, period]'},
        'sold': {'dims': ['generator', 'period', 'zone']},
    },
}


@pytest.mark.parametrize(
    ('refused', 'said', 'rewrite'),
    [
        pytest.param(
            'at(sold, by=placement[zone, period])',
            "is over 'placement' and its member 'generator'",
            'at(sold, by=placement[period, zone, generator])',
            id='a-lookup-at-one-member-of-an-operand-over-both',
        ),
        pytest.param(
            'sum(size, over=generator, by=placement[zone])',
            "the operand is over 'generator' and not over 'period'",
            'sum(at(size, by=placement[generator]), over=placement, by=placement[zone])',
            id='a-sum-of-an-operand-over-one-member-only',
        ),
        pytest.param(
            'sum(price, over=zone, by=placement[generator])',
            "hold the whole key ['generator', 'period']",
            'at(price, by=placement[period, zone])',
            id='a-sum-grouped-by-the-whole-key-of-the-members',
        ),
        pytest.param(
            'sum(sold, over=zone, by=placement[generator, period])',
            "hold the whole key ['generator', 'period']",
            'at(sold, by=placement[generator, period, zone])',
            id='a-sum-grouped-by-every-member',
        ),
        pytest.param(
            'p + at(limit, by=placement[zone])',
            "p is over 'generator' and 'period', the members of 'placement', and at(limit, by=placement[zone]) is "
            "over 'placement'",
            'at(at(limit, by=placement[zone]), by=placement[generator, period])',
            id='a-lookup-that-lands-on-the-dimension-beside-the-members',
        ),
        pytest.param(
            'sum(p + 2 * p, over=placement)',
            "The operand is over 'generator' and 'period', the members of 'placement'",
            'sum(p + (2 * p), over=[generator, period])',
            id='a-sum-over-the-dimension-of-an-operand-over-the-members',
        ),
    ],
)
def test_a_refusal_through_a_dimension_with_members_names_a_rewrite_that_loads(refused, said, rewrite):
    """The rewrite was itself refused, or held `...` where the operand goes."""
    message = _refusal(_PLACED, **{'expressions.e': refused})
    assert said in message
    assert rewrite in message, 'the refusal prints the rewrite with the operand the file wrote'
    assert '...' not in message, 'a rewrite holds no placeholder for an operand'
    assert 'e' in to_spec(varied(_PLACED, **{'expressions.e': rewrite})).program.expressions


# ---------------------------------------------------------------------------
# The degree ceiling, asked of the resolved AST with no data.
# ---------------------------------------------------------------------------


SPEC = spec_of(SMALL_MODEL)


def _ast(text: str):
    return expression_of(text, Namespace(SPEC), 'test')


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
def test_an_affine_expression_passes_everywhere(text):
    check_expression(_ast(text), 'test', ceiling=1)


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
def test_the_affine_ceiling_refuses_and_names_the_rewrite(text, fragment):
    with pytest.raises(LanguageError, match=r'^test: ') as exc:
        check_expression(_ast(text), 'test', ceiling=1)
    assert fragment in str(exc.value)


@pytest.mark.parametrize(
    ('text', 'fragment'),
    [
        pytest.param('p * q * p', 'this product is degree 3', id='a-cubic'),
        pytest.param('(p * q) * (p * q)', 'this product is degree 4', id='a-quartic'),
        pytest.param('sum(p, over=g) * sum(q, over=g)', 'outer product', id='two-reductions'),
        pytest.param('sum(p, over=g, by=g[h]) * sum(q, over=g)', 'outer product', id='a-grouped-sum-is-a-reduction'),
        pytest.param('(p + q) * (p + q)', 'outer product', id='two-sums-of-variables'),
        pytest.param('sum_back(p, along=g, window=1) * (p - q)', 'outer product', id='a-window-against-a-difference'),
    ],
)
def test_degree_two_is_one_term_against_one_term_and_no_higher(text, fragment):
    with pytest.raises(LanguageError) as exc:
        check_expression(_ast(text), 'test', ceiling=2)
    assert fragment in str(exc.value)


@pytest.mark.parametrize(
    ('context', 'opening'),
    [
        pytest.param("Constraint 'k'", r"^Constraint 'k': both factors", id='a-context-prefixes-the-sentence'),
        pytest.param('', r'^both factors', id='an-empty-one-leaves-it-bare'),
    ],
)
def test_the_context_prefixes_the_sentence_and_an_empty_one_leaves_it_bare(context, opening):
    with pytest.raises(LanguageError, match=opening):
        check_binary(_ast('p * q'), context, ceiling=1)


# ---------------------------------------------------------------------------
# The text a refusal prints for an operand resolves to the operand.
# ---------------------------------------------------------------------------


_GOLDEN = Path(__file__).parent / 'typesetting' / 'golden' / 'model.yaml'


@pytest.mark.parametrize('path', [*SPECS, _GOLDEN], ids=lambda p: p.relative_to(EXAMPLES.parent).as_posix())
def test_every_constraint_reads_back_from_its_spelling(path):
    raw = raw_of(path)
    program = to_spec(path).program
    respelled = copy.deepcopy(raw)
    written = []
    for name, entry in raw.get('constraints', {}).items():
        row = program.constraints[name]
        if 'expression' in entry and not isinstance(row.lhs, Cases) and not isinstance(row.rhs, Cases):
            respelled['constraints'][name]['expression'] = f'{spelled(row.lhs)} {row.sense} {spelled(row.rhs)}'
            written.append(name)
    again = to_spec(respelled).program
    for name in written:
        assert again.constraints[name] == program.constraints[name], respelled['constraints'][name]['expression']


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
        pytest.param('shift(p, along=g, offset=2, edge=0)', 'shift(p, along=g, offset=2, edge=0)', id='a-filled-edge'),
        pytest.param('sum_back(p, along=g, window=3)', 'sum_back(p, along=g, window=3)', id='a-window'),
    ],
)
def test_an_operand_is_spelled_as_a_file_writes_it(expression: str, text: str):
    model: dict[str, Any] = varied(SMALL_MODEL, **{'expressions.e': expression})
    assert spelled(to_spec(model).program.expressions['e'].expression) == text


# ---------------------------------------------------------------------------
# One door for every note that is decidable without data.
# ---------------------------------------------------------------------------


#: ``h`` is the target of ``lk`` and nothing else reaches it; ``g`` is an axis.
TARGET_ONLY = varied(
    SMALL_MODEL,
    variables={'p': {'dims': ['g']}},
    objective={'sense': 'minimize', 'expression': 'sum(p * c)'},
)

#: The same with the mapping gone, so nothing reaches ``h`` at all.
UNREACHED = varied(TARGET_ONLY, mappings={})

#: A curve on ``p``, so the program of the file as written carries a piecewise entry and
#: the program of its expansion carries the rows. The objective drives ``p``
#: down unopposed by anything but the curve.
CURVED = varied(
    UNREACHED,
    objective={'sense': 'minimize', 'expression': 'sum(p)'},
    dimensions={'g': {'dtype': 'str'}, 'h': {'dtype': 'str'}, 'bp': {'dtype': 'int', 'ordered': True}},
    parameters={'c': {'dims': ['g']}, 'bp_x': {'dims': ['bp']}, 'bp_y': {'dims': ['bp']}},
    variables={'p': {'dims': ['g']}, 'cost': {'dims': ['g']}},
    piecewise={'curve': {'along': 'bp', 'dims': ['g'], 'links': {'p': ['p', 'bp_x'], 'cost': ['cost', 'bp_y']}}},
)


def test_a_dimension_nothing_reaches_is_named():
    (note,) = advice(UNREACHED)
    assert (note.kind, note.subject) == ('never-an-axis', 'h')
    assert str(note) == (
        "dimension 'h' is never used: nothing is indexed by it, nothing sums into it, and no mapping is declared "
        'under it or names it as its dim:. Remove it, or keep it if the entries that use it are still to be written.'
    )


#: A model with one note of each kind: nothing reaches `h`, and `p` is driven
#: down by the objective with an open lower bound and no constraint on it.
BOTH_KINDS = varied(UNREACHED, **{'objective.expression': 'sum(p)', 'variables.p.bounds': {'lower': None}})


#: A spec whose only note is the third kind: `flow` is a column this file
#: reads and whatever it is layered onto builds. `p` is bounded on both sides
#: and every dimension is indexed, so neither other pass has anything to say.
READS_A_COLUMN = {
    'dimensions': {'g': {'dtype': 'str'}},
    'given': {'variables': {'flow': {'dims': ['g']}}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}}},
    'constraints': {'tie': {'dims': ['g'], 'expression': 'p == flow'}},
}


def test_a_column_read_and_not_built_is_advised():
    (note,) = advice(READS_A_COLUMN)
    assert (note.kind, note.subject) == ('given', 'flow')
    assert 'layered onto provides it' in str(note), 'the note says whose job the column is'
    assert 'merge()' in str(note), 'and names the verb that folds the reading away where a sibling builds it'


def test_every_kind_a_consumer_can_pin_against_is_produced_here():
    kinds = {note.kind for note in (*advice(BOTH_KINDS), *advice(READS_A_COLUMN))}
    assert kinds == set(get_args(AdviceKind)), 'every kind a consumer can pin against is one these fixtures produce'


def _written(model: dict, tmp_path: Path) -> Path:
    """The model as a file on disk — JSON is YAML."""
    path = tmp_path / 'model.yaml'
    path.write_text(json.dumps(model))
    return path


@pytest.mark.parametrize(
    'form',
    [
        pytest.param(_written, id='a-path'),
        pytest.param(lambda model, _: model, id='a-mapping'),
        pytest.param(lambda model, _: to_spec(model), id='a-spec'),
        pytest.param(lambda model, _: to_spec(model).program, id='a-program'),
    ],
)
def test_the_answer_does_not_turn_on_which_state_it_is_asked_of(form, tmp_path):
    """A `Program` was advised of one kind and every other input of two (#210), with no signal that a rule had been skipped."""
    assert [(n.kind, n.subject) for n in advice(form(BOTH_KINDS, tmp_path))] == [
        ('never-an-axis', 'h'),
        ('unbounded', 'p'),
    ], 'one model, one answer, whichever of the four the caller happens to hold'


@pytest.mark.parametrize('example', ['piecewise', 'piecewise_lp', 'piecewise_ragged', 'sos'])
def test_every_shipped_formulation_gets_the_answer_its_expansion_gets(example):
    """The claim of the test above on every model the repository ships with a `piecewise:` or `sos:` entry."""
    raw = varied(raw_of(EXAMPLES / f'{example}.yaml'), constraints={}, **{'objective.sense': 'maximize'})
    assert [(n.kind, n.subject) for n in advice(varied(raw, piecewise={}))] == [('unbounded', 'op_cost')], (
        'without its curve nothing holds op_cost, so the answer below turns on reading the curve'
    )
    spec = to_spec(raw)
    as_written = [(n.kind, n.subject) for n in advice(spec)]
    assert as_written == [(n.kind, n.subject) for n in advice(spec.expand())] == [], (
        'one model, one answer, entry or rows'
    )


# ---------------------------------------------------------------------------
# What `unbounded_notes` may claim with no data.
# ---------------------------------------------------------------------------


MINIMIZED = varied(
    SMALL_MODEL,
    variables={'v': {'dims': ['g']}, 'w': {'dims': ['g']}},
    objective={'sense': 'minimize', 'expression': 'sum(v, over=g)'},
)


def _advice(**patch):
    return unbounded_notes(spec_of(MINIMIZED, **patch).program)


def _notes(**patch) -> list[str]:
    return [str(a) for a in _advice(**patch)]


@pytest.mark.parametrize(
    ('objective', 'side'),
    [
        pytest.param('sum(two * v, over=g)', 'lower', id='a-named-positive-coefficient-keeps-the-sign'),
        pytest.param('sum(neg * v, over=g)', 'upper', id='a-named-negative-coefficient-flips-it'),
        pytest.param('sum(v / two, over=g)', 'lower', id='a-named-divisor-keeps-it'),
    ],
)
def test_a_named_constant_coefficient_carries_its_sign(objective, side):
    """A coefficient written as an ``expressions:`` entry reaches the pass as a ``ExpressionReference`` node over its constant."""
    notes = _notes(
        **{
            'objective.expression': objective,
            'expressions.two': {'expression': '2'},
            'expressions.neg': {'expression': '-3'},
        }
    )
    assert len(notes) == 1, 'one variable is unbounded, so one note'
    assert f'bounds.{side}' in notes[0], 'the note names the side the objective improves toward'


#: One objective per built-in, each driving a free variable through that
#: operator and nothing else. Keyed by name rather than listed, so a fifth
#: built-in arrives with a case of its own.
THROUGH_EACH_OPERATOR = {
    'sum': {'objective.expression': 'sum(v, over=g)'},
    'shift': {'objective.expression': 'sum(shift(v, along=g, offset=1), over=g)'},
    'sum_back': {'objective.expression': 'sum(sum_back(v, along=g, window=2), over=g)'},
    'at': {'variables.u': {'dims': ['h']}, 'objective.expression': 'sum(at(u, by=g[h]), over=g)'},
}

#: `dual` is refused in any objective, and boundedness walks the objective —
#: so its `Dual` leaf never reaches `_walk`, and carries no variable to hand a
#: sign to in any case. Exempt, not a missing case.
REPORTED_ONLY = {'dual'}


@pytest.mark.parametrize('builtin', sorted(BUILTIN_NAMES - REPORTED_ONLY))
def test_every_operator_hands_its_sign_to_its_operand(builtin):
    """`_record_signs` gives all four built-ins one arm, on a claim each of them has to keep."""
    assert builtin in THROUGH_EACH_OPERATOR, (
        f"the built-in '{builtin}' has no case here. Add the objective that drives a free variable "
        f'through it — or, if it does not hand its sign to its operand, split the shape-node arm of `_record_signs`.'
    )
    notes = _notes(**THROUGH_EACH_OPERATOR[builtin])
    assert len(notes) == 1, 'one variable is driven and unopposed, so one note'
    assert 'bounds.lower' in notes[0], 'a minimize objective over a +v term runs down, through the operator too'


def test_every_unopposed_variable_is_named():
    advice = _advice(**{'objective.expression': 'sum(v + w, over=g)'})
    assert [(a.kind, a.subject) for a in advice] == [('unbounded', 'v'), ('unbounded', 'w')], (
        'one piece of advice per variable, in objective order'
    )


def test_the_note_names_the_rewrite():
    (note,) = _notes()
    assert 'Give it a finite bounds.lower, or the constraint that was meant to define it.' in note


# ---------------------------------------------------------------------------
# Whether a horizon may be built in windows, asked before any data is attached.
# ---------------------------------------------------------------------------


FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'every_program_node.yaml'

BASE: dict[str, Any] = {
    'dimensions': {
        'h': {'dtype': 'int', 'ordered': True},
        'u': {'dtype': 'str', 'ordered': True},
        'zone': {'dtype': 'str'},
        'day': {'dtype': 'int'},
    },
    'mappings': {'u': {'zone': {'dim': 'zone'}}, 'h': {'day': {'dim': 'day'}}},
    'parameters': {
        'cost': {'dims': ['u']},
        'budget': {'dims': []},
        'width': {'dims': ['u'], 'dtype': 'int'},
        'cap': {'dims': ['zone']},
    },
    'variables': {'p': {'dims': ['h', 'u'], 'bounds': {'lower': 0}}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}


def _verdict(dimension: str = 'h', **patch: Any):
    return to_spec({**BASE, **patch}).program.separability[dimension]


def _rows(expression: str, *, dims: list[str] | None = None, **fields: Any) -> dict[str, Any]:
    return {'constraints': {'k': {'dims': dims or ['h', 'u'], 'expression': expression, **fields}}}


@pytest.mark.parametrize(
    ('patch', 'fragment'),
    [
        pytest.param(_rows('sum(p, over=h) <= budget', dims=['u']), 'sums over h', id='a-budget-over-the-horizon'),
        pytest.param(_rows("p >= shift(p, along=h, offset=1, edge='wrap')"), 'wraps around h', id='a-cyclic-shift'),
    ],
)
def test_a_model_the_axis_ties_together_names_what_ties_it(patch, fragment):
    verdict = _verdict(**patch)
    assert not verdict.windowable, 'this shape does not survive being cut into windows'
    assert fragment in verdict.coupled["constraint 'k'"], 'the report names the construct, not just the entry'
    assert not verdict.undecided and not verdict.restarts, 'a coupling is not something data or a driver resolves'


def test_resolving_keeps_the_static_reach_and_what_a_mapping_decides():
    verdict = _verdict(
        constraints={
            'fixed': {'dims': ['h', 'u'], 'expression': 'p >= shift(p, along=h, offset=-2, edge=0)'},
            'named': {'dims': ['h', 'u'], 'expression': 'p >= shift(p, along=h, offset=width, edge=0)'},
            'grouped': {
                'dims': ['h', 'u'],
                'expression': 'p >= shift(p, along=h, offset=1, within=h[day], edge=0)',
            },
        }
    ).resolved({'width': -1})
    assert verdict.ahead == 2, 'a folded value never narrows what the model reads on its own'
    assert verdict.undecided == (Reach("constraint 'grouped'", 'h[day]', 'partition'),), (
        'a reach a mapping decides is not a value and stays undecided'
    )
    assert not verdict.windowable, 'so the axis is still not windowable'


def test_resolving_a_name_nothing_waits_on_is_refused():
    with pytest.raises(KeyError, match="'depth' is not a parameter that an undecided reach along 'h' waits on"):
        _verdict(**_rows('p >= shift(p, along=h, offset=width, edge=0)')).resolved({'depth': 0})


def test_a_sum_over_a_lookup_is_a_sum_and_a_lookup_not_a_grouping():
    """A plain `sum` over an `at` lowered to the `Sum` over a `Join` that a grouped sum lowered to."""
    variables = {**BASE['variables'], 'q': {'dims': ['h', 'zone'], 'bounds': {'lower': 0}}}
    rows = _rows('sum(at(q, by=u[zone]), over=u) <= budget', dims=['h'])
    program = to_spec({**BASE, 'variables': variables, **rows}).program
    assert list(program.separability['u'].coupled.values()) == [
        'sums over u (use sum_back(window=n) for a rolling sum)'
    ], 'the sum over u is a plain sum, reported as one'
    assert program.separability['zone'].undecided == (Reach("constraint 'k'", 'u[zone]', 'coordinate'),), (
        'the lookup under it still reads zone at a coordinate the mapping chooses'
    )


def test_a_coupling_names_the_change_that_would_lift_it():
    coupled = _verdict(**_rows('sum(p, over=h) <= budget', dims=['u'])).coupled["constraint 'k'"]
    assert 'sum_back(window=n)' in coupled, 'a horizon total becomes a rolling one'
    wrapped = _verdict(**_rows("p >= shift(p, along=h, offset=1, edge='wrap')")).coupled["constraint 'k'"]
    assert 'position(h) == 0' in wrapped, 'a wrap becomes an opening-state seed'


def test_a_mask_counting_a_position_is_reported_and_not_refused():
    """`position(h) == 0` fires once over a horizon and once per window, and a rolling horizon seeding its opening state means the second."""
    verdict = _verdict(**_rows('p >= 0', where='position(h) == 0'))
    assert verdict.windowable, 'a seed is a modelling intent, not a coupling'
    assert verdict.restarts == {"constraint 'k'": 'counts a position along h'}, 'the report names the entry'


def test_a_grouping_that_sums_the_axis_away_couples_it():
    program = to_spec(
        {
            **BASE,
            'constraints': {'z': {'dims': ['h', 'zone'], 'expression': 'sum(p, over=u, by=u[zone]) <= cap'}},
        }
    ).program
    verdict = program.separability['u']
    assert not verdict.windowable, 'the grouping sums u away, so a window of u is a different sum'
    assert verdict.coupled == {
        "constraint 'z'": 'groups u into zone (window that dimension instead, or cut only at the group edges)'
    }, 'the sum over the join is the grouping, reported once'
    assert not verdict.undecided, 'the join under the sum is not also a lookup waiting on the mapping'


def test_every_declared_axis_has_a_verdict_and_nothing_else_does():
    """The mapping is complete over the program's dimensions, so an axis nothing mentions is trivially windowable rather than missing, and a name that is not an axis is a `KeyError` rather than a verdict nobody should trust."""
    program = to_spec({**BASE, **_rows('p >= 0')}).program
    assert sorted(program.separability) == sorted(program.dimensions), 'every declared axis is answered for'
    assert program.separability['zone'].windowable, 'an axis no construct mentions is trivially windowable'
    with pytest.raises(KeyError):
        program.separability['hh']


@pytest.mark.parametrize('dimension', ['t', 'g', 'zone'])
def test_every_node_a_program_can_carry_is_judged_without_raising(dimension):
    """The fixture the node fence maintains carries every construct, so this is the pass meeting each of them at least once."""
    verdict = to_spec(FIXTURE).program.separability[dimension]
    assert isinstance(verdict.ahead, int), 'a verdict comes back for every axis of the widest model there is'


def test_a_reduction_over_several_axes_couples_every_one_of_them():
    """`sum(p)` with no `over=` collapses every dimension its operand carries, so the verdict for each of them has to say so — a walk that read only the first would call the rest windowable."""
    program = to_spec({**BASE, 'constraints': {'all': {'dims': [], 'expression': 'sum(p) <= budget'}}}).program
    assert not program.separability['h'].windowable, 'the reduction sums h away'
    assert not program.separability['u'].windowable, 'and u, in the same node'


#: A model with a border along `h`, and none along `u`. `built` is a column
#: every window of `h` reads, `cap` is a row one coordinate of `h` holds on its
#: own, `budget` is a row the horizon ties together, and `peak` is a row the
#: horizon does not index at all.
BORDER: dict[str, Any] = {
    'variables': {
        'p': {'dims': ['h', 'u'], 'bounds': {'lower': 0}},
        'built': {'dims': ['u'], 'bounds': {'lower': 0}},
    },
    'constraints': {
        'cap': {'dims': ['h', 'u'], 'expression': 'p <= built'},
        'budget': {'dims': ['u'], 'expression': 'sum(p, over=h) <= built'},
        'peak': {'dims': ['u'], 'expression': 'built <= budget'},
    },
}


def test_the_border_of_a_block_form_is_what_no_one_block_holds():
    """The same walk read as a set."""
    verdict = _verdict(**BORDER)
    assert verdict.linking_rows == ('budget', 'peak'), (
        'a row the axis ties together and a row it does not index, in file order, and no third'
    )
    assert verdict.linking_columns == ('built',), 'the one column every block reads, p being a column per block'
    along_u = _verdict('u', **BORDER)
    assert along_u.linking_rows == (), "cut along u instead, every row is one block's own"
    assert along_u.linking_columns == (), 'and every column is, so that cut needs no border at all'


@pytest.mark.parametrize(
    ('patch', 'label'),
    [
        pytest.param(
            {
                'objective': {'sense': 'minimize', 'expression': "sum(shift(p, along=h, offset=1, edge='wrap'))"},
                **_rows('p >= 0'),
            },
            'the objective',
            id='an-objective-that-wraps-around-the-axis',
        ),
        pytest.param(
            {
                'sos': {'s': {'variable': 'p', 'along': 'h', 'type': 1}},
                'variables': {'p': {'dims': ['h', 'u'], 'bounds': {'lower': 0, 'upper': 10}}},
                **_rows('p >= 0'),
            },
            "set 's'",
            id='a-set-the-axis-runs-through',
        ),
    ],
)
def test_a_coupling_carried_by_an_entry_that_builds_no_row_stays_off_the_border(patch, label):
    """The objective is one row that no cut of the axis divides, and a set names columns that already exist."""
    verdict = _verdict(**patch)
    assert label in verdict.coupled, 'the coupling is reported against the entry that carries it'
    assert verdict.linking_rows == (), 'and the one constraint here is pointwise, so the border holds no row'


# ---------------------------------------------------------------------------
# What the loader must refuse to do to a file before anyone else sees it.
# ---------------------------------------------------------------------------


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


def test_the_harness_reads_a_model_the_way_the_product_does(tmp_path):
    """``raw_of`` read YAML 1.1, so a dimension named ``no`` reached a test's schema as ``False`` while ``to_spec`` saw the string."""
    path = _write(tmp_path, _BOOLISH_DIMS)

    assert raw_of(path) == read_yaml(path), 'a path is read by the same loader the product uses'
    assert list(raw_of(_BOOLISH_DIMS)['dimensions']) == _BOOLISH, 'and so is a YAML string'


def test_duplicate_key_is_an_error_naming_both_lines(tmp_path):
    """PyYAML keeps the last one, discarding an entry the file contains."""
    path = _write(
        tmp_path, MODEL.replace('constraints:\n', 'constraints:\n  balance:\n    dims: []\n    equations: []\n')
    )

    first = MODEL.splitlines().index('  balance:') + 1
    with pytest.raises(SchemaError, match=rf"duplicate key 'balance', first declared on line {first}"):
        to_spec(path)


def test_duplicate_top_level_section_is_an_error(tmp_path):
    path = _write(tmp_path, MODEL + 'parameters:\n  other: {dims: [snapshot]}\n')

    with pytest.raises(SchemaError, match="duplicate key 'parameters'"):
        to_spec(path)


def test_an_empty_file_is_an_empty_model(tmp_path):
    assert read_yaml(_write(tmp_path, '')) == {}, 'no document is an empty mapping rather than None'
    assert read_yaml(_write(tmp_path, '# only a comment\n')) == {}, 'and so is a document of comments alone'


def test_a_complex_key_is_refused_in_our_tree(tmp_path):
    """A `?"""
    path = _write(tmp_path, MODEL + 'expressions:\n  ? [a, b]\n  : p\n')
    with pytest.raises(SchemaError, match='a key is a list or a mapping'):
        to_spec(path)


def test_two_merge_keys_accumulate(tmp_path):
    """`<<:` twice in one mapping merges both — PyYAML's reading, and not a duplicate."""
    path = _write(
        tmp_path,
        'anchors:\n  a: &a {dtype: int}\n  b: &b {description: periods}\n'
        + MODEL.replace('snapshot: {dtype: int}', 'snapshot:\n    <<: *a\n    <<: *b'),
    )
    with pytest.raises(SchemaError, match="unknown key 'anchors'"):
        to_spec(path)


#: One document per rule this module owns, plus the two 1.1 coercions it keeps
#: on purpose — what the two scanners have to agree about.
_EVERY_RULE = (
    _BOOLISH_DIMS
    + 'flags: {a: true, b: false}\n'
    + 'kept: {stamp: 2024-01-01, sexagesimal: 12:30}\n'
    + 'merged:\n  base: &b {dtype: int}\n  use:\n    <<: *b\n    dtype: str\n'
    + 'nested: [{a: 1}, [2, 3], null, 4.5, "quoted"]\n'
)


@pytest.mark.skipif(not hasattr(yaml, 'CSafeLoader'), reason='this PyYAML has no libyaml scanner to compare against')
def test_both_scanners_read_a_file_the_same_way(tmp_path, monkeypatch):
    """The loader takes libyaml's scanner where the install has one, and PyYAML's own otherwise — a difference no model may be able to see."""
    path = _write(tmp_path, _EVERY_RULE)
    with_libyaml = read_yaml(path)
    duplicate = _write(tmp_path, _EVERY_RULE + 'flags: {}\n', name='dup.yaml')
    with pytest.raises(SchemaError) as fast:
        read_yaml(duplicate)

    monkeypatch.delattr(yaml, 'CSafeLoader')
    try:
        importlib.reload(_yaml_module)
        assert _yaml_module._StrictLoader.__mro__[1] is yaml.SafeLoader, 'the fallback base is what this test came for'
        assert _yaml_module.read_yaml(path) == with_libyaml, 'the same document, scalar for scalar'
        with pytest.raises(SchemaError) as slow:
            _yaml_module.read_yaml(duplicate)
        assert str(slow.value) == str(fast.value), 'and the same line for a duplicate key, since both carry marks'
    finally:
        monkeypatch.undo()
        importlib.reload(_yaml_module)

    assert _yaml_module._StrictLoader.__mro__[1] is yaml.CSafeLoader, 'the module is left as the suite found it'
