# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""What `to_spec` refuses with no data attached, and how it says so."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import pytest
from pydantic import ValidationError

from mathspec._exclusivity import CELL_BUDGET
from mathspec._resolution import Namespace
from mathspec._typesetting import FORMATS, to_markdown, typeset, typeset_line
from mathspec._validation import to_spec
from mathspec._yaml import parse_yaml
from mathspec.errors import DimensionError, LanguageError, SchemaError
from mathspec.program import DimensionPosition, Join, MissingBy, walk
from mathspec.spec import DimensionSpec
from tests.fixtures import DISPATCH_MODEL, OPERATOR_PROBES, SMALL_MODEL, varied, where_of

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


_NONLINEAR_ENTRY = {'expressions': {'bad': 'c / sum(p)'}}

#: Two dimensions with members that share `region`, and one whose member `unit` an entry may list beside it.
_TUPLES = {
    'dimensions.region': {},
    'dimensions.plant': {},
    'dimensions.site': {},
    'dimensions.supply': {'over': ['region', 'plant']},
    'dimensions.demand': {'over': ['region', 'site']},
    'dimensions.unit': {},
    'dimensions.port': {},
    'dimensions.connection': {'over': ['unit', 'port']},
}

_PAIRED_REGION = (
    'A dimension with members is opaque, so the {} would pair every demand with every supply, whatever their region.'
)
_OWN_REGION = (
    'If every pair is meant, let supply list its own alias of the shared member: supply_region: {alias: region} and '
    'supply: {over: [plant, supply_region]}.'
)
_SHARED_REGION = (
    f"Variable 'x' lists 'demand' and 'supply' in dims:, which share 'region'. {_PAIRED_REGION.format('entry')} Write "
    'the entry over the members, dims: [plant, region, site], with where: demand[region, site] AND '
    'supply[plant, region]. '
    f'{_OWN_REGION}'
)


class TestValidateExpressions:
    def test_an_unreferenced_nonlinear_entry_loads_and_is_reported(self):
        """A nonlinear entry nothing reads is accepted, printed, and not in the math — the deliberate cost of checking degree where the math reads."""
        model = varied(SMALL_MODEL, expressions={'lcoe': 'c / sum(p)'})
        assert to_spec(model).program.expressions['lcoe'].in_math is False, (
            'the unread nonlinear body loads rather than being refused, and nothing in the math reads it'
        )
        assert 'lcoe' in to_markdown(model), 'and the page prints it, under its own name'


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


class TestDual:
    """`dual(c)`: a primitive legal only in an entry the math never reads, its argument a constraint name resolved against constraints alone."""

    BASE = varied(SMALL_MODEL, **{'constraints.lim': {'dims': ['g'], 'expression': 'p <= c'}})

    def test_a_dual_loads_in_an_expressions_entry(self):
        """The one place it is legal: an ``expressions:`` entry naming a declared constraint, which nothing in the math reads."""
        assert to_spec(varied(self.BASE, expressions={'price': 'dual(lim)'})).expressions['price']


_NO_INEQUALITY_REWRITE = 'Compare it with == or !=, or precompute the comparison as a boolean parameter.'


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
        ('expression', 'dims'),
        [
            pytest.param('sum(p, over=generator) == load', ['snapshot'], id='a-sum'),
            pytest.param('sum(p, over=generator, by=generator[bus]) == load', ['snapshot', 'bus'], id='a-grouped-sum'),
            pytest.param(
                "shift(p, along=snapshot, offset=1, edge='wrap') == load",
                ['snapshot', 'generator'],
                id='a-wrapping-shift',
            ),
            pytest.param('shift(p, along=snapshot, offset=1) == load', ['snapshot', 'generator'], id='a-bare-shift'),
        ],
    )
    def test_declared_dimensions_still_pass(self, expression, dims):
        to_spec(_kwarg_model(expression, dims))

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
        ('labels', 'refusal'),
        [
            pytest.param(('north', 'north'), "lists 'north' twice", id='a-duplicate'),
            pytest.param((), 'lists no label', id='no-label'),
        ],
    )
    def test_a_one_of_built_in_python_is_held_to_the_same_rules(self, labels, refusal):
        """A tuple passed to ``DimensionSpec`` skipped the checks that a YAML list gets, so a duplicate loaded."""
        with pytest.raises(ValidationError, match=refusal):
            DimensionSpec(one_of=labels)

    def test_the_program_carries_one_of_sorted_and_the_dtype_str(self):
        dimension = _spec(**{'dimensions.h': {'one_of': ['south', 'north']}}).program.dimensions['h']
        assert (dimension.dtype, dimension.one_of) == ('str', ('north', 'south')), (
            'the labels sorted by name, and str wherever a dtype is read'
        )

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


class TestVersion:
    """`version:` is refused when unknown, and does nothing else (#67)."""

    @pytest.mark.parametrize('top', [pytest.param({}, id='absent'), pytest.param({'version': 0}, id='zero')])
    def test_absent_and_zero_are_the_unstable_surface(self, top):
        assert _spec(**top).version == 0

    def test_the_version_gates_no_behaviour(self):
        """Two files differing only in a declared supported version build the same model."""
        assert _spec().model_dump(exclude={'version'}) == _spec(version=0).model_dump(exclude={'version'})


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
        ('mask', 'position', 'by'),
        [
            ('position(snapshot) == 0', 0, None),
            ('position(snapshot, within=snapshot[period]) == 0', 0, 'snapshot'),
        ],
        ids=['first', 'first of each period'],
    )
    def test_it_resolves(self, mask: str, position: int, by: str | None):
        resolved = where_of(mask, Namespace(POSITION_SPEC), 'the mask')
        assert resolved is not None
        node = resolved.root
        assert isinstance(node, DimensionPosition)
        assert node.name == 'snapshot'
        assert node.position == position
        assert (node.partition.name if node.partition is not None else None) == by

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

    def test_a_reduction_on_a_side_leaves_the_frame_it_reduced(self):
        spec = _spec(
            constraints={'t': {'dims': [], 'where': 'sum(c, over=g) >= k', 'expression': 'sum(p, over=g) <= k'}}
        )
        assert list(spec.constraints) == ['t'], 'a scalar constraint whose where reduces the frame it lacks loads'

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

    def test_a_read_lands_on_the_dims_it_produces_and_reads_the_table(self):
        """The mask is over the subject of the mapping, and a tool attaches the dimension table as well as the operand."""
        mask = where_of("at(h == 'north', by=g[h])", Namespace(_spec()), 'probe')
        assert mask is not None
        assert sorted(mask.dims) == ['g'], "'h' is read at g[h](g), so g is all the mask is over"
        assert mask.names_read == frozenset({'g'}), 'the dimension table is data a tool attaches, the label is not'

    def test_a_count_over_a_list_reduces_every_dim_in_it_away(self):
        """Over a list, the count is of the combinations of their labels, one number per remaining coordinate."""
        mask = where_of('count(q, over=[h, g]) >= 1', Namespace(_spec()), 'probe')
        assert mask is not None
        assert mask.dims == (), "'q' is read over g and h, and both are counted away"
        assert mask.root.over == ('g', 'h'), 'the dims of the count are sorted, whatever the order written'

    def test_a_count_reduces_the_dim_it_counts_along_away(self):
        """The count is one number per remaining coordinate, so a claim about each group needs no word for the group."""
        mask = where_of('count(q, over=h) >= 2', Namespace(_spec()), 'probe')
        assert mask is not None
        assert sorted(mask.dims) == ['g'], "'q' is read over g and h, and h is counted away"
        assert mask.names_read == frozenset({'q'}), 'a consumer attaches what the counted condition reads'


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

    @pytest.mark.parametrize(
        'dims',
        [
            pytest.param(['pair'], id='an-entry-over-the-dimension'),
            pytest.param(['g', 'h'], id='an-entry-over-the-members'),
        ],
    )
    def test_the_member_a_bare_comparison_is_told_to_read_is_one_the_language_takes(self, dims):
        """A refusal that names a member is holding out a rewrite, so the rewrite has to load."""
        patch = {'dimensions.pair': {'over': ['g', 'h']}}
        message = _refusal(**patch, **{'variables.x': {'dims': dims, 'where': "pair == 'x'"}})
        named = re.search(r'Compare a member: (.+)\.$', message)
        assert named is not None, f'the refusal holds out no comparison to write instead: {message}'
        _spec(**patch, **{'variables.x': {'dims': dims, 'where': named.group(1)}})


class TestAssumptions:
    """What an ``assumptions:`` entry may state, and what the load refuses."""

    @pytest.mark.parametrize(
        'entry',
        [
            pytest.param('c <= k', id='two-parameters'),
            pytest.param('c <= 0.5 * k', id='arithmetic-on-a-side'),
            pytest.param('sum(c, over=g) >= k', id='a-reduction-on-a-side'),
            pytest.param("g[h] == 'north' AND c > 0", id='a-mapping-and-a-connective'),
            pytest.param({'holds': 'c > 0', 'where': 'flag'}, id='a-where-of-its-own'),
            pytest.param({'holds': 'c > 0', 'description': 'costs are positive'}, id='a-description'),
        ],
    )
    def test_an_entry_the_language_admits(self, entry):
        spec = _spec(assumptions={'sound': entry})
        assert set(spec.assumptions) == {'sound'}, 'the entry loads under the name the file wrote'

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

    @pytest.mark.parametrize('probe', OPERATOR_PROBES, ids=[p.stem for p in OPERATOR_PROBES])
    def test_to_dict_reproduces_the_model(self, probe):
        model = to_spec(probe)
        assert to_spec(model.to_dict()) == model

    def test_to_yaml_reproduces_the_model(self):
        model = to_spec(DISPATCH_MODEL)
        assert to_spec(parse_yaml(model.to_yaml())) == model

    def test_an_empty_list_survives_the_round_trip(self):
        """`dims: []` is a scalar entry, not an absence — stripping it would put the variable on every dim it names."""
        model = _spec(**{'variables.p.dims': []})
        assert model.to_dict()['variables']['p']['dims'] == [], 'the empty frame is written out, not dropped'
        assert to_spec(model.to_dict()).variables['p'].dims == (), 'and reads back as the scalar it declares'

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

    def test_a_cased_expression_loads(self):
        entry = to_spec(_cased()).expressions['headroom']
        assert list(entry.cases) == ['opening'], 'the one case, under the name the file gave it'
        assert entry.otherwise == '0'

    def test_it_round_trips(self):
        """The mapping form goes back out as it came in, `otherwise:` and all."""
        spec = to_spec(_cased(description='what is spare'))
        assert to_spec(spec.to_dict()).to_yaml() == spec.to_yaml()

    def test_the_fallback_is_written_as_the_bare_value(self):
        """`otherwise:` carries nothing but its value, so a mapping around it would be ceremony."""
        written = to_spec(_cased()).to_dict()['expressions']['headroom']
        assert written['cases'] == {'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max'}}, (
            'a case goes back out as the mapping it came in as'
        )
        assert written['otherwise'] == '0'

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

    def test_a_pair_that_cannot_be_decided_is_refused_as_an_overlap_is(self):
        """`snapshot` declares no `values:`, so 0 and -1 are one row on a one-member axis."""
        cases = {
            'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max'},
            'closing': {'when': 'position(snapshot) == -1', 'expression': 'p_max * 2'},
        }
        with pytest.raises(SchemaError, match='cannot be told apart before the data arrives'):
            to_spec(_cased(cases))

    def test_the_frame_must_name_declared_dimensions(self):
        with pytest.raises(SchemaError, match="references undeclared dimension 'region'"):
            to_spec(_cased(dims=['snapshot', 'region']))

    def test_an_unknown_name_in_a_case_is_a_load_error(self):
        with pytest.raises(SchemaError, match="case 'opening'"):
            to_spec(_cased({'opening': {'when': 'position(snapshot) == 0', 'expression': 'nonexistent'}}))

    def test_a_case_may_not_compare(self):
        cases = {'opening': {'when': 'position(snapshot) == 0', 'expression': 'p_max >= 0'}}
        with pytest.raises(SchemaError, match='the expression holds a comparison operator'):
            to_spec(_cased(cases))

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

    def test_a_case_may_name_another_expression(self):
        model = _cased({'opening': {'when': 'position(snapshot) == 0', 'expression': 'spare'}})
        model['expressions']['spare'] = 'p_max * 2'
        model['constraints'] = {'cap': {'dims': ['snapshot', 'generator'], 'expression': 'p <= headroom'}}
        to_spec(model)

    def test_a_macro_may_name_one(self):
        model = _cased()
        model['macros'] = {'twice': {'args': ['x'], 'template': 'x * 2'}}
        model['constraints'] = {'cap': {'dims': ['snapshot', 'generator'], 'expression': 'p <= twice(headroom)'}}
        to_spec(model)


class TestANumberIsAnExpression:
    """`expression: 0` is a constant, and YAML reads it as an int rather than a string."""

    def test_a_number_is_read_as_the_expression_it_writes(self):
        assert _spec(**{'expressions.always': {'expression': 1}}).expressions['always'].expression == '1'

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

    @pytest.mark.parametrize(
        'name',
        [
            pytest.param('', id='empty'),
            pytest.param(' ', id='a-space'),
            pytest.param('a b', id='two-words'),
            pytest.param('1x', id='leading-digit'),
            pytest.param('a-b', id='a-hyphen'),
            pytest.param('a.b', id='a-dot'),
            pytest.param(' x', id='a-leading-space'),
            pytest.param('(x)', id='a-name-in-brackets'),
        ],
    )
    @pytest.mark.parametrize('section', SECTIONS)
    def test_a_name_no_expression_could_write_is_refused(self, section: str, name: str):
        with pytest.raises(LanguageError, match='is not a name'):
            to_spec(self._named(section, name))

    @pytest.mark.parametrize('name', ['and', 'OR', 'Not', 'true', 'False'])
    @pytest.mark.parametrize('section', SECTIONS)
    def test_a_word_of_the_language_is_no_name(self, section: str, name: str):
        """An entry named `true` or `false` loaded, and a read of it was the literal (#1054)."""
        message = _refusal(self._named(section, name))
        assert f'{section}: {name!r} is not a name.' in message, 'the section and the name the file wrote'
        assert 'It may not be one of AND, OR, NOT, True and False' in message, 'and the rule the name breaks'

    @pytest.mark.parametrize('name', ['android', 'not_before', 'x_or_y', 'true_flag', 'inflow', 'Inf', 'falsetto'])
    def test_a_name_that_only_contains_a_word_loads(self, name: str):
        assert name in to_spec(self._named('parameters', name)).parameters

    def test_an_ordinary_name_still_loads(self):
        assert 'headroom_2' in _spec(**{'parameters.headroom_2': {'dims': ['g']}}).parameters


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


def test_a_name_may_open_with_an_underscore():
    """`expressions.md` said a name opens with a letter while the schema and the grammar both admitted `_`, so the page refused what the language accepts."""
    spec = to_spec(
        varied(DISPATCH_MODEL, **{'parameters._reserve': {'dims': ['generator']}, 'variables.p.where': '_reserve > 0'})
    )

    assert '_reserve' in spec.parameters, 'a leading underscore is a name, as NAME and the schema both say'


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


@pytest.mark.parametrize(
    'upper',
    [
        pytest.param({}, id='omitted'),
        pytest.param({'upper': None}, id='null'),
    ],
)
def test_an_open_bound_is_null_in_the_file_and_in_the_program(upper):
    """`upper: null` was refused, though every other field a file may leave open takes `null`."""
    spec = to_spec(varied(DISPATCH_MODEL, **{'variables.p.bounds': {'lower': 0, **upper}}))
    assert spec.variables['p'].bounds.upper is None
    assert spec.program.variables['p'].upper is None, 'the program says the side is open rather than infinite'
    assert spec.to_dict()['variables']['p']['bounds'] == {'lower': 0}, 'an open bound is not written back out'


@pytest.mark.parametrize(
    ('written', 'node', 'dims'),
    [
        pytest.param(4, 'Constant', (), id='a-number'),
        pytest.param('c', 'ParameterReference', ('g',), id='a-parameter'),
        pytest.param('at(ch, by=g[h])', 'Join', ('g',), id='a-parameter-looked-up-through-a-mapping'),
        pytest.param('at(cht, by=g[h])', 'Join', ('g', 't'), id='a-lookup-that-keeps-a-dimension-of-the-variable'),
    ],
)
def test_a_bound_is_a_number_a_parameter_or_a_lookup_of_one(written, node, dims):
    """`upper: "at(ch, by=g[h])"` was refused as an expression, so a bound per member had to be precomputed per unit."""
    model = varied(
        SMALL_MODEL,
        **{
            'dimensions.t': {},
            'parameters.ch': {'dims': ['h']},
            'parameters.cht': {'dims': ['h', 't']},
            'variables.p': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': written}},
        },
    )
    upper = to_spec(model).program.variables['p'].upper
    assert type(upper).__name__ == node
    assert upper.dims == dims, 'a bound spans the variable dims it is read over, and no other'


@pytest.mark.parametrize(
    ('dtype', 'written', 'read'),
    [
        pytest.param('float', None, 'refused', id='left-out-is-refused'),
        pytest.param('float', 'absent', 'absent', id='absent'),
        pytest.param('str', 'absent', 'absent', id='absent-on-a-label'),
        pytest.param('float', 1, 1, id='a-number'),
        pytest.param('int', 2, 2, id='an-integer'),
        pytest.param('bool', True, True, id='a-flag'),
    ],
)
def test_a_parameter_says_what_a_missing_row_means(dtype, written, read):
    declared = {'dims': ['g'], 'dtype': dtype} | ({} if written is None else {'missing': written})
    spec = to_spec(varied(SMALL_MODEL, **{'parameters.c': declared}))
    assert spec.program.parameters['c'].missing == read


def test_a_parameter_named_inf_is_a_bound():
    """`inf` is an ordinary name, so a declared parameter `inf` bounds a variable (#863)."""
    spec = to_spec(varied(SMALL_MODEL, **{'parameters.inf': {'dims': ['g']}, 'variables.p.bounds': {'upper': 'inf'}}))
    assert spec.program.variables['p'].upper is not None, 'the bound reads the parameter'


#: A curve under the ragged `where: x_bp`, both values tables declared `missing: 0`.
CURVE_UNDER_WHERE = Path(__file__).parent / 'expand' / 'curve-lp-points' / 'before.yaml'


@pytest.mark.parametrize(
    'patch',
    [
        pytest.param({'parameters.n': {'dims': ['g']}}, id='a-float'),
        pytest.param({'parameters.n': {'dims': ['g'], 'dtype': 'bool'}}, id='a-flag-reads-its-value'),
        pytest.param({'parameters.n': {'dims': ['g'], 'dtype': 'int', 'missing': 0}}, id='an-int-under-a-value'),
        pytest.param({'parameters.n': {'dims': ['g'], 'dtype': 'str', 'missing': 'absent'}}, id='a-label-under-absent'),
        pytest.param({'given.parameters.n': {'dims': ['g'], 'dtype': 'int'}}, id='a-given-int'),
        pytest.param({'parameters.n': {'dims': ['g'], 'dtype': 'int', 'where': 'flag'}}, id='a-masked-int'),
        pytest.param(
            {'parameters.n': {'dims': ['g'], 'dtype': 'int', 'missing': {'by': 'g[h]', 'fill': {'north': 0}}}},
            id='an-int-under-a-value-at-one-label',
        ),
    ],
)
def test_a_bare_parameter_whose_answer_needs_the_data_loads(patch):
    """The declaring file owns a given parameter's `missing:`, so this file cannot decide its rows."""
    spec = to_spec(varied(SMALL_MODEL, **patch, **_LABELS, **{'variables.p.where': 'n'}))
    assert spec.program.variables['p'].where is not None, 'the bare name stays a mask'


#: A parameter over the pairs of `g` and `h` that a dimension with members lists, with a fill.
_MASKED = {
    'dimensions.pair': {'over': ['g', 'h'], 'missing': 'absent'},
    'parameters.w': {'dims': ['g', 'h'], 'where': 'pair[g, h]', 'missing': 1},
}


def test_a_parameter_mask_is_part_of_the_program():
    """A tool reads where a parameter has coordinates off the program, and the file writes the mask back."""
    spec = _spec(**_MASKED)
    assert spec.program.parameters['w'].where is not None, 'the mask reaches the program'
    assert spec.program.parameters['w'].where.names_read == {'pair'}, 'the mask reads the mapping and nothing else'
    assert spec.program.parameters['c'].where is None, 'a parameter with no `where:` has every coordinate'
    assert to_spec(spec.to_yaml()).program == spec.program, 'the mask survives a round trip through YAML'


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


@pytest.mark.parametrize(
    ('written', 'read'),
    [
        pytest.param(_BY, MissingBy('g', 'h', {'north': 0, 'south': -1}, 1), id='a-value-per-label'),
        pytest.param(
            {'by': 'g[h]', 'fill': {'north': 'absent'}},
            MissingBy('g', 'h', {'north': 'absent'}),
            id='otherwise-refused',
        ),
    ],
)
def test_a_parameter_reads_a_missing_row_by_a_mapping(written, read):
    spec = _spec(**_LABELS, **{'parameters.c.missing': written})
    assert spec.program.parameters['c'].missing == read
    assert to_spec(spec.to_yaml()) == spec, 'the mapping form writes back the file it read'


def test_a_parameter_reads_a_missing_row_by_one_of_several_mappings():
    """The column names which label a coordinate reads, so the dimension may have other mappings beside it."""
    spec = _spec(
        **{
            'dimensions.technology': {'dtype': 'str', 'one_of': ['solar', 'wind']},
            'mappings.g.technology': {'dim': 'technology'},
            'parameters.c.missing': {'by': 'g[technology]', 'fill': {'wind': 0}},
        }
    )
    assert spec.program.parameters['c'].missing == MissingBy('g', 'technology', {'wind': 0})
    assert to_spec(spec.to_yaml()) == spec, 'the column survives a round trip through YAML'


@pytest.mark.parametrize(
    ('patch', 'read'),
    [
        pytest.param(
            {
                'dimensions.b': {'one_of': ['x', 'y']},
                'dimensions.pair': {'over': ['g', 'b']},
                'parameters.w': {'dims': ['pair'], 'missing': {'by': 'pair[b]', 'fill': {'x': 0}, 'otherwise': 1}},
            },
            MissingBy('pair', 'b', {'x': 0}, 1),
            id='a-member-of-a-dimension',
        ),
        pytest.param(
            {
                **_LABELS,
                'dimensions.h2': {'alias': 'h'},
                'parameters.w': {'dims': ['h2'], 'missing': {'by': 'h2[h]', 'fill': {'north': 0}, 'otherwise': 1}},
            },
            MissingBy('h2', 'h', {'north': 0}, 1),
            id='the-dimension-an-alias-names',
        ),
    ],
)
def test_a_parameter_reads_a_missing_row_by_a_member_or_an_aliased_dimension(patch, read):
    """`by:` takes the columns `at(..., by=)` takes, so a member and the dimension an alias names are two."""
    spec = _spec(**patch)
    assert spec.program.parameters['w'].missing == read
    for fmt in FORMATS:
        assert f'{read.by}[{read.column}]' in typeset(spec, fmt), f'the {fmt} legend names the column read'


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


@pytest.mark.parametrize('fmt', FORMATS)
def test_the_legend_lists_the_reading_of_each_label(fmt: FormatName):
    row = next(
        line
        for line in typeset(_spec(**_LABELS, **{'parameters.c.missing': _BY}), fmt).splitlines()
        if 'otherwise' in line
    )
    assert row.index('north') < row.index('south') < row.index('otherwise'), 'labels by name, otherwise last'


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
    'declared',
    [
        pytest.param({'bounds': {'lower': 1, 'upper': 4}, 'missing': 0}, id='below-a-literal-lower-bound'),
        pytest.param({'bounds': {'lower': -10, 'upper': -1}, 'missing': 0}, id='above-a-literal-upper-bound'),
        pytest.param({'domain': 'integer', 'bounds': {'lower': 1}, 'missing': 0}, id='an-integer-with-a-minimum'),
    ],
)
def test_a_variable_number_outside_its_bounds_loads(declared):
    """`missing: 0` on a variable with `lower: 1` was refused, though the bounds hold only inside the mask."""
    spec = to_spec(varied(SMALL_MODEL, **{'variables.p': {'dims': ['g'], 'where': 'c', **declared}}))
    assert spec.program.variables['p'].missing == 0


@pytest.mark.parametrize(
    'declared',
    [
        pytest.param({'missing': 3}, id='a-number-on-a-continuous-variable'),
        pytest.param({'domain': 'binary', 'missing': 1}, id='one-on-a-binary-variable'),
        pytest.param({'domain': 'integer', 'missing': 2.0}, id='a-whole-float-on-an-integer-variable'),
        pytest.param({'bounds': {'lower': 0, 'upper': 10}, 'missing': 10}, id='on-a-literal-bound'),
        pytest.param({'bounds': {'upper': 'c'}, 'missing': 1e6}, id='a-parameter-bound-is-data'),
    ],
)
def test_a_variable_missing_inside_what_the_variable_takes_loads(declared):
    spec = to_spec(varied(SMALL_MODEL, **{'variables.p': {'dims': ['g'], 'where': 'c', **declared}}))
    assert spec.program.variables['p'].missing == declared['missing']


@pytest.mark.parametrize(
    'patch',
    [
        pytest.param(
            {'parameters.c.missing': 1, 'constraints.cap': {'dims': ['g'], 'expression': 'p / c <= 1'}},
            id='a-divisor-under-another-value',
        ),
        pytest.param(
            {'parameters.c.missing': 0, 'constraints.cap': {'dims': ['g'], 'expression': 'p * c <= 1'}},
            id='a-factor-under-zero',
        ),
        pytest.param(
            {'parameters.c.missing': 0, 'constraints.cap': {'dims': ['g'], 'expression': 'p / (c + 1) <= 1'}},
            id='zero-inside-a-divisor',
        ),
    ],
)
def test_a_parameter_read_as_zero_loads_where_it_divides_nothing(patch):
    assert to_spec(varied(SMALL_MODEL, **patch)).program.constraints['cap'] is not None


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


@pytest.mark.parametrize(('patch', 'dimension'), _READS_ORDER)
def test_the_same_construct_along_an_ordered_dimension_loads(patch, dimension):
    ordered = varied(UNORDERED, **{f'dimensions.{dimension}.ordered': True})
    to_spec(varied(ordered, **patch))


@pytest.mark.parametrize(
    'declared',
    [
        pytest.param({'dtype': 'int'}, id='left-out'),
        pytest.param({'dtype': 'int', 'ordered': False}, id='written-false'),
        pytest.param({'dtype': 'int', 'ordered': True}, id='written-true'),
    ],
)
def test_a_dimension_writes_ordered_as_its_file_wrote_it(declared):
    """`ordered: false` was dropped on the way back out, so a file that wrote it did not round-trip unchanged."""
    spec = to_spec({'dimensions': {'t': declared}})
    assert spec.to_dict()['dimensions'] == {'t': declared}, 'the dimension writes the fields its file wrote'
    assert to_spec(spec.to_dict()) == spec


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


@pytest.mark.parametrize(
    'dump',
    [
        pytest.param({'exclude_defaults': True}, id='exclude_defaults'),
        pytest.param({'exclude_unset': True}, id='exclude_unset'),
        pytest.param({'exclude': {'dimensions': {'t': {'ordered'}}}}, id='exclude'),
    ],
)
def test_a_dump_that_leaves_ordered_out_still_writes_the_dimension(dump):
    """The serializer dropped `ordered` with `del`, so a dump that had already left it out raised a KeyError."""
    spec = to_spec({'dimensions': {'t': {'dtype': 'int'}}})
    assert spec.model_dump(**dump)['dimensions'] == {'t': {'dtype': 'int'}}


#: A row of ``examples/sos.yaml``, the spec every case below patches.
_ROW = {'dims': ['snapshot'], 'expression': 'sum(dispatch, over=generator) >= load'}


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


@pytest.mark.parametrize(
    'divisor',
    [
        pytest.param('shift(c, along=g, offset=1, edge=1)', id='another-edge'),
        pytest.param("shift(c, along=g, offset=1, edge='wrap')", id='a-wrap'),
        pytest.param('shift(c, along=g, offset=1, edge=0) + 1', id='an-addend-the-edge-does-not-zero'),
    ],
)
def test_a_divisor_a_shift_fills_with_another_value_loads(divisor):
    spec = to_spec(varied(SMALL_MODEL, **{'constraints.cap': {'dims': ['g'], 'expression': f'p / ({divisor}) <= 1'}}))
    assert 'cap' in spec.program.constraints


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


_FILL_IN_A_CONDITION = (
    "at(missing=5) is in a condition, and a lookup in a condition does not take 'missing='. The comparison is "
    'false where the lookup reads nothing. Leave missing= out.'
)


def test_a_bound_looked_up_through_a_mapping_takes_a_fill():
    program = to_spec(
        varied(
            SMALL_MODEL, **{'parameters.ch': {'dims': ['h']}, 'variables.p.bounds.upper': 'at(ch, by=g[h], missing=0)'}
        )
    ).program
    upper = program.variables['p'].upper
    assert isinstance(upper, Join)
    assert upper.fill == 0
    assert program.footprint.fills == {'g'}, 'a bound counts in the footprint'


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
