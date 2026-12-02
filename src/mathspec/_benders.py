# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""One spec as the master and the subproblem of a Benders decomposition, split before any data exists."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, cast

from mathspec._composition import GIVEN_KINDS
from mathspec._expression_parser import BinaryOperatorNode, UnaryOperatorNode, operand, parse_expression
from mathspec._renaming import _declared, _names_in
from mathspec._validation import to_spec
from mathspec.errors import LanguageError, did_you_mean
from mathspec.program import is_quadratic, variables_of
from mathspec.spec import _RECOURSE, _RECOURSE_LOWER, BendersSplit, _cuts, _fixed, _fixing

if TYPE_CHECKING:
    from mathspec._composition import Source
    from mathspec._expression_parser import ArithmeticNode
    from mathspec.program import Program
    from mathspec.spec import Spec

_PRUNED = ('dimensions', 'relations', 'parameters', 'conditions', 'expressions', 'macros')

_PROSE = frozenset({'description', 'one_of'})


def benders(source: Source, first_stage: Iterable[str]) -> BendersSplit:
    """*source* split into the master and the subproblem of a Benders decomposition over *first_stage*.

    The split reads no data. Each constraint goes to the master when every
    variable it reads is first-stage, and to the subproblem otherwise. Each
    term of the objective, a top-level ``+`` or ``-`` apart, goes the same
    way, and a term that reads no variable goes to the master. Named
    expressions and macros are followed to the variables they read.

    The subproblem keeps every first-stage variable, free and continuous, and
    adds a parameter ``<v>_fixed`` and a constraint ``<v>_fixing`` that
    states ``v == v_fixed`` over the dimensions of ``v``. No expression is
    rewritten, so the dual of ``<v>_fixing`` is the slope of an optimality
    cut.

    The master adds the variable ``recourse``, bounded below by the
    parameter ``recourse_lower``, to its objective. It adds two dimensions
    whose members are cuts, ``optimality_cut`` and ``feasibility_cut``, with
    a constant and a slope per first-stage variable for each, and the two
    constraints that state them. Each spec keeps only the dimensions,
    relations, parameters, conditions, named expressions, macros and
    assumptions that its own entries use, so data attaches to each.

    Args:
        source: The whole spec to split: a YAML path, YAML text, a mapping,
            or a loaded [`Spec`][mathspec.spec.Spec].
        first_stage: The names of the first-stage variables.

    Returns:
        The two specs, loaded, and the name of every entry the split added.
        The split of one spec over one set of variables is always the same.

    Raises:
        LanguageError: *source* does not load. Also when *first_stage* names
            no variable, a name that is not a variable, or every variable.
            Also when the spec has ``given:`` entries, maximizes, has an
            objective term that reads first-stage and other variables, or
            leaves in the subproblem an integer or binary variable, a
            product of two variables, or a ``piecewise:`` or ``sos:`` entry.
            Also when a name the split adds is a name the spec declares.
        FileNotFoundError: A ``str`` with no newline that names no file.
        TypeError: *first_stage* is one string, not a list of names.
    """
    spec = to_spec(source)
    first = _first_stage(spec, first_stage)
    program = spec.program
    _refuse_whole(spec, program)
    _refuse_collisions(spec, first)
    master_terms, sub_terms = _objective_terms(spec, first)
    master_constraints = {n for n, c in program.constraints.items() if variables_of(c.lhs, c.rhs) <= first}
    _refuse_in_sub(spec, program, first, set(program.constraints) - master_constraints)
    return BendersSplit(
        master=to_spec(_master(spec, first, master_constraints, master_terms)),
        sub=to_spec(_sub(spec, first, set(program.constraints) - master_constraints, sub_terms)),
        first_stage=tuple(sorted(first)),
    )


def _added(first: frozenset[str]) -> list[str]:
    """Every name the split adds, in either spec."""
    names = [_RECOURSE, _RECOURSE_LOWER, *map(_fixed, first), *map(_fixing, first)]
    for cuts in (_cuts('optimality', first), _cuts('feasibility', first)):
        names += [cuts.dimension, cuts.constant, cuts.constraint, *cuts.slopes.values()]
    return names


def _first_stage(spec: Spec, first_stage: Iterable[str]) -> frozenset[str]:
    """The first-stage variables, after refusing a set that leaves the master or the subproblem with none."""
    if isinstance(first_stage, str):
        msg = f"benders takes first_stage as a list of variable names, not the string '{first_stage}'. Write ['{first_stage}']."
        raise TypeError(msg)
    first = frozenset(first_stage)
    for name in sorted(first):
        if name not in spec.variables:
            msg = f"benders: first_stage names '{name}', which is not a variable. {did_you_mean(name, spec.variables, label='Variables')}"
            raise LanguageError(msg)
    if not first:
        msg = 'benders: first_stage names no variable, so the master decides nothing. Name the variables the master decides.'
        raise LanguageError(msg)
    if first == set(spec.variables):
        msg = 'benders: first_stage names every variable, so the subproblem decides nothing. Leave at least one variable to the subproblem.'
        raise LanguageError(msg)
    return first


def _refuse_whole(spec: Spec, program: Program) -> None:
    """Refuse a fragment, which a host model completes, and a maximization, which the cuts do not bound."""
    given = sorted(name for kind in GIVEN_KINDS for name in getattr(spec.given, kind))
    if given:
        msg = (
            f"benders: the spec lists {', '.join(repr(n) for n in given)} under 'given:', so it is a fragment and not a "
            f'whole model. Merge it with the files that declare them first.'
        )
        raise LanguageError(msg)
    if program.objective is not None and program.objective.sense == 'maximize':
        msg = "benders: the objective is 'sense: maximize'. Write 'sense: minimize' and negate the expression."
        raise LanguageError(msg)


def _refuse_collisions(spec: Spec, first: frozenset[str]) -> None:
    """Refuse a spec that declares a name the split adds, which the split would otherwise overwrite."""
    declared = _declared(spec)
    for name in _added(first):
        if name in declared:
            msg = (
                f"benders adds an entry named '{name}', which the {declared[name]} '{name}' already has. Rename the "
                f'{declared[name]} first, with mathspec.rename.'
            )
            raise LanguageError(msg)


def _signed_terms(node: ArithmeticNode, sign: int = 1) -> list[tuple[int, ArithmeticNode]]:
    """The terms of a sum written with top-level ``+`` and ``-``, each with the sign it enters the sum with."""
    if isinstance(node, BinaryOperatorNode) and node.op in ('+', '-'):
        return [*_signed_terms(node.left, sign), *_signed_terms(node.right, sign if node.op == '+' else -sign)]
    if isinstance(node, UnaryOperatorNode):
        return _signed_terms(node.operand, sign if node.op == '+' else -sign)
    return [(sign, node)]


def _joined(terms: list[tuple[int, ArithmeticNode]]) -> str | None:
    """The terms written back as one sum, or ``None`` for no term."""
    text = ''
    for sign, node in terms:
        if not text:
            text = str(node) if sign > 0 else f'-{operand(node)}'
        else:
            text += f' + {node}' if sign > 0 else f' - {operand(node)}'
    return text or None


def _objective_terms(spec: Spec, first: frozenset[str]) -> tuple[str | None, str | None]:
    """The objective of the master, without the recourse, and of the subproblem, as text.

    A term is classified by loading the spec with that term as its objective,
    so a named expression or a macro in the term counts by the variables it
    reads, and a term that reads none goes to the master.
    """
    if spec.objective is None:
        return None, None
    terms = _signed_terms(cast('ArithmeticNode', parse_expression(spec.objective.expression)))
    written = spec.to_dict()
    master: list[tuple[int, ArithmeticNode]] = []
    sub: list[tuple[int, ArithmeticNode]] = []
    for sign, node in terms:
        alone = to_spec({**written, 'objective': {'expression': str(node)}}).program
        assert alone.objective is not None, 'a spec loaded with an objective has one'
        reads = variables_of(alone.objective.expression)
        if reads <= first:
            master.append((sign, node))
        elif reads.isdisjoint(first):
            if is_quadratic(alone.objective.expression):
                msg = (
                    f"benders: the objective term '{node}' multiplies two variables and stays in the subproblem, "
                    f'which must be linear. Make both variables first-stage.'
                )
                raise LanguageError(msg)
            sub.append((sign, node))
        else:
            msg = (
                f"benders: the objective term '{node}' reads the first-stage {_listed(reads & first)} and the "
                f'{_listed(reads - first)}. Write them as two sums, one over each.'
            )
            raise LanguageError(msg)
    return _joined(master), _joined(sub)


def _refuse_in_sub(spec: Spec, program: Program, first: frozenset[str], constraints: set[str]) -> None:
    """Refuse what gives the subproblem no dual: an integer variable, a product of two variables, a formulation."""
    for name in sorted(set(spec.variables) - first):
        domain = spec.variables[name].domain
        if domain != 'continuous':
            msg = (
                f"benders: the variable '{name}' is {domain} and stays in the subproblem, which then has no dual. "
                f'Make it first-stage, or continuous.'
            )
            raise LanguageError(msg)
    for name in sorted(constraints):
        c = program.constraints[name]
        if is_quadratic(c.lhs) or is_quadratic(c.rhs):
            msg = (
                f"benders: the constraint '{name}' multiplies two variables and stays in the subproblem, which must be "
                f'linear. Make both variables first-stage, or write the constraint without the product.'
            )
            raise LanguageError(msg)
    for name, curve in program.piecewise.items():
        reads = variables_of(*(link.expression for link in curve.links))
        if curve.activity is not None:
            reads |= {curve.activity.variable} | variables_of(curve.activity.read)
        if not reads <= first:
            msg = (
                f"benders: the piecewise entry '{name}' reads the {_listed(reads - first)}, so it stays in the "
                f'subproblem, which must be linear. Make its variables first-stage.'
            )
            raise LanguageError(msg)
    for name, entry in spec.sos.items():
        if entry.variable not in first:
            msg = (
                f"benders: the sos entry '{name}' is over '{entry.variable}', which is not first-stage, so it stays in "
                f"the subproblem, which must be linear. Make '{entry.variable}' first-stage."
            )
            raise LanguageError(msg)


def _listed(names: Iterable[str]) -> str:
    """Variables as a refusal names them."""
    quoted = [f"'{n}'" for n in sorted(names)]
    return f'variable {quoted[0]}' if len(quoted) == 1 else f'variables {", ".join(quoted)}'


def _over(dims: Iterable[str]) -> str:
    """The ``over=`` argument for *dims*: one name bare, several bracketed."""
    names = list(dims)
    return names[0] if len(names) == 1 else f'[{", ".join(names)}]'


def _written(spec: Spec, section: str) -> Mapping[str, Mapping[str, object]]:
    """One section of *spec* as the file wrote it."""
    return cast('Mapping[str, Mapping[str, object]]', spec.to_dict().get(section, {}))


def _master(spec: Spec, first: frozenset[str], constraints: set[str], terms: str | None) -> dict[str, object]:
    """The master as a mapping: the first-stage entries, the recourse and both kinds of cut."""
    variables = _written(spec, 'variables')
    parameters: dict[str, object] = {
        _RECOURSE_LOWER: {'dims': [], 'description': 'a lower bound on the objective of the subproblem'}
    }
    dimensions: dict[str, object] = {}
    cuts_by_kind: dict[str, object] = {}
    for kind in ('optimality', 'feasibility'):
        cuts = _cuts(kind, first)
        dimensions[cuts.dimension] = {'dtype': 'int', 'description': f'the {kind} cuts'}
        parameters[cuts.constant] = {'dims': [cuts.dimension], 'description': f'the constant of each {kind} cut'}
        products = []
        for v in sorted(first):
            dims = cast('list[str]', variables[v]['dims'])
            where = {'where': variables[v]['where']} if 'where' in variables[v] else {}
            parameters[cuts.slopes[v]] = {
                'dims': [cuts.dimension, *dims],
                **where,
                'description': f"the slope of each {kind} cut in '{v}'",
            }
            products.append(f'sum({cuts.slopes[v]} * {v}, over={_over(dims)})' if dims else f'{cuts.slopes[v]} * {v}')
        cut = (
            f'{_RECOURSE} >= {cuts.constant} + {" + ".join(products)}'
            if kind == 'optimality'
            else f'{" + ".join(products)} <= {cuts.constant}'
        )
        cuts_by_kind[cuts.constraint] = {'dims': [cuts.dimension], 'expression': cut}
    roots: dict[str, object] = {
        'variables': {
            **{v: variables[v] for v in sorted(first)},
            _RECOURSE: {
                'dims': [],
                'bounds': {'lower': _RECOURSE_LOWER},
                'description': 'the objective of the subproblem, as the cuts bound it',
            },
        },
        'objective': {'sense': 'minimize', 'expression': f'{terms} + {_RECOURSE}' if terms else _RECOURSE},
        'constraints': {
            **{n: c for n, c in _written(spec, 'constraints').items() if n in constraints},
            **cuts_by_kind,
        },
        'sos': _written(spec, 'sos'),
        'piecewise': _written(spec, 'piecewise'),
    }
    return _pruned(spec, roots, parameters, dimensions)


def _sub(spec: Spec, first: frozenset[str], constraints: set[str], terms: str | None) -> dict[str, object]:
    """The subproblem as a mapping: the source without the master's entries, each first-stage variable fixed."""
    variables = _written(spec, 'variables')
    kept: dict[str, object] = {n: e for n, e in variables.items() if n not in first}
    parameters: dict[str, object] = {}
    fixings: dict[str, object] = {}
    for v in sorted(first):
        entry = variables[v]
        kept[v] = {key: entry[key] for key in ('dims', 'where', 'missing', 'description') if key in entry}
        where = {'where': entry['where']} if 'where' in entry else {}
        parameters[_fixed(v)] = {
            'dims': entry['dims'],
            **where,
            'description': f"the value of '{v}' that the master proposes",
        }
        fixings[_fixing(v)] = {
            'dims': entry['dims'],
            **where,
            'expression': f'{v} == {_fixed(v)}',
            'description': f"holds '{v}' to the value that the master proposes",
        }
    roots: dict[str, object] = {
        'variables': kept,
        'constraints': {**{n: c for n, c in _written(spec, 'constraints').items() if n in constraints}, **fixings},
    }
    if spec.objective is not None:
        roots['objective'] = {'sense': 'minimize', 'expression': terms or '0'}
    return _pruned(spec, roots, parameters, {})


def _pruned(
    spec: Spec, roots: Mapping[str, object], parameters: Mapping[str, object], dimensions: Mapping[str, object]
) -> dict[str, object]:
    """*roots* with each entry of *spec* they use, followed through the entries that use others.

    A name is found as the text of an entry spells it, prose and labels left
    out, so a name that only a macro argument shares keeps an entry that
    the result does not need, and asks for data it does not read.
    """
    written = spec.to_dict()
    variables = set(cast('Mapping[str, object]', roots['variables']))
    out: dict[str, dict[str, object]] = {section: {} for section in _PRUNED}
    out['parameters'] |= parameters
    out['dimensions'] |= dimensions
    names = _tokens(roots) | _tokens(parameters)
    changed = True
    while changed:
        changed = False
        for section in _PRUNED:
            for name, entry in cast('Mapping[str, object]', written.get(section, {})).items():
                if name in out[section] or name not in names:
                    continue
                out[section][name] = entry
                names |= _tokens(entry)
                changed = True
    kept = variables.union(*out.values())
    declared = set(_declared(spec))
    assumptions = {
        name: entry
        for name, entry in cast('Mapping[str, object]', written.get('assumptions', {})).items()
        if _tokens(entry) & declared <= kept
    }
    return {
        'version': written['version'],
        **{key: written[key] for key in ('description',) if key in written},
        **{section: entries for section, entries in out.items() if entries},
        **{section: entries for section, entries in roots.items() if entries},
        **({'assumptions': assumptions} if assumptions else {}),
    }


def _tokens(entry: object) -> set[str]:
    """Every name in the values of *entry*, without prose, labels, or the arguments a macro template reads."""
    if isinstance(entry, str):
        return _names_in(entry)
    if isinstance(entry, list):
        return set().union(*map(_tokens, entry))
    if not isinstance(entry, Mapping):
        return set()
    mapping = cast('Mapping[str, object]', entry)
    found = set().union(*(_tokens(value) for key, value in mapping.items() if key not in _PROSE))
    if 'template' in mapping:
        found -= {*cast('list[str]', mapping.get('args', [])), *cast('list[str]', mapping.get('kwargs', []))}
    return found
