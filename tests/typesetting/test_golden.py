# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""The golden document: the one test that notices a change nobody pinned."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mathspec._typesetting import legend, to_latex, walk
from tests.typesetting import golden

if TYPE_CHECKING:
    from types import ModuleType


UNREACHABLE = {
    walk: {
        'return self.format.cases(self._arms(node, ctx)), _ATOM',
        'assert_never(node)',
        'assert_never(check)',
        'if block is None:',
        'return []',
        'everything = {n for group, _ in kinds.values() for n in group}',
        'msg = (',
        'raise SchemaError(msg)',
        'msg = f"\'{name}\' is declared twice, as {found[0]} and as {found[1]}. Rename one."',
    },
    legend: set(),
}
"""What the fixture cannot reach, by module and the source text of the line.
A bare ``Cases`` stands under the ``ExpressionReference`` node resolution builds for its
entry and nowhere else, so the arm that would print one in place is the
type's closure rather than a case. The absent objective is the arm a
*different* model takes — a file declares at most one — and
`test_a_model_with_no_objective_prints_the_rest` covers it. A refusal of the name asked for renders nothing, and
`test_walk.py` pins both."""


@pytest.mark.parametrize('module', [walk, legend], ids=['walk', 'legend'])
def test_the_golden_model_reaches_every_line_of_the_walk(tmp_path: Path, module: ModuleType):
    coverage = pytest.importorskip(
        'coverage', reason='the bare-install job has no dev tools; the guard runs wherever they are'
    )
    data = tmp_path / f'{module.__name__}.coverage'
    render = tmp_path / 'render.py'
    render.write_text(
        'from mathspec import to_latex, to_spec, typeset_line\n'
        f'model = {str(golden.MODEL)!r}\n'
        'to_latex(model)\n'
        'to_latex(model, inline_expressions=True)\n'
        'spec = to_spec(model)\n'
        'for name in (*spec.expressions, *spec.constraints, *spec.assumptions, *spec.piecewise, *spec.variables):\n'
        "    typeset_line(model, name, 'latex')\n"
        'to_latex(spec.expand())\n'
    )
    subprocess.run(
        [
            sys.executable,
            '-m',
            'coverage',
            'run',
            f'--data-file={data}',
            f'--source={Path(module.__file__).parent}',
            str(render),
        ],
        check=True,
    )
    measured = coverage.Coverage(data_file=str(data))
    measured.load()
    _, _, missing, _ = measured.analysis(module.__file__)
    source = Path(module.__file__).read_text().splitlines()
    excused = UNREACHABLE[module]
    unread = {line: source[line - 1].strip() for line in missing if source[line - 1].strip() not in excused}
    assert not unread, (
        f'tests/typesetting/golden/model.yaml never renders {len(unread)} line(s) of {module.__name__}:\n'
        + '\n'.join(f'  {module.__name__}:{line}  {text}' for line, text in sorted(unread.items()))
        + '\nAdd the case that reaches it, or say in UNREACHABLE why no model can.'
    )


def test_a_model_with_no_objective_prints_the_rest():
    model = {
        'dimensions': {'t': {'dtype': 'int'}},
        'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0}}},
        'constraints': {'cap': {'dims': ['t'], 'expression': 'x <= 1'}},
    }
    rendered = to_latex(model)
    assert 'Objective' not in rendered, 'no objective was declared, so no section says one was'
    assert 'Subject to' in rendered
