# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""The committed pages a generator writes, held to their generator."""

from __future__ import annotations

import contextlib
import inspect
import io
import re
import textwrap
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import pytest

from mathspec import merge, override, to_markdown, to_spec
from mathspec.__main__ import main
from mathspec._typesetting import FORMATS, typeset
from mathspec.errors import LanguageError
from mathspec.program import PiecewiseMethod
from tests.fixtures import EXAMPLES
from tools import expansion_math, gallery, grammar, home_math, macros, notation, render_tex, spec_math
from tools.changelog import LEGACY, PATH, RELEASE, ChangelogError, missing_entry, notes, order, pending, sections

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


ROOT = Path(__file__).resolve().parent.parent

#: Every committed page a generator writes: how to re-render it, and which
#: tool rewrites it. Adding a generator means adding a row here, which
#: `test_every_generator_is_asked` is what says out loud.
GENERATED: list[tuple[str, Path, Callable[[str], str], str]] = [
    *(
        (f'gallery:{name}', gallery.PAGES / name, partial(gallery.rendered, name), 'gallery')
        for name in gallery.pages()
    ),
    ('notation', notation.PAGE, notation.rendered_page, 'notation'),
    ('operators', spec_math.PAGE, spec_math.rendered, 'spec_math'),
    ('home:index', home_math.PAGE, home_math.rendered_page, 'home_math'),
    ('home:readme', home_math.README, home_math.rendered_readme, 'home_math'),
    ('expansion', expansion_math.PAGE, expansion_math.rendered_page, 'expansion_math'),
    ('grammar', grammar.PAGE, grammar.rendered, 'grammar'),
]


@pytest.mark.parametrize(
    ('path', 'render', 'tool'),
    [row[1:] for row in GENERATED],
    ids=[row[0] for row in GENERATED],
)
def test_the_generated_page_is_current(path: Path, render: Callable[[str], str], tool: str):
    text = path.read_text()
    assert render(text) == text, (
        f'{path.relative_to(ROOT)} no longer matches what it is generated from — run `pixi run python -m tools.{tool}`'
    )


def test_every_generator_is_asked():
    """Three of the pages above were stale with the suite green (#41): the tool knew and nothing asked it."""
    detects_drift = {path.stem for path in (ROOT / 'tools').glob('*.py') if 'page_main(' in path.read_text()}
    assert detects_drift == {tool for *_, tool in GENERATED}, (
        'a tool that can detect a stale page has no row in GENERATED, or a row names a tool that cannot'
    )


def test_no_fold_in_the_readme_prints_its_math_as_a_code_block():
    """The fold under the equations printed the TeX of every one of them, headed *Objective*."""
    folds = re.findall(r'<details>.*?</details>', home_math.README.read_text(), re.DOTALL)
    assert len(folds) == 1, 'the README folds one block, the whole document with its symbol table'
    hiding = [fold[:60] for fold in folds if '```math' in fold]
    assert not hiding, f'a `math` fence inside a fold prints its TeX rather than its math: {hiding}'


def test_every_piecewise_method_has_a_model_on_the_notation_page():
    """What the page's `_curves()` claims: one row per `method:`, all of them."""
    assert set(notation.PIECEWISE) == set(get_args(PiecewiseMethod)), (
        'a method added to the language lands here as a missing key rather than as a formulation the page omits'
    )


def test_a_named_condition_and_a_constraint_of_one_name_are_refused_rather_than_merged_into_one_line():
    """`notation.equations` keyed every line by its label, so a constraint sharing a mask's name replaced the mask's line (#848)."""
    spec = to_spec(EXAMPLES / 'sos.yaml')
    shared = to_spec(
        {
            **spec.to_dict(),
            'conditions': {'busy': {'condition': 'load > 0'}},
            'constraints': {'busy': {'dims': ['snapshot'], 'expression': 'sum(dispatch, over=generator) >= load'}},
        }
    )
    with pytest.raises(ValueError, match="two lines print under the label 'busy'"):
        notation.equations(to_markdown(shared, numbered=False))


def _card_bodies(page: Path) -> list[tuple[int, str]]:
    """Every line inside a `grid cards` block that continues a card, numbered from one."""
    lines = page.read_text().split('\n')
    inside, bodies = False, []
    for number, line in enumerate(lines, start=1):
        if line.startswith('<div class="grid cards"'):
            inside = True
        elif inside and line.startswith('</div>'):
            inside = False
        elif inside and line.startswith(' '):
            bodies.append((number, line))
    return bodies


@pytest.mark.parametrize(
    'page',
    sorted(p for p in (ROOT / 'docs').rglob('*.md') if 'grid cards' in p.read_text()),
    ids=lambda page: page.stem,
)
def test_a_card_body_is_indented_far_enough_to_stay_in_its_card(page: Path):
    """Two spaces built a page whose six cards were six loose rules and paragraphs (#87)."""
    shallow = [number for number, line in _card_bodies(page) if not line.startswith('    ')]
    assert not shallow, (
        f'{page.relative_to(ROOT)} lines {shallow}: a card body indented under four spaces leaves the list'
    )


def test_the_published_grammar_spells_a_name_the_way_the_code_reads_one():
    """The page said a name opens with a letter; `NAME` has always admitted `_`, and `_x + 1` parsed."""
    from mathspec._grammar import NAME

    page = (ROOT / 'docs' / 'reference' / 'language' / 'expressions.md').read_text()
    published = re.search(r'^NAME\s*::=\s*(.+)$', page, re.MULTILINE)
    assert published is not None, 'the expressions page no longer publishes a NAME production'

    assert published.group(1).strip() == grammar.w3c(NAME), (
        f'docs/reference/language/expressions.md publishes NAME as {published.group(1).strip()!r}, '
        f'and expression_parser.NAME is {NAME!r} — the page and the loader must spell a name the same way'
    )


#: A math span as the typesetter prints it for GitHub — a fence, which may be
#: indented inside a tab or a list, and the verbatim inline pair.
_FENCED_MATH = re.compile(r'^[ \t]*```math$', re.MULTILINE)
_INLINE_MATH = re.compile(r'\$`[^`\n]+`\$')


def _site_config():
    """`mkdocs.yml` as the site reads it, resolved by the builder itself."""
    config = pytest.importorskip('zensical.config', reason='the docs feature; the bare test environment skips it')
    return config.parse_config(str(ROOT / 'mkdocs.yml'))


def _site_markdown():
    """A renderer configured exactly as the site's, from `mkdocs.yml` itself."""
    markdown = pytest.importorskip('markdown', reason='the docs feature; the bare test environment skips it')
    site = _site_config()
    return markdown.Markdown(extensions=site['markdown_extensions'], extension_configs=site['mdx_configs'])


@pytest.mark.parametrize(
    'page',
    sorted(p for p in (ROOT / 'docs').rglob('*.md') if _FENCED_MATH.search(p.read_text())),
    ids=lambda p: p.stem,
)
def test_the_site_renders_the_math_the_page_prints_for_github(page: Path):
    """Every span the typesetter prints reaches MathJax on the site, not just on GitHub."""
    source = page.read_text()
    printed = len(_FENCED_MATH.findall(source)) + len(_INLINE_MATH.findall(source))
    html = _site_markdown().convert(source)
    assert html.count('class="arithmatex"') >= printed, (
        f'{page.relative_to(ROOT)} prints {printed} math spans and the site renders '
        f'{html.count('class="arithmatex"')} — the rest reach the reader as literal text'
    )
    assert '$`' not in html and 'language-math' not in html, 'no delimiter is left for the reader to see'


def _rewrite():
    """`tools.mdx_github_math.rewrite`, imported only where python-markdown is."""
    pytest.importorskip('markdown', reason='the docs feature; the bare test environment skips it')
    from tools.mdx_github_math import rewrite

    return rewrite


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        pytest.param('| $`\\mathcal{T}`$ | index $`t`$ |', '| $\\mathcal{T}$ | index $t$ |', id='inline-math'),
        pytest.param('the pair ``$`x`$`` inline', 'the pair ``$`x`$`` inline', id='the-syntax-quoted-in-prose'),
        pytest.param('```math\n\\mathrm{a\\_b}\n```', '```math\n\\mathrm{a\\_b}\n```', id='a-math-fence'),
        pytest.param(
            '    ```math\n    \\mathrm{a\\_b}\n    ```',
            '    ```math\n    \\mathrm{a\\_b}\n    ```',
            id='a-math-fence-indented-in-a-tab',
        ),
        pytest.param('```yaml\nname: $`x`$\n```', '```yaml\nname: $`x`$\n```', id='a-model-that-shows-the-syntax'),
        pytest.param(
            '````text\n$`x`$\n````\n\nand $`y`$ after',
            '````text\n$`x`$\n````\n\nand $y$ after',
            id='a-fence-opened-with-more-than-three-backticks',
        ),
    ],
)
def test_the_extension_rewrites_math_and_nothing_that_only_quotes_it(source: str, expected: str):
    """Inline math becomes `$…$`; a fence and a code span are left exactly as they are."""
    assert _rewrite()(source) == expected


@pytest.mark.parametrize(
    'page',
    sorted(p for p in (ROOT / 'docs').rglob('*.md') if '{{ mathspec.' in p.read_text()),
    ids=lambda p: p.stem,
)
def test_the_site_substitutes_every_version_placeholder(page: Path):
    """A page that writes the release or the schema's ref gets the value, not the braces."""
    text = re.sub(r'<[^>]+>', '', _site_markdown().convert(page.read_text()))
    assert '{{ mathspec.' not in text, 'no placeholder reaches the reader, in prose or in a highlighted fence'


@pytest.mark.parametrize('page', sorted((ROOT / 'docs').rglob('*.md')), ids=lambda p: p.stem)
def test_prettier_has_not_split_a_version_placeholder(page: Path):
    """Prettier formats a YAML fence and spaces `{{ x }}` into `{ { x } }`, which the macros plugin does not read."""
    assert '{ { mathspec.' not in page.read_text(), (
        'a placeholder split by prettier; put <!-- prettier-ignore --> above the fence'
    )


@pytest.mark.parametrize(
    ('name', 'pattern'),
    [
        pytest.param('release', r'\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?', id='release'),
        pytest.param('language_version', r'\d+', id='language-version'),
    ],
)
def test_each_version_placeholder_has_the_shape_its_page_needs(name: str, pattern: str):
    """The release is bare, so `v` and the release is the tag a raw.githubusercontent.com address resolves."""
    value = macros.values()[name]
    assert re.fullmatch(pattern, value), f'{name} is {value!r}, not {pattern}'


def test_an_unknown_version_placeholder_fails_the_build():
    """An unknown name raises instead of reaching the page as braces, which the shim does only with `on_error_fail`."""
    jinja2 = pytest.importorskip('jinja2', reason='the docs feature; the bare test environment skips it')
    with pytest.raises(jinja2.UndefinedError, match="has no attribute 'tag'"):
        _site_markdown().convert('pin it {{ mathspec.tag }}')


def _nav_pages(entries: list[dict]) -> Iterator[str]:
    """Every page the nav points at, depth first, as the site resolves the URL."""
    for entry in entries:
        url = entry['url']
        if url and url.endswith('.md'):
            yield url
        yield from _nav_pages(entry['children'])


def test_every_page_under_docs_has_a_nav_entry():
    """The strict build stopped asking this when the site moved to zensical."""
    nav = set(_nav_pages(_site_config()['nav']))
    pages = {path.relative_to(ROOT / 'docs').as_posix() for path in (ROOT / 'docs').rglob('*.md')}
    assert pages == nav, (
        f'pages with no nav entry in mkdocs.yml: {sorted(pages - nav)}; nav entries with no page: {sorted(nav - pages)}'
    )


#: The API pages, by the module each renders. `mathspec._typesetting` has no
#: page of its own: `mathspec` re-exports what a consumer calls from it.
API_PAGES = {
    'mathspec': Path('docs') / 'reference' / 'api.md',
    'mathspec.spec': Path('docs') / 'reference' / 'spec.md',
    'mathspec.program': Path('docs') / 'reference' / 'program.md',
}


def _targets(page: Path) -> list[str]:
    """What each `:::` block on the page asks mkdocstrings to render."""
    return [line.removeprefix(':::').strip() for line in page.read_text().splitlines() if line.startswith(':::')]


def test_the_api_pages_render_the_public_surface_and_nothing_else():
    """The API reference is the export surface, and nothing else."""
    from tests.test_public_surface import MODULES

    pinned = {module.values[0].__name__: module.values[0] for module in MODULES}
    public = set(pinned) | {f'{name}.{member}' for name, module in pinned.items() for member in module.__all__}
    rendered = {target for page in API_PAGES.values() for target in _targets(ROOT / page)}
    assert rendered <= public, f'an API page renders a name no pinned module exports: {sorted(rendered - public)}'


def test_every_name_the_package_exports_has_an_entry_on_an_api_page():
    """A name joins `mathspec.__all__` and the Python API page together."""
    import mathspec

    rendered = {target for page in API_PAGES.values() for target in _targets(ROOT / page)}
    missing = sorted(name for name in mathspec.__all__ if f'mathspec.{name}' not in rendered)
    assert missing == [], f'names in mathspec.__all__ with no ::: entry on an API page: {missing}'


def test_every_api_entry_renders_the_object_python_imports():
    """`::: mathspec.advice` rendered the module `mathspec/advice.py`, not the function the package exports."""
    import importlib

    griffe = pytest.importorskip('griffe', reason='the docs feature; the bare test environment skips it')
    package = griffe.load('mathspec', search_paths=[ROOT / 'src'])
    mismatched = []
    for target in (target for page in API_PAGES.values() for target in _targets(ROOT / page)):
        module, _, name = target.rpartition('.')
        imported = getattr(importlib.import_module(module), name) if module else importlib.import_module(target)
        read = package[target.removeprefix('mathspec.')] if target != 'mathspec' else package
        if read.is_module != inspect.ismodule(imported):
            mismatched.append(target)
    assert mismatched == [], f'an API entry renders a module where Python imports something else: {mismatched}'


#: A Sphinx role, which mkdocstrings prints as it stands.
SPHINX_ROLE = re.compile(r':(?:func|class|meth|attr|mod|data|exc|obj):`')


def test_no_docstring_links_with_a_sphinx_role():
    """Every ``:func:`advice``` in `src/` printed on the site as the literal text ``:func:advice``."""
    found = [
        f'{path.relative_to(ROOT)}:{number}'
        for path in sorted((ROOT / 'src').rglob('*.py'))
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if SPHINX_ROLE.search(line)
    ]
    assert found == [], f'write [`name`][] instead of a Sphinx role: {found}'


# ---------------------------------------------------------------------------
# Each tutorial shows what each step prints, and each step prints that.
# ---------------------------------------------------------------------------


TUTORIALS = Path(__file__).resolve().parent.parent / 'docs' / 'tutorials'
PAGES = ['first-spec.md', 'storage.md', 'several-files.md']

#: A fenced block at the start of a line, with its language and its title.
FENCE = re.compile(r'^```(\w+)(?: title="([^"]+)")?\n(.*?)^```$', re.MULTILINE | re.DOTALL)
#: A rendered output: an admonition whose indented body is what the step printed.
RENDERED = re.compile(r'^!!! example "Rendered output"\n\n((?:    .*\n|\n)+)', re.MULTILINE)
#: A top-level key of a YAML file, with every line under it.
SECTION = re.compile(r'^(\w+):.*?(?=^\w|\Z)', re.MULTILINE | re.DOTALL)
#: One tab of a "Command line" / "Python" pair, with the fence it holds.
TAB = re.compile(r'^=== "(?:Command line|Python)"\n\n    ```(bash|python)\n(.*?)^    ```$', re.MULTILINE | re.DOTALL)
#: A fenced step indented into an admonition or a tab.
INDENTED = re.compile(r'^[ \t]+```(?:yaml|bash|python)', re.MULTILINE)
#: The title of a step that is one tab of a pair.
PAIRED = 'tab'


def _steps(text: str) -> list[tuple[str, str | None, str]]:
    """Every fenced block, tab and rendered output on a page, in page order, as kind, title and body."""
    found = [(m.start(), m.group(1), m.group(2), m.group(3)) for m in FENCE.finditer(text)]
    found += [(m.start(), m.group(1), PAIRED, textwrap.dedent(m.group(2))) for m in TAB.finditer(text)]
    found += [
        (m.start(), 'rendered', None, textwrap.dedent(m.group(1)).strip() + '\n') for m in RENDERED.finditer(text)
    ]
    return [(kind, title, body) for _, kind, title, body in sorted(found)]


def _after(steps: list[tuple[str, str | None, str]], index: int) -> tuple[str, str | None, str] | None:
    """The step after *index*, past the other tab of its pair."""
    rest = steps[index + 1 :]
    if steps[index][1] == PAIRED and rest and rest[0][1] == PAIRED:
        rest = rest[1:]
    return rest[0] if rest else None


def _patch(text: str, patch: str) -> str:
    """*text* with each top-level section of *patch* in place of the one of that name, or at the end."""
    sections = {m.group(1): m.group(0) for m in SECTION.finditer(text)}
    sections |= {m.group(1): m.group(0) for m in SECTION.finditer(patch)}
    return ''.join(sections.values())


def _run(line: str) -> tuple[int, str, str]:
    """Run one `python -m mathspec` line, and return its exit status, stdout and stderr."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = main(line.split()[3:])
    return status, out.getvalue(), err.getvalue()


@pytest.mark.parametrize('page', PAGES)
def test_every_step_the_reader_types_is_one_the_test_runs(page):
    text = (TUTORIALS / page).read_text()
    assert len(INDENTED.findall(text)) == len(TAB.findall(text)), 'a step indented into an admonition would go unrun'


@pytest.mark.parametrize('page', PAGES)
def test_every_step_prints_what_the_page_shows(page, tmp_path, monkeypatch):
    """The steps share one folder and one namespace, as a reader running them in order does."""
    monkeypatch.chdir(tmp_path)
    steps = _steps((TUTORIALS / page).read_text())
    namespace: dict[str, object] = {}
    written: Path | None = None
    for index, (kind, title, body) in enumerate(steps):
        following = _after(steps, index)
        expected = following[2].strip() if following and following[0] in ('text', 'rendered') else ''
        if kind == 'yaml':
            written = Path(title) if title else written
            assert written is not None, f'step {index} patches a file before any is written'
            written.write_text(body if title else _patch(written.read_text(), body))
        elif kind == 'bash':
            for line in body.splitlines():
                assert line.startswith('python -m mathspec '), f'step {index} runs a command the test cannot'
                status, out, err = _run(line)
                assert (out + err).strip() == expected, f'step {index} printed otherwise'
                assert status == int(bool(err)), f'step {index} exits 1 only where the file is refused'
        elif kind == 'python':
            printed = io.StringIO()
            try:
                with contextlib.redirect_stdout(printed):
                    exec(body, namespace)
            except LanguageError as e:
                assert str(e).strip() == expected, f'step {index} refused otherwise'
            else:
                assert printed.getvalue().strip() == expected, f'step {index} printed otherwise'


# ---------------------------------------------------------------------------
# The render half of the LaTeX gate: every spec in the tree becomes a document of its own.
# ---------------------------------------------------------------------------


def test_every_spec_renders_to_a_document_of_its_own(tmp_path):
    """Two specs that share a file name wrote one document, and the second overwrote the first."""
    assert render_tex.main([str(tmp_path)]) == 0
    written = sorted(path.name for path in tmp_path.glob('*.tex'))
    assert len(written) == len(render_tex.models()), 'one document per spec, none overwritten by a namesake'


# ---------------------------------------------------------------------------
# The component library under `examples/library/`, held to what its pages claim.
# ---------------------------------------------------------------------------


LIBRARY = EXAMPLES / 'library'
FRAGMENTS = {name: LIBRARY / f'{name}.yaml' for name in ('surface', 'generator', 'load')}
PATCH = LIBRARY / 'variants' / 'commitment.yaml'
PATCHED = override(merge(list(FRAGMENTS.values())), [PATCH])


@pytest.mark.parametrize('name', sorted(FRAGMENTS))
def test_every_fragment_loads_and_prints_on_its_own(name):
    """The unit a library ships is the unit somebody reviews, so each one is a spec."""
    assert to_markdown(to_spec(FRAGMENTS[name])), f'{name} rendered nothing'


@pytest.mark.parametrize('name', ['generator', 'load'])
def test_a_component_file_reads_the_surface_and_introduces_no_flow(name):
    spec = to_spec(FRAGMENTS[name])
    assert sorted(spec.given.variables) == ['Port_p'], 'the port flow is the one name a component file reads'
    assert 'Port_p' not in spec.variables, 'the surface introduces the flow, and a component file only reads it'


def test_the_library_composes_into_one_model():
    spec = merge(list(FRAGMENTS.values()))
    assert sorted(spec.variables) == ['Generator_p', 'Port_p'], 'the composition declares each column once'
    assert sorted(spec.constraints) == ['Bus_nodal_balance', 'Generator_injection', 'Load_withdrawal'], (
        'the composition carries every row family of every fragment, and no other'
    )
    assert not spec.given, 'each read is folded into the entry that introduces it'
    assert spec.objective is not None and spec.objective.expression == 'total_cost', (
        'the surface sets the objective on the sum the components add their cost to'
    )
    assert spec.expressions['total_cost'].expression == 'Generator_cost', 'the one priced fragment is the one term'


@pytest.mark.parametrize(
    'names',
    [
        pytest.param(('surface', 'load'), id='one component file'),
        pytest.param(('surface', 'generator', 'load'), id='the whole library'),
    ],
)
def test_the_balance_is_written_once_however_many_fragments_are_merged(names):
    merged = merge([FRAGMENTS[name] for name in names])
    surface = to_spec(FRAGMENTS['surface'])
    assert merged.constraints['Bus_nodal_balance'] == surface.constraints['Bus_nodal_balance'], (
        'a component file pins the flow at its own port, so merging leaves the balance as the surface wrote it'
    )


def test_the_variant_is_a_patch_rather_than_a_model():
    """Which is why `render_tex` skips `variants/`: nothing there loads on its own."""
    with pytest.raises(LanguageError):
        to_spec(PATCH)


def test_the_variant_patch_applies_to_the_composition():
    spec = to_spec(PATCHED)
    assert spec.variables['Generator_status'].domain == 'binary'
    assert spec.variables['Generator_p'].bounds.upper is None, 'the cap moves from the bound to a constraint'
    assert sorted(spec.constraints) == [
        'Bus_nodal_balance',
        'Generator_com_p_lower',
        'Generator_com_p_upper',
        'Generator_injection',
        'Load_withdrawal',
    ], 'the patch adds its two rows and removes none'


@pytest.mark.parametrize('fmt', list(FORMATS), ids=list(FORMATS))
def test_the_patched_model_prints_the_variant_math(fmt):
    """A patch is read by the loader through the spec it lands on, so what it declares prints like the rest."""
    printed = typeset(to_spec(PATCHED), fmt).replace(r'\_', '_')
    declared = ('Generator_status', 'Generator_p_min_pu', 'Generator_com_p_upper', 'Generator_com_p_lower')
    missing = [name for name in declared if name not in printed]
    assert not missing, f'the patch declares {missing}, and the typeset document does not name them'


def test_the_variant_needs_the_fragment_it_patches():
    """Picking commitment without the generator is a patch that lands on nothing, and it is refused at load."""
    without_generator = merge([FRAGMENTS['surface'], FRAGMENTS['load']])
    with pytest.raises(LanguageError, match="edits the variable 'Generator_p', which its base does not declare"):
        override(without_generator, [PATCH])


def test_every_variant_in_the_library_is_typeset_on_the_composed_page():
    """A patch prints only as the spec it lands on, so one with no tab is a patch nothing prints."""
    page = (gallery.PAGES / 'library' / 'composed.md').read_text()
    missing = [path.name for path in (LIBRARY / 'variants').glob('*.yaml') if f'=== "With {path.stem}"' not in page]
    assert not missing, f'the composed page gives {missing} no tab, so what they print is on no page'


# ---------------------------------------------------------------------------
# The headings the release workflow reads, and the release each one asks for.
# ---------------------------------------------------------------------------


PREAMBLE = '# Changelog\n\nProse the tool never reads.\n\n'
HISTORY = '## [0.0.0-alpha.126](https://example.org/compare) (2026-09-25)\n\n* an old line\n'
TAGS = {'v0.0.0-alpha.125', 'v0.0.0-alpha.126'}


def changelog(*blocks: str) -> str:
    return PREAMBLE + ''.join(blocks) + HISTORY


@pytest.mark.parametrize(
    ('text', 'tags', 'expected'),
    [
        pytest.param(changelog('## Upcoming version\n\n- a line\n\n'), TAGS, None, id='upcoming-only'),
        pytest.param(changelog(), TAGS, None, id='nothing-above-the-history'),
        pytest.param(changelog('## 0.1.0 (2026-10-01)\n\n- a line\n\n'), TAGS, '0.1.0', id='a-new-release'),
        pytest.param(
            changelog('## Upcoming version\n\n## 0.1.0 (2026-10-01)\n\n- a line\n\n'),
            TAGS,
            '0.1.0',
            id='a-new-release-under-an-empty-upcoming',
        ),
        pytest.param(changelog('## 0.1.0rc1 (2026-10-01)\n\n- a line\n\n'), TAGS, '0.1.0rc1', id='a-release-candidate'),
        pytest.param(
            changelog('## 0.1.0 (2026-10-01)\n\n- a line\n\n'), TAGS | {'v0.1.0'}, None, id='a-release-already-tagged'
        ),
        pytest.param(
            changelog('## 0.1.1 (2026-10-02)\n\n- b\n\n## 0.1.0 (2026-10-01)\n\n- a\n\n'),
            TAGS | {'v0.1.0'},
            '0.1.1',
            id='the-next-release-above-a-tagged-one',
        ),
    ],
)
def test_the_first_untagged_release_heading_is_the_release(text, tags, expected):
    assert pending(text, tags) == expected


@pytest.mark.parametrize(
    ('text', 'tags', 'message'),
    [
        pytest.param(
            changelog('## Unreleased\n\n- a line\n\n'), TAGS, 'neither "## Upcoming version"', id='another-name'
        ),
        pytest.param(changelog('## v0.1.0 (2026-10-01)\n\n- a\n\n'), TAGS, 'neither', id='a-v-before-the-version'),
        pytest.param(changelog('## 0.1 (2026-10-01)\n\n- a\n\n'), TAGS, 'neither', id='two-parts'),
        pytest.param(changelog('## 0.1.0-alpha.1 (2026-10-01)\n\n- a\n\n'), TAGS, 'neither', id='a-semver-pre'),
        pytest.param(changelog('## 0.1.0\n\n- a\n\n'), TAGS, 'neither', id='no-date'),
        pytest.param(changelog('## 0.1.0 (2026-13-01)\n\n- a\n\n'), TAGS, 'not a day', id='a-date-that-is-not-a-day'),
        pytest.param(changelog('## 0.1.0 (2026-10-01)\n\n'), TAGS, 'nothing under it', id='no-notes'),
        pytest.param(
            changelog('## 0.0.0a3 (2026-10-01)\n\n- a\n\n'), TAGS, 'not newer than', id='older-than-the-latest-tag'
        ),
        pytest.param(
            changelog('## 0.0.0a126 (2026-10-01)\n\n- a\n\n'),
            TAGS,
            'not newer than the latest tag, v0.0.0-alpha.126',
            id='the-latest-tag-in-the-other-spelling',
        ),
        pytest.param(
            changelog('## Upcoming version\n\n## Upcoming version\n\n'), TAGS, 'two "## Upcoming version"', id='two'
        ),
        pytest.param(PREAMBLE + '## Upcoming version\n\n- a\n', TAGS, 'no release heading', id='no-release-at-all'),
        pytest.param(changelog(), {'v0.0.0-alpha.125'}, 'release-please heading with no tag', id='untagged-history'),
    ],
)
def test_a_heading_the_workflow_cannot_release_is_refused(text, tags, message):
    with pytest.raises(ChangelogError, match=re.escape(message)):
        pending(text, tags)


@pytest.mark.parametrize(
    ('smaller', 'larger'),
    [
        pytest.param('v0.0.0-alpha.9', 'v0.0.0-alpha.10', id='the-alpha-counter-as-a-number'),
        pytest.param('v0.0.0-alpha.126', 'v0.0.0a127', id='both-spellings-of-an-alpha'),
        pytest.param('v0.1.0a1', 'v0.1.0b1', id='alpha-before-beta'),
        pytest.param('v0.1.0rc2', 'v0.1.0', id='a-candidate-before-the-release'),
        pytest.param('v0.9.0', 'v0.10.0', id='a-part-as-a-number'),
    ],
)
def test_tags_order_as_versions(smaller, larger):
    assert order(smaller) < order(larger)


def test_a_tag_that_is_not_a_version_is_ignored():
    assert order('docs-snapshot') is None, 'a stray tag neither blocks nor pins a release'


def test_the_notes_are_the_section_as_written():
    text = changelog('## 0.1.0 (2026-10-01)\n\n### Features\n\n- a line\n\n')
    assert notes(text, '0.1.0') == '### Features\n\n- a line\n', 'the release notes are the text under the heading'


def test_notes_for_a_version_with_no_heading_are_refused():
    with pytest.raises(ChangelogError, match=re.escape('no "## 0.2.0 (date)" heading')):
        notes(changelog(), '0.2.0')


def test_the_repository_changelog_is_one_the_workflow_can_read():
    """The workflow reads this file on every push to main, and a release PR puts a new heading on top of it."""
    text = PATH.read_text()
    history = {f'v{m["version"]}' for s in sections(text) if (m := LEGACY.fullmatch(s.heading))}
    assert history, 'the release-please history is still in the file'
    headings = {m['version'] for s in sections(text) if (m := RELEASE.fullmatch(s.heading))}
    released = pending(text, history)
    assert released is None or released in headings, 'the workflow releases nothing, or a version the file names'


BASE = changelog('## Upcoming version\n\n- an earlier line\n\n')
ADDED = changelog('## Upcoming version\n\n- an earlier line\n- this PR\n\n')


@pytest.mark.parametrize(
    ('title', 'text', 'owes'),
    [
        pytest.param('feat(language): a new thing', ADDED, False, id='a-feat-that-adds-its-line'),
        pytest.param('feat(language): a new thing', BASE, True, id='a-feat-that-adds-none'),
        pytest.param('fix: a bug', BASE, True, id='a-fix-that-adds-none'),
        pytest.param('docs: a page', BASE, True, id='a-docs-pr-that-adds-none'),
        pytest.param('revert: a change', BASE, True, id='a-revert-that-adds-none'),
        pytest.param('chore: a tidy', BASE, False, id='a-chore-owes-none'),
        pytest.param('ci: a workflow', BASE, False, id='a-ci-pr-owes-none'),
        pytest.param('test: a case', BASE, False, id='a-test-pr-owes-none'),
        pytest.param(
            'feat: a new thing',
            changelog('## Upcoming version\n\n- an earlier line, reworded\n\n'),
            False,
            id='a-reworded-line-counts',
        ),
        pytest.param(
            'feat: a new thing',
            changelog('## 0.1.0 (2026-10-01)\n\n- an earlier line\n- this PR\n\n'),
            True,
            id='a-line-outside-upcoming-does-not-count',
        ),
    ],
)
def test_a_pr_a_changelog_reader_wants_to_hear_about_adds_a_line(title, text, owes):
    assert (missing_entry(title, text, BASE) is not None) == owes


def test_a_pr_that_owes_a_line_is_told_the_way_out():
    reason = missing_entry('feat: a new thing', BASE, BASE)
    assert reason is not None
    assert 'under "## Upcoming version"' in reason, 'the message says where the line goes'
    assert 'the label "no changelog"' in reason, 'and how a PR that owes none says so'
