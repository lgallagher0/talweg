"""The project site. tools/site.sh builds it into build/site.

Pages that exist only here are in this folder. The guide is docs/, through the link
guide/, and parts of README.md are included. Links in both are written for GitHub, so
they are changed here: to the page of the site that has the text, else to the
repository."""

import pathlib
import posixpath
import re
import shutil

from sphinx.util import logging

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPOSITORY = 'https://github.com/lgallagher0/talweg'
README_PAGES = {'': '/overview.md', '#license': '/about.md'}  # Others: overview.md.

project = 'slop'
author = 'Liam Gallagher'
copyright = '2026, Liam Gallagher'  # pylint: disable=redefined-builtin
extensions = ['myst_parser', 'sphinx_design']
guide = ['problems', 'methods', 'benchmarks', 'internals']
include_patterns = ['*.md', *(f'guide/{name}.md' for name in guide)]
myst_enable_extensions = ['colon_fence', 'dollarmath']
myst_fence_as_directive = ['math']
myst_heading_anchors = 3
highlight_language = 'none'

html_theme = 'furo'
html_title = 'slop'
html_static_path = ['static']
html_css_files = ['site.css']
html_js_files = ['viewer.js', 'wheel-rows.js', 'wheel.js']
html_show_sourcelink = html_copy_source = False


def relink(text, folder):
  """`text` from a file in `folder` of the repository, with links for the site."""

  def change(match):
    path, anchor = match['path'], match['anchor'] or ''
    if ':' in path:
      return match[0]
    target = posixpath.normpath(posixpath.join(folder, path))
    if not (ROOT / target).exists():
      logging.getLogger(__name__).warning('%s: no file %s', folder or '.', path)
    if target == 'README.md':
      page = README_PAGES.get(anchor, '/overview.md')
    elif target == 'site/overview.md':
      page = '/overview.md'
    elif target in [f'docs/{name}.md' for name in guide] or target.startswith(
        'docs/pictures/'):
      page = '/guide' + target.removeprefix('docs')
    else:
      kind = 'tree' if (ROOT / target).is_dir() else 'blob'
      page = f'{REPOSITORY}/{kind}/main/{target}'
    return f']({page}{anchor})'

  text = re.sub('<!--.*?-->\n*', '', text, flags=re.DOTALL)
  parts = re.split(r'(^```.*?^```$)', text, flags=re.DOTALL | re.MULTILINE)
  parts[::2] = [re.sub(r'\]\((?P<path>[^)#\s]+)(?P<anchor>#[^)\s]*)?\)', change, p)
                for p in parts[::2]]
  return ''.join(parts)


def read_guide(app, docname, content):
  del app
  if docname.startswith('guide/'):
    content[0] = relink(content[0], 'docs')


def read_readme(app, path, parent, content):
  del app, parent
  if path.name == 'README.md':
    content[0] = relink(content[0], '')


def copy_viewer(app, error):
  if not error:
    shutil.copytree(ROOT / 'visuals', pathlib.Path(app.outdir) / 'visuals',
                    ignore=shutil.ignore_patterns('make.py', 'pictures', '__pycache__'),
                    dirs_exist_ok=True)


def setup(app):
  app.connect('source-read', read_guide)
  app.connect('include-read', read_readme)
  app.connect('build-finished', copy_viewer)
