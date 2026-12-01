"""Sphinx configuration for the ChronoProp website (Shibuya theme, pages from notebooks)."""
import os
import sys

sys.path.insert(0, os.path.abspath('..'))

project = 'ChronoProp'
author = 'Michalis Pagkalos'
copyright = '2026, Michalis Pagkalos and Panayiota Poirazi'

extensions = ['myst_nb', 'sphinx.ext.autodoc', 'sphinx.ext.napoleon',
              'sphinx.ext.viewcode', 'sphinx_copybutton', 'sphinx_design']
myst_enable_extensions = ['attrs_inline', 'colon_fence', 'dollarmath']
nb_execution_mode = 'off'            # pages show the outputs stored in the notebooks
exclude_patterns = ['_build', 'jupyter_execute', '**.ipynb_checkpoints', 'install.md']

html_theme = 'shibuya'
html_theme_options = {
    'accent_color': 'indigo',
    'github_url': 'https://github.com/Poirazi-Lab/chronoprop',   # live at launch
    'nav_links': [
        {'title': 'Tutorials', 'url': 'tutorials/index'},
        {'title': 'Reproduce figures', 'url': 'reproduce'},
        {'title': 'Run locally', 'url': 'run_locally'},
        {'title': 'API', 'url': 'api'},
        {'title': 'Cite', 'url': 'cite'},
    ],
}
html_title = 'ChronoProp'
html_scaled_image_link = False
html_favicon = '_static/favicon.svg'
html_static_path = ['_static']
templates_path = ['_templates']
html_baseurl = 'https://poirazi-lab.github.io/chronoprop/'
html_css_files = ['custom.css']
html_js_files = ['nav-pill.js', 'theme-toggle.js', 'external-links.js']
autodoc_member_order = 'bysource'
toc_object_entries = False        # 'On this page' lists sections and modules only
autodoc_typehints = 'description'
autodoc_inherit_docstrings = False

COLAB_BADGE = '<img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg" />'


def local_colab_badge(app, pagename, templatename, context, doctree):
    if COLAB_BADGE in context.get('body', ''):
        local = f'<img alt="Open In Colab" src="{context["pathto"]("_static/colab-badge.svg", 1)}" width="117" height="20" />'
        context['body'] = context['body'].replace(COLAB_BADGE, local)


def setup(app):
    app.connect('html-page-context', local_colab_badge)
