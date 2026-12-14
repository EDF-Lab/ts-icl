# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
from datetime import datetime
from pathlib import Path

# -- Path setup --------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

tsicl_path = str(ROOT_DIR / "src" / "tsicl")
print(tsicl_path)

about: dict[str, str] = {}
with open(ROOT_DIR / "src" / "tsicl" / "__about__.py", encoding="utf-8") as _f:
    exec(_f.read(), about)

project = "TS-ICL"
copyright = f"{datetime.now().year}, EDF"
author = "Etienne Le Naour (EDF), Tahar Nabil (EDF), Nicolas Vautier (EDF), Adrien Petralia (EDF)"
release = about.get("__version__", "0.2.1")

GITHUB_BRANCH = os.environ.get("TSICL_DOCS_BRANCH", "main")

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "autoapi.extension",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx_inline_tabs",
    "sphinxcontrib.mermaid",
    "sphinx_copybutton",
    "sphinx_design",
    "alabaster",
    "myst_parser",
    "nbsphinx",          # renders .ipynb files
    "nbsphinx_link",     # allows notebooks outside source root
    "sphinxcontrib.lightbox2",
]

templates_path = ["_templates"]
# Exclude build outputs and docs/src/ copies (rendered via docs/pages/*.nblink)
# and local working files that are not pages (the technical report sources, notes)
exclude_patterns = ["_build", "build", "src", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints",
                    "TS-ICL v1.5- Technical Report", "mps-support-plan.md"]

# Pre-executed notebooks are committed with outputs; never re-execute in CI
nbsphinx_execute = "never"

suppress_warnings = [
    "myst.header",
    "design.card_legacy",
]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_logo = "_static/logo-tsicl.jpeg"
html_favicon = "_static/logo-tsicl.jpeg"

autoapi_type = "python"
autoapi_dirs = [tsicl_path]
autoapi_ignore = [
    f"{tsicl_path}/model/*",
    "*__about__*",
]

autoapi_root = "autoapi"
autoapi_member_order = "groupwise"
autoapi_python_class_content = "class"
autoapi_own_page_level = "function"

autoapi_add_toctree_entry = True
autoapi_keep_files = True
autoapi_generate_api_docs = True

autoapi_options = [
    "members",             # Public members
    "undoc-members",       # Undocumented members
    "special-members",     # Special members (e.g., __init__)
    "inherited-members",   # Inherited members (e.g., parent class)
    "imported_members",    # Imported members
    "show-module-summary", # Module summary at the top of page
]

napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_param = True
napoleon_use_rtype = True

html_theme_options = {
    "header_links_before_dropdown": 6,
    "secondary_sidebar_items": {
        "**": ["page-toc"],
        "index": [],
    },
}

html_css_files = ["custom.css"]

html_sidebars = {"**": [], "autoapi/index": ["sidebar-nav-bs"]}

pygments_style = "sphinx"


# Unused: the README links to the notebooks and the LICENSE with absolute URLs (so that they work on PyPI),
# there are no relative links left to rewrite.
# def replace_licence_by_abs_path(content: str) -> str:
#     return content.replace("(LICENSE)", f"(https://github.com/EDF-Lab/ts-icl/blob/{GITHUB_BRANCH}/LICENSE)")
#
#
# def replace_nb_paths_by_abs_path(content: str) -> str:
#     return content.replace("(notebooks/", f"(https://github.com/EDF-Lab/ts-icl/blob/{GITHUB_BRANCH}/notebooks/")


def prepare_readme_cut_for_main_page(content: str) -> str:
    parts = content.split("## Installation", 1)
    if len(parts) > 1:
        content = "## Installation" + parts[1]
    # content = replace_licence_by_abs_path(content)
    # content = replace_nb_paths_by_abs_path(content)
    return content


def prepare_readme_cut_for_quickstart_page(content: str) -> str:
    # the page starts at the papers line of the README (title, logo and badges are on the main page)
    for marker in ("**Papers:", "**Paper:"):    # prefixes: the README may bold the whole line
        parts = content.split(marker, 1)
        if len(parts) > 1:
            content = "# Quickstart\n\n\n" + marker + parts[1]
            break
    # content = replace_licence_by_abs_path(content)
    # content = replace_nb_paths_by_abs_path(content)
    return content


def setup(app):
    """
    Auto-syncs Markdown files from the repository root to the Sphinx source directory
    before compilation. Enforces the 'Docs as Code' Mirror Architecture.
    """
    print("\n[Auto-Sync] Building documentation silently...")

    filename = "README.md"
    rm_path = ROOT_DIR / filename
    dst_rm_main_path = Path(app.srcdir) / filename
    dst_rm_quickstart_path = Path(app.srcdir) / "README_quickstart.md"

    content = rm_path.read_text(encoding="utf-8")

    main_content = prepare_readme_cut_for_main_page(content)
    quickstart_content = prepare_readme_cut_for_quickstart_page(content)

    for text, dst_path in ((main_content, dst_rm_main_path), (quickstart_content, dst_rm_quickstart_path)):
        dst_path.write_text(text, encoding="utf-8")
