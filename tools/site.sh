#!/bin/sh
# Builds the project site into build/site. The first time:
#   python3 -m venv ~/.cache/slop/site-venv
#   ~/.cache/slop/site-venv/bin/pip install -r site/requirements.txt
# To look at it: python3 -m http.server -d build/site
set -eu
cd "$(dirname "$0")/.."
sphinx=${SPHINX_BUILD:-$HOME/.cache/slop/site-venv/bin/sphinx-build}
# GitHub says that a workflow is no valid YAML only once it is published.
"$(dirname "$(command -v "$sphinx")")/python" -c '
import sys, yaml
for path in sys.argv[1:]:
  yaml.safe_load(open(path))' .github/workflows/*.yml
rm -rf build/site
exec "$sphinx" -E -W --keep-going -d build/site-cache site build/site
