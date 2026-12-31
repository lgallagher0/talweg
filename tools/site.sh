#!/bin/sh
# Builds the project site into build/site. The first time:
#   python3 -m venv ~/.cache/talweg/site-venv
#   ~/.cache/talweg/site-venv/bin/pip install -r site/requirements.txt
# To look at it: python3 -m http.server -d build/site
set -eu
cd "$(dirname "$0")/.."
sphinx=${SPHINX_BUILD:-$HOME/.cache/talweg/site-venv/bin/sphinx-build}
rm -rf build/site
exec "$sphinx" -E -W --keep-going -d build/site-cache site build/site
