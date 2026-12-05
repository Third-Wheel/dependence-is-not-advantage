#!/bin/sh
# Generate the API documentation in site/api from the package's docstrings.
# Needs the package and the docs extra: pip install -e ".[docs]"
set -e
cd "$(dirname "$0")/.."
rm -rf site/api
python -W ignore -m pdoc graph_dependence '!graph_dependence\..*' \
  --docformat numpy --no-show-source --no-search \
  --template-directory docs/templates \
  --favicon ../favicon.svg \
  -o site/api
echo "wrote site/api"
