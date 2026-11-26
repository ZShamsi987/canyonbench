#!/bin/sh
# Build the CanyonBench-Trace poster (48 x 36 in): figures, PDF and previews.
#
#   ./build.sh            compile poster.tex with the figures already in figures/
#   ./build.sh figures    regenerate figures/*.pdf first (needs the data, see below)
#
# Figures need this repository's environment (matplotlib, numpy, Pillow, scipy) and
#   DATA      a checkout of https://github.com/ZShamsi987/canyonbench-data
# Previews need macOS sips (PNG) and Pillow (JPEG).
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
LATEX=${LATEX:-xelatex}   # not lualatex: LuaTeX 1.24 damaged an image stream here

if [ "$1" = "figures" ]; then
  : "${DATA:?set DATA to a canyonbench-data checkout}"
  "$PY" scripts/fig_ladder.py   "$DATA/followup/figure_inputs/site_0115" figures/fig_ladder.pdf
  "$PY" scripts/fig_removal.py  "$DATA" figures/fig_removal.pdf
  "$PY" scripts/fig_finding1.py figures/fig_finding1.pdf
  "$PY" scripts/fig_finding2.py "$DATA/followup/analysis/bands_indexing_context.json" figures/fig_finding2.pdf
  "$PY" scripts/fig_finding3.py figures/fig_finding3.pdf
  "$PY" scripts/fig_restson.py  "$DATA" figures/fig_restson.pdf
fi

# two passes: the page-anchored TikZ layout reads positions from the .aux file
"$LATEX" -interaction=nonstopmode -halt-on-error poster.tex >/dev/null
"$LATEX" -interaction=nonstopmode -halt-on-error poster.tex >/dev/null
grep "POSTER natural height" poster.log

if command -v sips >/dev/null 2>&1; then
  sips -s format png poster.pdf --out poster.png >/dev/null          # 72 dpi: 3456 x 2592
  "$PY" -c "from PIL import Image; im = Image.open('poster.png').convert('RGB'); \
im.resize((1800, round(1800 * im.height / im.width)), Image.LANCZOS).save('poster_preview.jpg', quality=88)"
fi
