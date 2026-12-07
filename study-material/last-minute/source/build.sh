#!/bin/bash
# Build the two revision PDFs from their Markdown sources.
# Requires: pandoc >= 3.1, XeLaTeX, Inter font (/usr/share/fonts/opentype/inter), frame.lua, pdf-header.tex
# Usage: ./build.sh            (builds both and checks page counts)
set -e
cd "$(dirname "$0")"
build() { # md pdf cols fontsize expected_pages
  tmp=$(mktemp --suffix=.tex); echo "\\def\\NCOLS{$3}" > "$tmp"; echo "\\input{$(pwd)/pdf-header.tex}" >> "$tmp"
  if [ "$3" = "2" ]; then M="-V geometry:margin=1.15cm -V geometry:top=1.0cm -V geometry:bottom=1.25cm"; else M="-V geometry:margin=1.9cm -V geometry:bottom=2.0cm"; fi
  pandoc "$1" -f markdown+tex_math_dollars+pipe_tables -o "$2" --pdf-engine=xelatex \
    --lua-filter=frame.lua -M cols=$3 -H "$tmp" -V documentclass=article -V classoption=a4paper \
    -V fontsize=$4 -V fontfamily=etoolbox $M --columns=30
  rm -f "$tmp"
  pages=$(pdfinfo "$2" | awk '/^Pages:/{print $2}'); size=$(pdfinfo "$2" | awk '/^Page size:/{print $3"x"$5}')
  echo "$2: $pages pages, $size pt"
  [ "$pages" = "$5" ] || { echo "ERROR: expected $5 pages"; exit 1; }
}
build LLM_Two_Page_Final_Revision.md LLM_Two_Page_Final_Revision.pdf 2 8.8pt 2
build LLM_One_Day_Crash_Course.md   LLM_One_Day_Crash_Course.pdf   1 10pt  3
