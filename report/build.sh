#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p output/pdf
if [ -n "${TECTONIC_BIN:-}" ]; then
  "$TECTONIC_BIN" main.tex --outdir output/pdf --keep-logs --keep-intermediates
elif command -v tectonic >/dev/null 2>&1; then
  tectonic main.tex --outdir output/pdf --keep-logs --keep-intermediates
elif command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=output/pdf main.tex
else
  printf '%s\n' 'Install Tectonic or latexmk, or upload this folder to Overleaf with main.tex as the main document.' >&2
  exit 1
fi
cp output/pdf/main.pdf tool_aware_routing_report_draft.pdf
