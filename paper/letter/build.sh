set -eu
cd "$(dirname "$0")"
${PYTHON:-python3} assets.py
pdflatex -interaction=nonstopmode -halt-on-error letter.tex > letter.build || { tail -20 letter.build; exit 1; }
bibtex letter > /dev/null
for i in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error letter.tex > letter.build; done
grep -E "Overfull|undefined|Output written" letter.build || true
${PYTHON:-python3} build_html.py
