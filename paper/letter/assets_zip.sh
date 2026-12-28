# bash assets_zip.sh: letter-assets.zip, all files of the letter (source, PDF, web page, figures as PDF and PNG, cover letter). Run build.sh first.
set -eu
cd "$(dirname "$0")"
bash overleaf.sh > /dev/null
T=$(mktemp -d); A="$T/letter"; mkdir -p "$A/figures"
unzip -q letter-overleaf.zip -d "$A/source"
cp letter.pdf letter.html cover_letter.txt "$A"
python3 -c "
s = open('letter.tex').read(); i = s.index(r'\begin{tikzpicture}'); e = r'\end{tikzpicture}'
print(r'\documentclass[10pt,border=2pt]{standalone}\usepackage[T1]{fontenc}\usepackage{times,tikz}\usetikzlibrary{positioning,arrows.meta}\begin{document}' + s[i:s.index(e) + len(e)] + r'\end{document}')" > "$T/fig1.tex"
(cd "$T" && pdflatex -interaction=nonstopmode -halt-on-error fig1.tex > /dev/null)
cp "$T/fig1.pdf" "$A/figures/figure1.pdf"; cp fig_real.pdf "$A/figures/figure2.pdf"; cp fig_saved.pdf "$A/figures/figure3.pdf"
for i in 1 2 3; do pdftoppm -r 600 -png -singlefile "$A/figures/figure$i.pdf" "$A/figures/figure$i"; done
rm -f letter-assets.zip; (cd "$T" && zip -qrX - letter) > letter-assets.zip
rm -r "$T"; unzip -l letter-assets.zip
