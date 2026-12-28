# bash overleaf.sh: letter-overleaf.zip, everything Overleaf needs (New Project -> Upload Project). Run build.sh first.
set -eu
cd "$(dirname "$0")"
T=$(mktemp -d)
cp values.tex fig_real.pdf fig_saved.pdf "$T"
cat letter.bib ../ieee/refs.bib | python3 -c "
import re, sys
c = {k.strip() for g in re.findall(r'\\\\cite\{([^}]*)\}', open('letter.tex').read()) for k in g.split(',')}; e = {}
for b in re.split(r'\n(?=@)', '\n' + sys.stdin.read()):
    k = re.match(r'@\w+\{([^,\s]+),', b)
    if k and k[1] in c: e.setdefault(k[1], b.strip())
assert set(e) == c, c - set(e)
print('\n\n'.join(e.values()))" > "$T/letter.bib"
sed 's|\\bibliography{letter,../ieee/refs}|\\bibliography{letter}|' letter.tex > "$T/main.tex"
grep -q 'bibliography{letter}' "$T/main.tex"
rm -f letter-overleaf.zip; (cd "$T" && zip -qX - main.tex letter.bib values.tex fig_real.pdf fig_saved.pdf) > letter-overleaf.zip
rm -r "$T"; unzip -l letter-overleaf.zip
