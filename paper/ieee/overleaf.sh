# bash overleaf.sh: paper-overleaf.zip, everything Overleaf needs (New Project -> Upload Project). Run build.sh first.
# All files lie flat; the labels each document needs from the other are written by refs-main.tex and refs-supplementary.tex.
set -eu
cd "$(dirname "$0")"
T=$(mktemp -d)
python3 - "$T" <<'P'
import os, re, shutil, sys
T = sys.argv[1]; seen = {}
WHERE = ('.', 'figures', '../../supplementary/dfe_study/paper')
def find(x):
    q = next(p for p in (os.path.normpath(os.path.join(d, x)) for d in WHERE) if os.path.isfile(p)); n = os.path.basename(q)
    assert seen.setdefault(n, q) == q, f'two files are called {n}: {seen[n]}, {q}'
    return q, n
def flat(t):
    t = t.replace('\\dfedir/', '../../supplementary/dfe_study/paper/')
    def sub(m):
        q, n = find(m[2])
        if n.endswith('.tex'): open(os.path.join(T, n), 'w').write(flat(open(q).read()))
        else: shutil.copy(q, T)
        return m[1] + n + m[3]
    t = re.sub(r'(\\includegraphics(?:\[[^]]*\])?\{)([^}#]+)(\})', sub, t)
    t = re.sub(r'(\\input\{)([^}#]+)(\})', sub, t)
    return re.sub(r'(\\csname @@input\\endcsname )(\S+)( )', sub, t)
for d, o in (('main', 'supplementary'), ('supplementary', 'main')):
    t = flat(open(d + '.tex').read()); a = re.findall(r'^\\newlabel\{.*$', open(o + '.aux').read(), re.M); assert a
    t, k = re.subn(r'(\\externaldocument(?:\[[^]]*\])?\{)' + o + r'\}', lambda m: '\\input{refs-' + o + '.tex}\n' + m[1] + 'refs-' + o + '}', t); assert k == 1, k
    open(os.path.join(T, d + '.tex'), 'w').write(t)
    open(os.path.join(T, 'refs-' + o + '.tex'), 'w').write('% labels of ' + o + '.tex, written by overleaf.sh\n\\begin{filecontents*}[overwrite]{refs-' + o + '.aux}\n\\relax\n' + '\n'.join(a) + '\n\\end{filecontents*}\n')
shutil.copy('refs.bib', T)
P
rm -f paper-overleaf.zip; (cd "$T" && zip -qX - *) > paper-overleaf.zip
rm -r "$T"; unzip -l paper-overleaf.zip | tail -1
