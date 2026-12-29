"""letter.html, one self-contained web page, from letter.tex, values.tex, letter.bbl and fig_real.pdf.
Run by build.sh. The page is generated: edit letter.tex, not letter.html. `--check` tells whether it is current.
The flow diagram is redrawn below as SVG; if its TikZ source changes, the build stops until the SVG is updated."""
import hashlib, html, re, subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent
tex, bbl = (H / 'letter.tex').read_text(), (H / 'letter.bbl').read_text()
macros = {}
for m in re.finditer(r'\\newcommand\{\\(\w+)\}\{', (H / 'values.tex').read_text()):   # values may hold braces
    src, i, d = m.string, m.end(), 1
    while d:
        d += {'{': 1, '}': -1}.get(src[i], 0); i += 1
    macros[m.group(1)] = src[m.end():i - 1]
tex = re.sub(r'\\(v[A-Z]\w*)(\{\})?', lambda m: macros[m.group(1)], tex)
TIKZ = '7d650448b2af3b44'
scene, tikz = re.findall(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}', tex, re.S)   # the page shows setup.svg for the scene
if hashlib.sha256(tikz.encode()).hexdigest()[:16] != TIKZ:
    raise SystemExit('the TikZ diagram changed: update FLOW and TIKZ in build_html.py (new value %s)' % hashlib.sha256(tikz.encode()).hexdigest()[:16])
keys = re.findall(r'\\bibitem\{(\w+)\}', bbl)
MATH = {r'\nu': '<i>ν</i>', r'\tau': '<i>τ</i>', r'\lambda': '<i>λ</i>', r'\Delta f': 'Δ<i>f</i>', r'p(\mathbf{x})': '<i>p</i>(<b>x</b>)', r'\mathbf{x}_k': '<b>x</b><sub><i>k</i></sub>', 'r_{l,k}': '<i>r</i><sub><i>l</i>,<i>k</i></sub>', r'^\dagger': '<sup>†</sup>', r'^\ddagger': '<sup>‡</sup>', '-3': '−3', '-1': '−1', r'V_{\mathrm{go}}': '<i>V</i><sub>go</sub>', r'V_{\mathrm{skip}}': '<i>V</i><sub>skip</sub>', 'V=0': '<i>V</i> = 0', r'V=\lambda': '<i>V</i> = <i>λ</i>', r'\Delta P_k': 'Δ<i>P</i><sub><i>k</i></sub>', r'\Delta C_k': 'Δ<i>C</i><sub><i>k</i></sub>', r'\lambda\Delta P_k&gt;\Delta C_k': '<i>λ</i>Δ<i>P</i><sub><i>k</i></sub> &gt; Δ<i>C</i><sub><i>k</i></sub>', r'\lambda\Delta P_k-\Delta C_k': '<i>λ</i>Δ<i>P</i><sub><i>k</i></sub> − Δ<i>C</i><sub><i>k</i></sub>', '-10': '−10', '-1.64': '−1.64', r'p(\mathbf{x})&gt;c/\lambda': '<i>p</i>(<b>x</b>) &gt; <i>c</i>/<i>λ</i>'}
# formula in letter.tex -> MathML; the build stops if the source changes
EQS = {
  'link': ('y_{l,k}=h_k s_{l,k}+10^{-\\mathrm{SIR}/20}g_k r_{l,k} b_{l,k}+w_{l,k} ,',
    '<msub><mi>y</mi><mrow><mi>l</mi><mo>,</mo><mi>k</mi></mrow></msub><mo>=</mo><msub><mi>h</mi><mrow><mi>k</mi></mrow></msub><msub><mi>s</mi><mrow><mi>l</mi><mo>,</mo><mi>k</mi></mrow></msub><mo>+</mo><msup><mn>10</mn><mrow><mo>−</mo><mi mathvariant="normal">SIR</mi><mo>/</mo><mn>20</mn></mrow></msup><msub><mi>g</mi><mrow><mi>k</mi></mrow></msub><msub><mi>r</mi><mrow><mi>l</mi><mo>,</mo><mi>k</mi></mrow></msub><msub><mi>b</mi><mrow><mi>l</mi><mo>,</mo><mi>k</mi></mrow></msub><mo>+</mo><msub><mi>w</mi><mrow><mi>l</mi><mo>,</mo><mi>k</mi></mrow></msub>'),
  'rot': ('r_{l,k}=e^{\\,j2\\pi(\\nu t_l-k\\Delta f\\tau)} ,',
    '<msub><mi>r</mi><mrow><mi>l</mi><mo>,</mo><mi>k</mi></mrow></msub><mo>=</mo><msup><mi>e</mi><mrow><mi>j</mi><mn>2</mn><mi>π</mi><mo>(</mo><mi>ν</mi><msub><mi>t</mi><mrow><mi>l</mi></mrow></msub><mo>−</mo><mi>k</mi><mi mathvariant="normal">Δ</mi><mi>f</mi><mi>τ</mi><mo>)</mo></mrow></msup>'),
  'cost': ('J=\\mathrm{E}[C]+\\lambda\\,\\mathrm{E}[L] ,',
    '<mi>J</mi><mo>=</mo><mi mathvariant="normal">E</mi><mo>[</mo><mi>C</mi><mo>]</mo><mo>+</mo><mi>λ</mi><mi mathvariant="normal">E</mi><mo>[</mo><mi>L</mi><mo>]</mo>'),
  'bell': ('V_k(\\mathbf{x}_k)=\\min\\bigl\\{c_k+\\mathrm{E}[V_{\\mathrm{go}}\\,|\\,\\mathbf{x}_k],\\ \\mathrm{E}[V_{\\mathrm{skip}}\\,|\\,\\mathbf{x}_k]\\bigr\\} ,',
    '<msub><mi>V</mi><mi>k</mi></msub><mo>(</mo><msub><mi mathvariant="bold">x</mi><mi>k</mi></msub><mo>)</mo><mo>=</mo><mi>min</mi><mo>&#123;</mo><msub><mi>c</mi><mi>k</mi></msub><mo>+</mo><mi mathvariant="normal">E</mi><mo>[</mo><msub><mi>V</mi><mi mathvariant="normal">go</mi></msub><mo>|</mo><msub><mi mathvariant="bold">x</mi><mi>k</mi></msub><mo>]</mo><mo>,</mo><mspace width="0.4em"/><mi mathvariant="normal">E</mi><mo>[</mo><msub><mi>V</mi><mi mathvariant="normal">skip</mi></msub><mo>|</mo><msub><mi mathvariant="bold">x</mi><mi>k</mi></msub><mo>]</mo><mo>&#125;</mo>'),
  'net': ('\\mathbf{v}_k^{\\mathsf T}\\tanh(\\mathbf{W}_k\\mathbf{x}_k+\\mathbf{b}_k)+d_k>t_k ,',
    '<msubsup><mi mathvariant="bold">v</mi><mi>k</mi><mi mathvariant="normal">T</mi></msubsup><mi>tanh</mi><mo>(</mo><msub><mi mathvariant="bold">W</mi><mi>k</mi></msub><msub><mi mathvariant="bold">x</mi><mi>k</mi></msub><mo>+</mo><msub><mi mathvariant="bold">b</mi><mi>k</mi></msub><mo>)</mo><mo>+</mo><msub><mi>d</mi><mi>k</mi></msub><mo>&gt;</mo><msub><mi>t</mi><mi>k</mi></msub>'),
}
for k_, (s_, h_) in EQS.items(): EQS[k_] = (s_, re.sub(r'<mi mathvariant="bold">(\w)</mi>', lambda m: f'<mi>{dict(x="𝐱", v="𝐯", W="𝐖", b="𝐛")[m[1]]}</mi>', h_))          # browsers ignore mathvariant=bold
def math(m):
    s = m.group(1)
    if s in MATH: return MATH[s]
    q = re.fullmatch(r'([A-Za-z])(?:_([a-z]))?', s)
    if not q: raise SystemExit('unknown formula: ' + s)
    return f'<i>{q[1]}</i>' + (f'<sub><i>{q[2]}</i></sub>' if q[2] else '')
def cite(m):
    return ', '.join(f'<a class="cite" href="#ref-{k}">[{keys.index(k) + 1}]</a>' for k in m.group(1).split(','))
def inline(s):
    s = html.escape(s, quote=False).replace('&amp;', '&')
    for a, b in ((r'\%', '%'), (r'\,', '\u202f'), ('~', '\u00a0'), (r'{\"o}', 'ö'), (r'{\c{s}}', 'ş'), ('---', '—'), ('--', '–'), ('``', '“'), ("''", '”'), ("'", '’'), (r'\noindent', ''), (r'\newblock', ''), (r'\textmu s', 'µs'), (r'\textmu', 'µ')): s = s.replace(a, b)
    s = re.sub(r'\\cite\{([^}]*)\}', cite, s)
    s = re.sub(r'Fig\.\u00a0\\ref\{fig:(\w+)\}', lambda m: f'<a href="#fig-{m[1]}">Fig.\u00a0{FIGS.index(m[1]) + 1}</a>', s)
    s = re.sub(r'\(\\ref\{eq:(\w+)\}\)', lambda m: f'<a href="#eq-{m[1]}">({[*EQS].index(m[1]) + 1})</a>', s)
    s = s.replace('Table\u00a0\\ref{tab:main}', '<a href="#tab-main">Table\u00a0I</a>')
    s = re.sub(r'\$([^$]+)\$', math, s)
    s = re.sub(r'\\(?:emph|textit)\{([^{}]*)\}', r'<em>\1</em>', s); s = re.sub(r'\\textbf\{([^{}]*)\}', r'<strong>\1</strong>', s)
    s = re.sub(r'\\url\{([^}]*)\}|(?<!["=])(https://[^\s,<]+[^\s,<.])', lambda m: '<a href="{0}">{0}</a>'.format(m[1] or m[2]), s)
    s = re.sub(r'(\d+)\u202f(\d{3})', '<span class="num">\\1\u202f\\2</span>', s)      # never split 40 000 over two lines
    return re.sub(r'[ \n\t]+', ' ', re.sub(r'\{([^{}\\]*)\}', r'\1', s)).strip()
def box(x, y, a, b=''):
    t = f'<text x="{x + 75}" y="{y + (32 if not b else 24)}">{a}</text>' + (f'<text x="{x + 75}" y="{y + 42}">{b}</text>' if b else '')
    return f'<rect class="b" x="{x}" y="{y}" width="150" height="54" rx="8"/>' + t
def q(x, y, n): return f'<circle class="q" cx="{x}" cy="{y}" r="13"/><text class="n" x="{x}" y="{y + 5}">{n}</text>'
FLOW = ('<svg class="flow" viewBox="0 0 640 236" role="img" aria-label="Flow of the receiver. Simple stage, question 1, first part of the decoder, question 2, rest of the decoder and checksum. If the checksum fails, question 3 leads to a joint attempt, question 4, first part of the decoder, question 5, rest of the decoder and checksum. If that fails, in NB-IoT only, question 6 leads back to a new joint attempt.">'
  '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs>'
  + ''.join(f'<path class="l" d="{d}" marker-end="url(#ar)"{" stroke-dasharray=" + chr(34) + "6 5" + chr(34) if d.startswith("M560 169") else ""}/>' for d in ('M155 32H244', 'M395 32H484', 'M155 142H244', 'M395 142H484', 'M560 59V87H80V114', 'M560 169V215H80V170'))
  + box(5, 5, 'Simple stage') + box(245, 5, 'Decoder,', 'first part') + box(485, 5, 'Decoder, rest,', 'and checksum')
  + box(5, 115, 'Joint attempt') + box(245, 115, 'Decoder,', 'first part') + box(485, 115, 'Decoder, rest,', 'and checksum')
  + q(198, 32, 1) + q(438, 32, 2) + q(320, 87, 3) + q(198, 142, 4) + q(438, 142, 5) + q(320, 215, 6) + '</svg>')
FIGS = re.findall(r'\\label\{fig:(\w+)\}', tex)
ALT = dict(real='Two charts of the correct packets in percent for RedCap and NB-IoT. Left: against the signal-to-interference ratio. The simple receiver falls to about a third under strong interference; full receiver and network stay together above 70 percent. Right: against the time offset of the other cell. Without the correction the full receiver loses most of its gain by 2 microseconds; with it the curve stays flat up to the cyclic prefix.',
  saved='Three charts of the clock cycles for RedCap and NB-IoT. Left: cycles in percent of the full receiver if the networks decide at one kind of place, at two, or everywhere. The inside-decoder-only NB-IoT comparison is unavailable at matched delivery. Before decoding with before the joint attempt comes close to everywhere in RedCap, inside the decoder with before the joint attempts in NB-IoT. Middle: cycles saved against the signal-to-interference ratio, flat between 54 and 58 percent for RedCap, rising from 37 to 61 percent for NB-IoT. Right: cycles saved against packets lost for RedCap; the networks lie above the linear, information and decoder rules.')
# The web page shows this larger version of the scene in Fig. 1. Its numbers must match values.tex.
setup = (H / 'setup.svg').read_text().strip()
v = lambda k: macros['v' + k]
plain = re.sub(r'<[^>]+>', '', setup)
for want in (f"{v('RcGainMin')} to {v('RcGainMax')} more", f"{v('RcSaveMin')} to {v('RcSaveMax')}% less"):
    if want not in plain: raise SystemExit('setup.svg does not match values.tex: ' + want)
if not float(v('RcLostMax')) <= .2 or not float(v('WasteMin')) > 50: raise SystemExit('setup.svg: check the lost packets and the wasted half')
def figure(m):
    s = m.group(0); cap = re.search(r'\\caption\{(.*)\}\\label\{fig:(\w+)\}', s, re.S); n = FIGS.index(cap[2]) + 1
    if n == 1: body = f'<div class="frame wide">{setup}</div>' + FLOW
    else:
        svg = subprocess.run(['pdftocairo', '-svg', str(H / f'fig_{cap[2]}.pdf'), '-'], capture_output=True, text=True, check=True).stdout
        svg = re.sub(r'<\?xml.*?\?>\s*', '', svg); svg = re.sub(r'(<svg[^>]*?) width="[^"]*" height="[^"]*"', r'\1 role="img" aria-label="' + ALT[cap[2]] + r'"', svg, count=1)
        svg = re.sub(r'(id="|href="#|url\(#)', lambda q: q[1] + cap[2] + '-', svg)                                   # two charts on one page: keep their glyph names apart
        body = f'<div class="frame{" wide" if cap[2] == "saved" else ""}">{svg.strip()}</div>'
    return f'\n\n@@<figure id="fig-{cap[2]}">{body}<figcaption><b>Fig. {n}.</b> {inline(cap[1])}</figcaption></figure>\n\n'
def table(m):
    s = m.group(0); body = s[s.index(r'\midrule'):s.index(r'\bottomrule')]; rows = []
    for r in re.split(r'\\\\', body):
        r = r.replace(r'\midrule', '').strip()
        if not r: continue
        g = re.match(r'\\multicolumn\{13\}\{@\{\}l\}\{\\emph\{(.*?)\}\}', r)
        if g: rows.append(f'<tr class="group"><th colspan="13" scope="colgroup">{g[1]}</th></tr>'); continue
        c = [inline(x) for x in r.split('&')]; assert len(c) == 13, r
        rows.append(f'<tr><th scope="row">{c[0]}</th>' + ''.join(f'<td{" class=net" if i in (2, 9) else ""}>{x}</td>' for i, x in enumerate(c[1:])) + '</tr>')
    note = inline(re.search(r'\\footnotesize (.*?)\n\\end\{table\*\}', s, re.S)[1]); cap = inline(re.search(r'\\caption\{(.*?)\}\\label', s)[1])
    return ('\n\n@@<div id="tab-main"><p class="cap"><b>Table I.</b> ' + cap + '</p><div class="scroll" tabindex="0"><table><thead><tr><th rowspan="2" scope="col">Channel</th><th colspan="3" scope="colgroup">Correct packets (%)</th><th colspan="8" scope="colgroup">Clock cycles (millions)</th><th rowspan="2" scope="col">Saved by network (%)</th></tr><tr>'
      + ''.join(f'<th scope="col">{x}</th>' for x in ('Simple', 'Full', 'Network', 'Simple', 'Full', 'Decoder<sup>†</sup>', 'One number<sup>†</sup>', 'Information<sup>†</sup>', 'Linear<sup>†</sup>', 'Network', 'Perfect')) + '</tr></thead><tbody>' + ''.join(rows) + f'</tbody></table></div><p class="note">{note}</p></div>\n\n')
body = tex[tex.index(r'\section{Introduction}'):tex.index(r'\bibliographystyle')]
assert re.findall(r'\\begin\{equation\}\n(.*?)\\label\{eq:(\w+)\}', body, re.S) == [(v[0], k) for k, v in EQS.items()]
body = re.sub(r'\\begin\{figure\*?\}.*?\\end\{figure\*?\}', figure, body, flags=re.S); body = re.sub(r'\\begin\{table\*\}.*?\\end\{table\*\}', table, body, flags=re.S)
body = re.sub(r'\\begin\{equation\}.*?\\label\{eq:(\w+)\}\s*\\end\{equation\}', lambda m: f'\n\n@@<div class="eq" id="eq-{m[1]}"><math display="block">{EQS[m[1]][1]}</math><span>({[*EQS].index(m[1]) + 1})</span></div>\n\n', body, flags=re.S)
body = re.sub(r'\\begin\{itemize\}(.*?)\\end\{itemize\}', lambda m: '\n\n@@<ul>' + ''.join(f'<li>{inline(x)}</li>' for x in m[1].split(r'\item')[1:]) + '</ul>\n\n', body, flags=re.S)
body = re.sub(r'\\IEEEPARstart\{(\w)\}\{(.*?)\}', r'\1\2', body); body = re.sub(r'(\\section\*?\{[^}]*\})', r'\n\n\1\n\n', body)
out, toc = [], []
ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII']
for p in re.split(r'\n\s*\n', body):
    p = p.strip()
    if not p: continue
    if p.startswith('@@'): out.append(p[2:]); continue
    m = re.fullmatch(r'\\section(\*?)\{(.*)\}', p)
    if m:
        i = re.sub(r'\W+', '-', m[2].lower()); toc.append(f'<li><a href="#{i}">{m[2]}</a></li>')
        out.append(f'<h2 id="{i}">' + ('' if m[1] else f'<span>{ROMAN[len([1 for x in out if "<h2" in x])]}.</span> ') + f'{m[2]}</h2>'); continue
    m = re.match(r'\\subsubsection\*\{(.*?)\}\s*', p)
    if m: out.append(f'<h3>{inline(m[1])}</h3>'); p = p[m.end():]
    if p: out.append(f'<p>{inline(p)}</p>')
title = re.sub(r'\\\\\n?', ' ', re.search(r'\\title\{(.*?)\}\n', tex)[1])
abstract = inline(re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', tex, re.S)[1]); words = inline(re.search(r'\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}', tex, re.S)[1])
thanks = inline(re.search(r'\\thanks\{(.*)\}\}', tex)[1]); thanks = re.sub(r'([\w.]+@[\w.]+\w)', r'<a href="mailto:\1">\1</a>', thanks)
status = inline(re.search(r'\\markboth\{(.*?)\}', tex)[1])
refs, last = [], ''
for k, t in re.findall(r'\\bibitem\{(\w+)\}\n(.*?)(?=\n\\bibitem|\n\n\\end|\n\\end)', bbl, re.S):
    t = inline(t.replace('{3GPP}, ``{E-', '3GPP, ``{E-')); a = t.split(', “')[0]
    if a.startswith('—'): t = t.replace(a, last, 1)      # name the author again instead of a dash
    else: last = a
    t = re.sub(r'doi: (10\.\S+?)\.$', r'doi: <a href="https://doi.org/\1">\1</a>.', t)
    refs.append(f'<li id="ref-{k}">{t}</li>')
assert len(refs) == len(keys)
CSS = '''
:root{--bg:#fff;--panel:#f3f6f7;--ink:#162026;--muted:#55636d;--line:#dbe2e6;--teal:#006c78;--soft:#e3f1f2;--serif:Charter,"Bitstream Charter","Sitka Text",Cambria,Georgia,serif;--sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
@media (prefers-color-scheme:dark){:root{--bg:#0f1518;--panel:#172126;--ink:#e4eaed;--muted:#9aa8b1;--line:#2a373e;--teal:#5cbac5;--soft:#163238}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.62 var(--sans);overflow-wrap:break-word}
main,header,footer{max-width:49rem;margin:0 auto;padding:0 1.5rem}header{padding-top:3.5rem}a{color:var(--teal);text-underline-offset:.18em}
h1{font:600 clamp(1.8rem,4.4vw,2.7rem)/1.15 var(--serif);margin:0 0 1.2rem;text-wrap:balance}.kicker{color:var(--teal);font-weight:600;font-size:.9rem;margin:0 0 1rem}
.by{font-weight:600;margin:0 0 .3rem}.aff{color:var(--muted);font-size:.9rem;margin:0 0 1.6rem}
.abs{background:var(--soft);border-radius:14px;padding:1.2rem 1.4rem;margin:0 0 1rem}.abs h2{font:600 1rem/1.3 var(--sans);margin:0 0 .4rem}.abs p{margin:0}.kw{color:var(--muted);font-size:.92rem}
nav ul{display:flex;flex-wrap:wrap;gap:.3rem 1.2rem;list-style:none;margin:1.4rem 0 0;padding:.8rem 0;border-block:1px solid var(--line);font-size:.92rem}nav a{text-decoration:none}
h2{font:600 1.65rem/1.25 var(--serif);margin:2.8rem 0 .9rem}h2 span{color:var(--muted);font-weight:400}h3{font:600 1.05rem/1.4 var(--sans);margin:1.7rem 0 .35rem}
p{margin:0 0 1rem}li{margin:.35rem 0}.cite{text-decoration:none}
.eq{display:flex;align-items:center;background:var(--panel);border-radius:10px;padding:.7rem 1rem;margin:0 0 1rem;overflow-x:auto}.eq math{flex:1;font-size:1.15rem}
figure{margin:1.8rem 0}figcaption,.note{color:var(--muted);font-size:.88rem;line-height:1.55;margin-top:.7rem}figcaption b,.cap b{color:var(--ink)}
.frame{background:#fff;border:1px solid var(--line);border-radius:12px;padding:.8rem}.frame svg{display:block;width:100%;max-width:34rem;height:auto;margin:0 auto}.frame.wide svg{max-width:none;min-width:36rem}.frame.wide{overflow-x:auto}
.frame+.flow{margin-top:1.2rem}.flow{display:block;width:100%;height:auto}.flow .b{fill:var(--panel);stroke:var(--muted)}.flow .l{fill:none;stroke:var(--ink);stroke-width:1.4}.flow marker path{fill:var(--ink)}.flow text{font:15px var(--sans);fill:var(--ink);text-anchor:middle}.flow .q{fill:var(--teal)}.flow .n{font-weight:700;fill:var(--bg)}
.cap{margin:1.8rem 0 .5rem}.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:12px}table{border-collapse:collapse;width:100%;min-width:620px;font-size:.86rem;font-variant-numeric:tabular-nums}
th,td{padding:.5rem .36rem;text-align:right;border-bottom:1px solid var(--line)}thead th{background:var(--panel);color:var(--muted);font-weight:600;font-size:.84rem}thead tr:first-child th[colspan]{text-align:center}tbody th,thead th[rowspan]{text-align:left;font-weight:500}.group th{font-weight:700}tbody tr:last-child>*{border-bottom:0}.net strong{color:var(--teal)}
.refs{padding-left:2.2rem;font-size:.92rem}.refs li:target{background:var(--soft)}footer{padding-block:2rem 3rem;color:var(--muted);font-size:.88rem}
.num{white-space:nowrap}
@media (max-width:640px){.flow text{font-size:20px}main,header{padding-inline:1.1rem}table{min-width:455px;font-size:.84rem}th,td{padding:.45rem .5rem}thead th{font-size:.76rem}}
@media (min-width:1000px){#tab-main{margin-inline:-7rem}}td:last-child{white-space:nowrap}
@media print{body{font-size:11pt}nav{display:none}}'''
page = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light dark">
<title>{title}</title><meta name="author" content="Gil Zukerman">
<!-- Generated by paper/letter/build_html.py from letter.tex. Do not edit. -->
<style>{CSS}</style></head><body>
<header><p class="kicker">Manuscript prepared for IEEE Communications Letters</p><h1>{title}</h1><p class="by">Gil Zukerman</p><p class="aff">{thanks}</p><p class="aff"><a href="letter.pdf">Open the letter as PDF</a></p>
<section class="abs"><h2>Abstract</h2><p>{abstract}</p></section><p class="kw"><b>Index terms:</b> {words}</p>
<nav aria-label="Sections"><ul>{''.join(toc)}<li><a href="#references">References</a></li></ul></nav></header>
<main>
{chr(10).join(out)}
<h2 id="references">References</h2><ol class="refs">{chr(10).join(refs)}</ol>
</main></body></html>
'''
text = re.sub(r'<svg.*?</svg>|<style>.*?</style>', '', page, flags=re.S)
bad = re.findall(r'.{30}(?:\\|\$|[{}]|@@).{30}', text)
if bad: raise SystemExit('LaTeX left in the page: ' + ' | '.join(bad[:5]))
o = H / 'letter.html'
if '--check' in sys.argv: raise SystemExit(0 if o.exists() and o.read_text() == page else 'letter.html is out of date: run build.sh')
o.write_text(page); print('Output written on letter.html (%d bytes).' % len(page.encode()))
