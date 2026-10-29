"""Build the long-form LaTeX version of the report: report/latex_long/{main.tex, sections/*.tex}, with the
figures converted into report/latex/figs/ (shared with the hand-maintained ACM report in report/latex/,
which this script never overwrites).

Sources are the same section files as build_report.py (Markdown with $...$ maths). Every table is copied
from the tables.md / tables_real.md files written by the experiment scripts, so every number in the LaTeX
report comes from the code. The converter handles the Markdown subset used in the sections: headings,
paragraphs, nested lists, pipe tables, images + caption lines, block quotes, fenced code, display/inline maths,
bold/italic/code spans and links. Figures/tables are numbered per problem; manual references such as
'Fig. 5.4' or 'Table 5.1' are turned into \\ref so the numbering is always consistent.
Compile with:  cd report/latex_long && pdflatex main && pdflatex main
"""
import os
import re
import subprocess
import sys

from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REP = os.path.join(ROOT, 'report')
SEC = os.path.join(REP, 'sections')
LTX = os.path.join(REP, 'latex_long')
FIGS = os.path.join(REP, 'latex', 'figs')
os.makedirs(os.path.join(LTX, 'sections'), exist_ok=True)
os.makedirs(FIGS, exist_ok=True)


# ------------------------------------------------------------------------------------------------
# tables from the experiment outputs
# ------------------------------------------------------------------------------------------------
def load_tables(p):
    blocks = {}
    for fn in ('tables.md', 'tables_real.md'):
        path = os.path.join(ROOT, 'outputs', p, fn)
        if not os.path.exists(path):
            continue
        txt = open(path, encoding='utf-8').read()
        for b in re.split(r'(?m)^### ', txt)[1:]:
            title, _, body = b.partition('\n')
            blocks[title.strip()] = body.strip()
    return blocks


TABLES = {p: load_tables(p) for p in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6')}


def table_sub(m):
    p, prefix = m.group(1), m.group(2)
    for title, body in TABLES[p].items():
        if title.startswith(prefix):
            return f'\n@@TABLECAPTION {title}\n\n{body}\n'
    raise KeyError(f'table {p} "{prefix}" not found')


# ------------------------------------------------------------------------------------------------
# character handling
# ------------------------------------------------------------------------------------------------
GREEK = {'σ': r'\sigma', 'θ': r'\theta', 'κ': r'\kappa', 'α': r'\alpha', 'γ': r'\gamma', 'Δ': r'\Delta',
         'τ': r'\tau', 'ρ': r'\rho', 'ε': r'\varepsilon', 'Σ': r'\Sigma', 'φ': r'\varphi', 'μ': r'\mu',
         'π': r'\pi', 'λ': r'\lambda', 'β': r'\beta', 'δ': r'\delta', 'ω': r'\omega'}
MATHSYM = {'×': r'\times', '≈': r'\approx', '−': '-', '→': r'\rightarrow', '±': r'\pm', '≥': r'\geq', '≤': r'\leq',
           '∈': r'\in', '≳': r'\gtrsim', '≪': r'\ll', '≠': r'\neq', '⟂': r'\perp', '∠': r'\angle', '·': r'\cdot',
           '°': r'^\circ', '…': r'\ldots', '∞': r'\infty'}
TEXTSYM = {'–': '--', '—': '---', '§': r'\S{}', '✓': r'\ding{51}', '✗': r'\ding{55}', '…': r'\ldots{}',
           '°': r'\textdegree{}', '‘': '`', '’': "'", '“': '``', '”': "''", ' ': '~'}
SUPER = {'⁻': '-', '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9'}
ESC = {'\\': r'\textbackslash{}', '#': r'\#', '$': r'\$', '%': r'\%', '&': r'\&', '_': r'\_', '{': r'\{', '}': r'\}',
       '~': r'\textasciitilde{}', '^': r'\textasciicircum{}', '|': r'\textbar{}', '<': r'\textless{}', '>': r'\textgreater{}'}


def math_unicode(s):
    s = re.sub(r'(.)̂', lambda m: r'\hat{' + GREEK.get(m.group(1), m.group(1)) + '}', s)
    for k, v in {**GREEK, **MATHSYM}.items():
        s = s.replace(k, ' ' + v + ' ' if v[0] == '\\' else v)
    s = re.sub('[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+', lambda m: '^{' + ''.join(SUPER[c] for c in m.group(0)) + '}', s)
    return s


class Ph:
    """Placeholder store: finished LaTeX fragments are parked here so later escaping cannot touch them."""
    def __init__(self):
        self.items = []

    def put(self, s):
        self.items.append(s)
        return f'\x00{len(self.items) - 1}\x00'

    def restore(self, s):
        for _ in range(4):
            s = re.sub('\x00(\\d+)\x00', lambda m: self.items[int(m.group(1))], s)
        return s


def esc_text(s):
    out = []
    for ch in s:
        if ch in ESC:
            out.append(ESC[ch])
        elif ch in TEXTSYM:
            out.append(TEXTSYM[ch])
        elif ch in GREEK:
            out.append('$' + GREEK[ch] + '$')
        elif ch in MATHSYM:
            out.append('$' + MATHSYM[ch] + '$')
        elif ch == '̂':
            out.append('')
        else:
            out.append(ch)
    return ''.join(out)


def code_text(s):
    t = esc_text(s)
    t = t.replace('/', r'/\allowbreak{}').replace(r'\_', r'\_\allowbreak{}')
    t = re.sub(r'\.(?=\w)', r'.\\allowbreak{}', t)
    return r'\texttt{' + t + '}'


FIGLAB, TABLAB = {}, {}


def inline(s, ph):
    """Convert one paragraph of Markdown inline syntax to LaTeX."""
    s = s.replace('&nbsp;', ' ').replace('&lt;', '<').replace('&gt;', '>')
    s = re.sub(r'(.)̂', lambda m: ph.put('$\\hat{' + GREEK.get(m.group(1), m.group(1)) + '}$'), s)
    s = re.sub(r'\$\$(.+?)\$\$', lambda m: ph.put(r'\[' + math_unicode(m.group(1)) + r'\]'), s, flags=re.S)
    s = re.sub(r'(?<![\\$])\$(?!\s)([^$\n]+?)(?<![\s\\])\$', lambda m: ph.put('$' + math_unicode(m.group(1)) + '$'), s)
    s = re.sub(r'`([^`]+)`', lambda m: ph.put(code_text(m.group(1))), s)
    s = s.replace(r'\|', ph.put(r'\textbar{}')).replace(r'\*', ph.put('*'))
    s = re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)', lambda m: ph.put(r'\href{' + m.group(2) + '}{') + m.group(1) + ph.put('}'), s)
    s = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', lambda m: m.group(1), s)

    def ref(m):
        kind, num = m.group(1), m.group(2)
        labs = FIGLAB if kind.lower().startswith('fig') else TABLAB
        word = 'Fig.' if kind.lower().startswith('fig') else 'Table'
        if num in labs:
            return ph.put(word + r'~\ref{' + labs[num] + '}')
        if num[-1].isalpha() and num[:-1] in labs:            # panel letter: 'Fig. 6.1c' -> Fig.~\ref{..}c
            return ph.put(word + r'~\ref{' + labs[num[:-1]] + '}' + num[-1])
        return m.group(0)
    s = re.sub(r'\b(Figs?\.|Figure|Table)\s+(\d+\.\d+[a-z]?)(?!\d|\.\d)', ref, s)
    s = re.sub(r'[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+', lambda m: ph.put(r'\textsuperscript{' + ''.join(SUPER[c] for c in m.group(0))
                                                     .replace('-', '$-$') + '}'), s)
    s = re.sub(r'"([^"\n]+)"', lambda m: ph.put('``') + m.group(1) + ph.put("''"), s)
    s = re.sub(r'\*\*(.+?)\*\*', lambda m: ph.put(r'\textbf{') + m.group(1) + ph.put('}'), s)
    s = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', lambda m: ph.put(r'\emph{') + m.group(1) + ph.put('}'), s)
    s = esc_text(s)
    return s


# ------------------------------------------------------------------------------------------------
# block-level conversion
# ------------------------------------------------------------------------------------------------
def fig_file(rel):
    src = os.path.normpath(os.path.join(REP, rel))
    name = rel.replace('../outputs/', '').replace('/', '_').rsplit('.', 1)[0] + '.jpg'
    dst = os.path.join(FIGS, name)
    if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
        im = Image.open(src).convert('RGB')
        if im.width > 2000:
            im = im.resize((2000, round(im.height * 2000 / im.width)), Image.LANCZOS)
        im.save(dst, quality=92, optimize=True)
    return '../latex/figs/' + name


CAPRE = re.compile(r'^(?:Fig(?:ure)?\.?)\s+(\d+\.\d+[a-z]?)\s*[—:.\-–]+\s*')
TABRE = re.compile(r'^Table\s+(\d+\.\d+[a-z]?)\s*[—:.\-–]*\s*')


def table_tex(lines, caption, ph, label=None):
    rows = []
    for ln in lines:
        ln = ln.strip()
        if re.match(r'^\|?\s*:?-{2,}', ln.replace('|', '').strip() + '--') and set(ln.replace('|', '').strip()) <= set('-: '):
            continue
        cells = re.split(r'(?<!\\)\|', ln.strip().strip('|')) if ln.startswith('|') else re.split(r'(?<!\\)\|', ln)
        if ln.startswith('|'):
            cells = re.split(r'(?<!\\)\|', ln[1:-1] if ln.endswith('|') else ln[1:])
        rows.append([c.strip() for c in cells])
    head, body = rows[0], rows[1:]
    n = len(head)
    body = [r + [''] * (n - len(r)) if len(r) < n else r[:n] for r in body]

    def clean(t):
        t = re.sub(r'\$([^$]*)\$', lambda m: 'x' * max(1, min(len(re.sub(r'\\[a-zA-Z]+|[{}_^ ]', '', m.group(1))), 12)), t)
        return re.sub(r'[*\\]', '', t)

    def vis(t):
        return len(clean(t).replace('`', ''))

    def longest_token(t):
        t = clean(t)
        toks = []
        for part in re.split(r'(`[^`]*`)', t):
            if part.startswith('`'):
                toks += re.split(r'[/_.]', part.strip('`'))      # code spans may break at / _ .
            else:
                toks += part.split()
        return max([len(x) for x in toks] + [1])

    soft, hard = [], []
    for j in range(n):
        lb = max([vis(r[j]) for r in body] + [1])
        lh = vis(head[j])
        soft.append(min(max(lb, 0.55 * lh, 3), 48))
        hard.append(max([longest_token(r[j]) for r in body] + [1.3 * longest_token(head[j])]) + 1.2)
    # choose the largest font for which every unbreakable token fits its column
    for size, cap in ((r'\small', 92), (r'\footnotesize', 104), (r'\scriptsize', 118), (r'\tiny', 150)):
        if n > 8 and size == r'\small':
            continue
        if sum(hard) + 1.3 * n <= cap:
            break
    capw = cap - 1.3 * n
    L = [max(s, h) for s, h in zip(soft, hard)]
    if sum(L) > capw:                                     # shrink the soft part but never below the hard minimum
        extra = sum(L) - capw
        slack = [l - h for l, h in zip(L, hard)]
        tot_sl = sum(slack) or 1
        L = [l - extra * s / tot_sl for l, s in zip(L, slack)]
    tot = sum(L)
    avail = r'\dimexpr\linewidth-%d\tabcolsep\relax' % (2 * n)
    spec = ''.join(r'>{\raggedright\arraybackslash}p{%.3f%s}' % (l / tot, avail) for l in L)
    cap = inline(caption, ph) if caption else ''
    out = ['{' + size, r'\setlength{\tabcolsep}{3.5pt}', r'\renewcommand{\arraystretch}{1.15}',
           r'\begin{longtable}{' + spec + '}']
    if cap:
        out.append(r'\caption{' + cap + '}' + (r'\label{' + label + '}' if label else '') + r'\\')
    hdr = ' & '.join(r'\textbf{' + inline(h, ph) + '}' for h in head) + r' \\'
    out += [r'\toprule', hdr, r'\midrule', r'\endfirsthead',
            r'\multicolumn{%d}{l}{\emph{(continued)}}\\' % n, r'\toprule', hdr, r'\midrule', r'\endhead',
            r'\bottomrule', r'\endlastfoot']
    for r in body:
        out.append(' & '.join(inline(c, ph) for c in r) + r' \\')
    out += [r'\end{longtable}', '}']
    return '\n'.join(out)


def convert(md, prob):
    """Markdown -> LaTeX for one section file. prob = problem number (str) for figure/table labels."""
    ph = Ph()
    lines = md.split('\n')
    out = []
    i = 0
    para = []
    list_stack = []                          # (indent, env)
    pending_tabcap = None

    def flush():
        nonlocal para
        if para:
            out.append(inline(' '.join(x.strip() for x in para), ph) + '\n')
            para = []

    def close_lists(to_indent=-1):
        while list_stack and list_stack[-1][0] > to_indent:
            out.append(r'\end{' + list_stack.pop()[1] + '}')

    while i < len(lines):
        ln = lines[i]
        st = ln.strip()
        indent = len(ln) - len(ln.lstrip(' '))
        # blank line
        if not st:
            flush()
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if list_stack and j < len(lines):
                nxt = lines[j]
                nind = len(nxt) - len(nxt.lstrip(' '))
                if not (re.match(r'^\s*([*-]|\d+\.)\s', nxt) or nind > 0):
                    close_lists()
            elif list_stack:
                close_lists()
            i += 1
            continue
        # table caption marker from placeholder
        if st.startswith('@@TABLECAPTION'):
            flush()
            pending_tabcap = (st[len('@@TABLECAPTION'):].strip(), None)
            i += 1
            continue
        # headings
        m = re.match(r'^(#{1,4})\s+(.*)$', st)
        if m:
            flush(); close_lists()
            lev, title = len(m.group(1)), m.group(2).strip()
            t = inline(title, ph)
            if lev == 1:
                out.append(r'\clearpage' + '\n' + r'\phantomsection\section*{' + t + '}\n' + r'\addcontentsline{toc}{section}{' + t + '}'
                           + '\n' + r'\markboth{' + t + '}{' + t + '}\n' + r'\setcounter{figure}{0}\setcounter{table}{0}'
                           + r'\renewcommand{\thefigure}{' + prob + r'.\arabic{figure}}\renewcommand{\thetable}{' + prob
                           + r'.\arabic{table}}' + '\n')
            elif lev == 2:
                out.append(r'\phantomsection\subsection*{' + t + '}\n' + r'\addcontentsline{toc}{subsection}{' + t + '}\n')
            elif lev == 3:
                out.append(r'\subsubsection*{' + t + '}\n')
            else:
                out.append(r'\paragraph*{' + t + '}\mbox{}\\\\\n')
            i += 1
            continue
        # horizontal rule
        if re.match(r'^-{3,}$', st):
            flush(); close_lists()
            out.append(r'\medskip')
            i += 1
            continue
        # fenced code
        if st.startswith('```'):
            flush(); close_lists()
            j = i + 1
            code = []
            while j < len(lines) and not lines[j].strip().startswith('```'):
                code.append(lines[j])
                j += 1
            out.append(r'\begin{lstlisting}' + '\n' + '\n'.join(code) + '\n' + r'\end{lstlisting}')
            i = j + 1
            continue
        # display maths block $$ ... $$ spanning lines
        if st.startswith('$$') and not (st.endswith('$$') and len(st) > 4):
            flush()
            j = i + 1
            buf = [st[2:]]
            while j < len(lines) and '$$' not in lines[j]:
                buf.append(lines[j])
                j += 1
            if j < len(lines):
                buf.append(lines[j].split('$$')[0])
            out.append(r'\[' + math_unicode('\n'.join(buf)) + r'\]')
            i = j + 1
            continue
        # block quote
        if st.startswith('>'):
            flush(); close_lists()
            j = i
            q = []
            while j < len(lines) and lines[j].strip().startswith('>'):
                q.append(re.sub(r'^\s*>\s?', '', lines[j]))
                j += 1
            out.append(r'\begin{tcolorbox}[colback=yellow!6,colframe=orange!70!black,boxrule=0.6pt]' + '\n'
                       + convert('\n'.join(q), prob) + '\n' + r'\end{tcolorbox}')
            i = j
            continue
        # image (+ caption on the next non-blank line in *...*)
        m = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', st)
        if m:
            flush(); close_lists()
            path = fig_file(m.group(2))
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            cap, lab = '', None
            if j < len(lines) and re.match(r'^\*[^*].*\*$', lines[j].strip()):
                cap = lines[j].strip()[1:-1].strip()
                mm = CAPRE.match(cap)
                if mm:
                    lab = 'fig:%s' % mm.group(1)
                    FIGLAB[mm.group(1)] = lab
                    cap = cap[mm.end():]
                i = j
            out.append(r'\begin{figure}[H]\centering' + '\n'
                       + r'\includegraphics[width=\linewidth,height=0.62\textheight,keepaspectratio]{' + path + '}\n'
                       + (r'\caption{' + inline(cap, ph) + '}' if cap else r'\caption{' + inline(m.group(1), ph) + '}')
                       + (r'\label{' + lab + '}' if lab else '') + '\n' + r'\end{figure}')
            i += 1
            continue
        # bold "Table x.y — caption" line directly before a table
        m = re.match(r'^\*\*(Table[^*]*)\*\*(.*)$', st)
        if m and not para:
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith('|'):
                cap = (m.group(1) + m.group(2)).strip()
                mm = TABRE.match(cap)
                lab = None
                if mm:
                    lab = 'tab:%s' % mm.group(1)
                    TABLAB[mm.group(1)] = lab
                    cap = cap[mm.end():]
                cap = cap.lstrip('—–- ').strip()
                pending_tabcap = (cap, lab)
                i = j
                continue
        # pipe table
        if st.startswith('|'):
            flush(); close_lists()
            j = i
            tl = []
            while j < len(lines) and lines[j].strip().startswith('|'):
                tl.append(lines[j])
                j += 1
            cap, lab = pending_tabcap if pending_tabcap else ('', None)
            out.append(table_tex(tl, cap, ph, lab))
            pending_tabcap = None
            i = j
            continue
        # list item
        m = re.match(r'^(\s*)([*-]|\d+\.)\s+(.*)$', ln)
        if m:
            flush()
            ind = len(m.group(1))
            env = 'enumerate' if m.group(2)[0].isdigit() else 'itemize'
            while list_stack and list_stack[-1][0] > ind:
                out.append(r'\end{' + list_stack.pop()[1] + '}')
            if not list_stack or list_stack[-1][0] < ind:
                list_stack.append((ind, env))
                out.append(r'\begin{' + env + '}')
            elif list_stack[-1][1] != env:
                out.append(r'\end{' + list_stack.pop()[1] + '}')
                list_stack.append((ind, env))
                out.append(r'\begin{' + env + '}')
            item = [m.group(3)]
            j = i + 1
            while j < len(lines):
                nx = lines[j]
                if not nx.strip() or re.match(r'^\s*([*-]|\d+\.)\s', nx) or nx.strip().startswith(('|', '![', '$$', '```', '>')):
                    break
                if len(nx) - len(nx.lstrip(' ')) <= ind and list_stack:
                    break
                item.append(nx.strip())
                j += 1
            out.append(r'\item ' + inline(' '.join(item), ph))
            i = j
            continue
        # indented continuation paragraph inside a list item
        if list_stack and indent > list_stack[-1][0]:
            j = i
            buf = []
            while j < len(lines) and lines[j].strip() and not re.match(r'^\s*([*-]|\d+\.)\s', lines[j]) \
                    and not (j > i and lines[j].strip().startswith(('|', '![', '$$'))):
                buf.append(lines[j].strip())
                j += 1
            if j == i:                                  # safety: always consume at least one line
                buf, j = [lines[i].strip()], i + 1
            if buf and buf[0].startswith('$$'):         # display maths inside a list item
                out.append(r'\[' + math_unicode(' '.join(buf).strip('$')) + r'\]')
            else:
                out.append(r'\par ' + inline(' '.join(buf), ph))
            i = j
            continue
        # normal paragraph text
        if list_stack and indent == 0:
            close_lists()
        para.append(ln)
        i += 1
    flush(); close_lists()
    return ph.restore('\n'.join(out))


# ------------------------------------------------------------------------------------------------
# sources
# ------------------------------------------------------------------------------------------------
def read(path):
    return open(path, encoding='utf-8').read()


SOURCES = [('00_front', '0', os.path.join(SEC, '00_header.md')),
           ('P1', '1', os.path.join(SEC, 'P1.md')), ('P2', '2', os.path.join(SEC, 'P2.md')),
           ('P3', '3', os.path.join(SEC, 'P3.md')),
           ('P4', '4', os.path.join(ROOT, 'outputs', 'P4', 'report_section.md')),
           ('P5', '5', os.path.join(ROOT, 'outputs', 'P5', 'report_section.md')),
           ('P6', '6', os.path.join(ROOT, 'outputs', 'P6', 'report_section.md')),
           ('P7', '7', os.path.join(SEC, 'P7.md')),
           ('A_checklist', 'A', os.path.join(SEC, 'P8_checklist.md'))]

# pass 1: collect figure/table labels everywhere (references can point forward)
for name, prob, path in SOURCES:
    for mm in re.finditer(r'(?m)^\*(?:Fig(?:ure)?\.?)\s+(\d+\.\d+[a-z]?)', read(path)):
        FIGLAB[mm.group(1)] = 'fig:' + mm.group(1)
    for mm in re.finditer(r'(?m)^\*\*Table\s+(\d+\.\d+[a-z]?)', read(path)):
        TABLAB[mm.group(1)] = 'tab:' + mm.group(1)

for name, prob, path in SOURCES:
    md = read(path)
    if name == '00_front':
        md = md.split('\n', 3)[3]                                  # drop title + author line (title page instead)
        md = '# Preliminaries\n\n' + md
    md = re.sub(r'<!-- TABLE (P\d) "([^"]+)" -->', table_sub, md)
    tex = convert(md, prob)
    if name == 'A_checklist':
        tex = tex.replace(r'\addcontentsline{toc}{section}', r'\addcontentsline{toc}{section}', 1)
    open(os.path.join(LTX, 'sections', name + '.tex'), 'w', encoding='utf-8').write(
        '% generated by code/build_latex.py from ' + os.path.relpath(path, ROOT).replace('\\', '/') + '\n' + tex + '\n')

MAIN = r'''\documentclass[11pt,a4paper]{article}
% DIP Assignment 2 -- Vidvathama R (2024122002). Generated by code/build_latex.py; compile: pdflatex main (twice).
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[a4paper,margin=2.1cm,headheight=14pt]{geometry}
\usepackage{amsmath,amssymb,mathtools,bm}
\usepackage{graphicx}
\usepackage{booktabs,longtable,array}
\usepackage{float}
\usepackage[font=small,labelfont=bf,skip=4pt]{caption}
\usepackage[dvipsnames,svgnames]{xcolor}
\usepackage{pifont}
\usepackage{enumitem}
\usepackage{listings}
\usepackage[most]{tcolorbox}
\usepackage{microtype}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage[hidelinks]{hyperref}
\usepackage{bookmark}
\setlist{itemsep=1pt,topsep=3pt,parsep=0pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt plus 1pt}
\titleformat{\section}{\Large\bfseries\color{NavyBlue!70!black}}{}{0em}{}[\vspace{-2pt}\titlerule]
\titleformat{\subsection}{\large\bfseries\color{NavyBlue!70!black}}{}{0em}{}
\titleformat{\subsubsection}{\normalsize\bfseries}{}{0em}{}
\titleformat{\paragraph}[runin]{\normalsize\bfseries\itshape}{}{0em}{}
\titlespacing*{\paragraph}{0pt}{6pt}{0.6em}
\lstset{basicstyle=\ttfamily\small,columns=fullflexible,breaklines=true,frame=single,framerule=0.3pt,
        backgroundcolor=\color{gray!6},keywordstyle=\color{NavyBlue},language=Python}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small DIP Assignment 2}\fancyhead[R]{\small Vidvathama R (2024122002)}
\fancyfoot[C]{\small\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\setlength{\LTpre}{6pt}\setlength{\LTpost}{6pt}
\allowdisplaybreaks
\sloppy

\begin{document}
\begin{titlepage}
\centering
\vspace*{3cm}
{\Large International Institute of Information Technology, Hyderabad\par}
\vspace{1.2cm}
{\huge\bfseries Digital Image Processing\par}
\vspace{0.4cm}
{\LARGE Assignment 2\par}
\vspace{0.3cm}
{\large Frequency-domain analysis, filtering, edge-preserving smoothing,\\ denoising and deblurring\par}
\vspace{2cm}
{\Large\bfseries Vidvathama R\par}
\vspace{0.2cm}
{\large Roll No.\ 2024122002\par}
\vfill
{\large Released 8 October 2026 \quad$\cdot$\quad Due 29 October 2026\par}
\vspace{0.6cm}
{\small All numbers in this report were produced on an AMD Ryzen 5 5600H, 15.41 GiB RAM, Python 3.11.9, NumPy 2.3.3.\par}
\end{titlepage}

\tableofcontents
\clearpage

\input{sections/00_front}
\input{sections/P1}
\input{sections/P2}
\input{sections/P3}
\input{sections/P4}
\input{sections/P5}
\input{sections/P6}
\input{sections/P7}
\appendix
\input{sections/A_checklist}
\end{document}
'''
open(os.path.join(LTX, 'main.tex'), 'w', encoding='utf-8').write(MAIN)
print('LaTeX sources written to', LTX)

if '--compile' in sys.argv:
    for k in range(2):
        r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'], cwd=LTX,
                           capture_output=True, text=True, encoding='latin-1')
        print('pdflatex pass', k + 1, 'exit', r.returncode)
        if r.returncode:
            print(r.stdout[-4000:])
            break
