"""Assemble report/report.md (+ report.html, report.pdf) from the section files and the tables.md
written by p1.py ... p6.py. Table placeholders have the form  <!-- TABLE P2 "2.1a Low-pass" -->  and are
replaced by the table in outputs/P2/tables.md whose '### ' title starts with the quoted prefix."""
import json
import os
import re
import shutil
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REP = os.path.join(ROOT, 'report')
SEC = os.path.join(REP, 'sections')


def load_tables(p):
    blocks = {}
    for fn in ('tables.md', 'tables_real.md'):           # tables_real.md: real-photo case studies (p5_real/p6_real)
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
            t = title.replace('*', '\\*').replace('|', '\\|')
            return f'**Table — {t}**\n\n{body}\n'
    raise KeyError(f'table {p} "{prefix}" not found')


parts = []
for name in ('00_header.md', 'P1.md', 'P2.md', 'P3.md'):
    parts.append(open(os.path.join(SEC, name), encoding='utf-8').read())
for p in ('P4', 'P5', 'P6'):
    f = os.path.join(ROOT, 'outputs', p, 'report_section.md')
    parts.append(open(f, encoding='utf-8').read() if os.path.exists(f) else f'# Problem {p[1]}\n\n_(section not generated yet)_\n')
for extra in ('P7.md', 'P8_checklist.md'):
    fx = os.path.join(SEC, extra)
    if os.path.exists(fx):
        parts.append(open(fx, encoding='utf-8').read())
md = '\n\n---\n\n'.join(parts)
md = re.sub(r'<!-- TABLE (P\d) "([^"]+)" -->', table_sub, md)
open(os.path.join(REP, 'report.md'), 'w', encoding='utf-8').write(md)

# ---------------- HTML (marked + KaTeX); math is protected from the markdown parser ----------------
maths = []


def protect(m):
    maths.append(m.group(0))
    return f'@@MATH{len(maths) - 1}@@'


def small_fig(m):
    """Use a downscaled JPEG copy of each figure in the HTML/PDF (keeps the PDF small); originals untouched."""
    alt, rel = m.group(1), m.group(2)
    src = os.path.normpath(os.path.join(REP, rel))
    if not os.path.exists(src):
        return m.group(0)
    from PIL import Image
    dst_rel = 'figs/' + rel.replace('../outputs/', '').replace('/', '_').rsplit('.', 1)[0] + '.jpg'
    dst = os.path.join(REP, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im = Image.open(src).convert('RGB')
    if im.width > 1700:
        im = im.resize((1700, round(im.height * 1700 / im.width)), Image.LANCZOS)
    im.save(dst, quality=88, optimize=True)
    return f'![{alt}]({dst_rel})'


md_html = re.sub(r'!\[([^\]]*)\]\(([^)]+\.png)\)', small_fig, md)
body = re.sub(r'\$\$.+?\$\$', protect, md_html, flags=re.S)
body = re.sub(r'(?<![\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$', protect, body)
body_safe = body.replace('</script', '<' + chr(92) + '/script')
html = f"""<!doctype html><html><head><meta charset="utf-8"><title>DIP Assignment 2 Report</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>
<style>
body{{font-family:Georgia,'Times New Roman',serif;max-width:1000px;margin:24px auto;padding:0 16px;line-height:1.45;color:#111;background:#fff;font-size:15px}}
h1{{border-bottom:2px solid #333;padding-bottom:4px;margin-top:1.6em}} h2{{border-bottom:1px solid #aaa;margin-top:1.4em}}
table{{border-collapse:collapse;margin:8px 0 14px;font-size:12.5px;display:block;overflow-x:auto}}
th,td{{border:1px solid #bbb;padding:3px 7px;text-align:left;vertical-align:top}} th{{background:#eee}}
img{{max-width:100%;display:block;margin:8px auto;border:1px solid #ddd}}
code{{background:#f3f3f3;padding:0 3px;font-size:90%}} pre{{background:#f6f6f6;padding:8px;overflow-x:auto}}
hr{{page-break-after:always;border:0}}
@media print{{body{{max-width:none;margin:0 10mm;font-size:11px}} img{{max-width:96%;page-break-inside:avoid}} table{{page-break-inside:auto}} h1,h2,h3{{page-break-after:avoid}}}}
</style></head><body><div id="c">Rendering…</div>
<script id="md" type="text/plain">{body_safe}</script>
<script>
const MATHS = {json.dumps(maths)};
let h = marked.parse(document.getElementById('md').textContent);
h = h.replace(/@@MATH(\\d+)@@/g, (_, i) => {{
  let s = MATHS[+i], disp = s.startsWith('$$');
  s = disp ? s.slice(2, -2) : s.slice(1, -1);
  try {{ return katex.renderToString(s, {{displayMode: disp, throwOnError: false}}); }} catch (e) {{ return s; }}
}});
document.getElementById('c').innerHTML = h;
document.title = 'DIP Assignment 2 Report';
</script></body></html>"""
open(os.path.join(REP, 'report.html'), 'w', encoding='utf-8').write(html)

# ---------------- PDF via headless Chrome/Edge ----------------
for exe in (r'C:\Program Files\Google\Chrome\Application\chrome.exe',
            r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'):
    if os.path.exists(exe):
        url = 'file:///' + os.path.join(REP, 'report.html').replace('\\', '/')
        pdf = os.path.join(REP, 'report.pdf')
        subprocess.run([exe, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--virtual-time-budget=30000',
                        '--run-all-compositor-stages-before-draw', f'--print-to-pdf={pdf}', url],
                       capture_output=True, timeout=300)
        print('PDF:', pdf, os.path.exists(pdf) and os.path.getsize(pdf))
        break
print('report.md / report.html written,', len(md), 'chars,', len(maths), 'math segments')
