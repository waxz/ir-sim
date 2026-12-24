"""Build the GitHub Pages site: every Markdown file under docs/ -> an HTML page next to it.

    python docs/build_site.py          # needs: pip install markdown

Maths ($...$ and $$...$$) is protected from the Markdown parser and rendered by KaTeX in the browser; links to .md
files become links to .html. docs/.nojekyll tells GitHub Pages to serve the files as they are.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
GH = "https://github.com/waxz/path-planner-dev"

CSS = """
:root { --bg:#ffffff; --fg:#191919; --fg2:#5c5c5c; --line:#e3e3e3; --soft:#f6f7f9; --accent:#257de0;
        --code:#f3f4f6; color-scheme: light; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#17181a; --fg:#ececec; --fg2:#a3a3a3; --line:#33363a; --soft:#202226; --accent:#5aa2f0;
          --code:#25282c; color-scheme: dark; }
  img { background:#ffffff; border-radius:4px; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font: 16px/1.6 -apple-system, "Segoe UI", Roboto,
       "Helvetica Neue", Arial, sans-serif; }
header.site { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line); }
header.site nav { max-width:1080px; margin:0 auto; padding:10px 20px; display:flex; gap:18px; flex-wrap:wrap;
                  align-items:center; font-size:15px; }
header.site a { color:var(--fg2); text-decoration:none; }
header.site a:hover { color:var(--accent); }
header.site .brand { color:var(--fg); font-weight:650; margin-right:auto; }
main { max-width:1080px; margin:0 auto; padding:24px 20px 80px; }
main.narrow { max-width:860px; }
h1 { font-size:2.0em; line-height:1.2; margin:0.4em 0 0.5em; }
h2 { font-size:1.45em; margin:1.8em 0 0.6em; padding-top:0.4em; border-top:1px solid var(--line); }
h3 { font-size:1.15em; margin:1.4em 0 0.4em; }
a { color:var(--accent); }
p, li { max-width:78ch; }
img { max-width:100%; height:auto; }
table { border-collapse:collapse; margin:1em 0; font-size:0.92em; display:block; overflow-x:auto; }
th, td { border-bottom:1px solid var(--line); padding:6px 12px; text-align:left; vertical-align:top; }
th { color:var(--fg2); font-weight:600; border-bottom:2px solid var(--line); }
tbody tr:hover { background:var(--soft); }
code { background:var(--code); padding:0.1em 0.35em; border-radius:4px; font-size:0.9em; }
pre { background:var(--code); padding:12px 14px; border-radius:6px; overflow-x:auto; line-height:1.45; }
pre code { background:none; padding:0; }
blockquote { margin:1em 0; padding:0.2em 1em; border-left:3px solid var(--line); color:var(--fg2); }
.hero { padding:8px 0 4px; }
.hero p.lead { font-size:1.15em; color:var(--fg2); max-width:70ch; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:14px; margin:22px 0 8px; }
.kpi { border:1px solid var(--line); border-radius:8px; padding:14px 16px; background:var(--soft); }
.kpi .v { font-size:1.7em; font-weight:680; line-height:1.15; }
.kpi .l { color:var(--fg2); font-size:0.9em; margin-top:4px; }
.grid2 { display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:16px; align-items:start; }
figure { margin:1em 0; }
figcaption { color:var(--fg2); font-size:0.9em; margin-top:4px; }
.note { color:var(--fg2); font-size:0.92em; }
footer { max-width:1080px; margin:0 auto; padding:24px 20px 40px; color:var(--fg2); font-size:0.9em;
         border-top:1px solid var(--line); }
"""

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
 onload="renderMathInElement(document.body,{{delimiters:[{{left:'$$',right:'$$',display:true}},{{left:'$',right:'$',display:false}}],throwOnError:false}})"></script>
<style>{css}</style></head>
<body>
<header class="site"><nav>
<a class="brand" href="{root}index.html">path-planner-dev</a>
<a href="{root}index.html">Benchmark report</a>
<a href="{root}reports/irsim_bench.html">vs ir-sim</a>
<a href="{root}media/README.html">Gallery</a>
<a href="{root}cookbook/README.html">Cookbook</a>
<a href="{root}reports/index.html">Reports</a>
<a href="{gh}">GitHub</a>
</nav></header>
<main class="{main_class}">
{body}
</main>
<footer>path-planner-dev &middot; MIT licence &middot; source of this page:
<a href="{gh}/blob/main/docs/{src}">docs/{src}</a></footer>
</body></html>
"""


def convert(md_path: Path) -> None:
    src = md_path.read_text()
    keep: list[str] = []

    def stash(m):
        keep.append(m.group(0))
        return f"MATHSTASH{len(keep) - 1}X"

    # code first: a $ inside code is not maths; then maths
    s = re.sub(r"```.*?```|`[^`\n]+`", stash, src, flags=re.S)
    n_code = len(keep)
    s = re.sub(r"\$\$.*?\$\$|\$[^$\n]+\$", stash, s, flags=re.S)
    s = re.sub(
        r"MATHSTASH(\d+)X", lambda m: keep[int(m[1])] if int(m[1]) < n_code else m[0], s
    )
    body = markdown.markdown(
        s, extensions=["tables", "fenced_code", "sane_lists", "md_in_html", "attr_list"]
    )
    body = re.sub(
        r"MATHSTASH(\d+)X", lambda m: html.escape(keep[int(m[1])], quote=False), body
    )

    # .md -> .html for links inside the site
    def fix(m):
        url = m.group(1)
        if re.match(r"^[a-z]+:", url):
            return m.group(0)
        path, _, frag = url.partition("#")
        if path.endswith(".md"):
            path = path[:-3] + ".html"
        return f'href="{path}{"#" + frag if frag else ""}"'

    body = re.sub(r'href="([^"]+)"', fix, body)
    title_m = re.search(r"^#\s+(.+)$", src, re.M)
    title = re.sub(r"[*`]", "", title_m.group(1)) if title_m else md_path.stem
    rel = md_path.relative_to(DOCS)
    root = "../" * (len(rel.parts) - 1)
    page = TEMPLATE.format(
        title=html.escape(title),
        css=CSS,
        root=root,
        gh=GH,
        body=body,
        src=rel.as_posix(),
        main_class="" if rel.as_posix() == "index.md" else "narrow",
    )
    md_path.with_suffix(".html").write_text(page)


def main() -> None:
    n = 0
    for md in sorted(DOCS.rglob("*.md")):
        if "/code/" in md.as_posix():
            continue
        convert(md)
        n += 1
    (DOCS / ".nojekyll").write_text("")
    print(f"built {n} pages in {DOCS}")


if __name__ == "__main__":
    main()
