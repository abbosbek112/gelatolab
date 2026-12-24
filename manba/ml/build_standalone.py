"""Pack web/ into one HTML file that opens by double click (no server needed).

    .venv/Scripts/python ml/build_standalone.py
"""
import base64
import json
import posixpath
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
OUT = ROOT / "GelatoLab.html"


def module_url(path):
    """Local ES module as a data: URL, with relative imports turned into 'app/...' names."""
    name = path.relative_to(WEB / "js").as_posix()
    code = re.sub(
        r"from '(\.{1,2}/[^']+)'",
        lambda m: "from 'app/" + posixpath.normpath(posixpath.join(posixpath.dirname(name), m[1])) + "'",
        path.read_text(encoding="utf-8"))
    return "app/" + name, "data:text/javascript;base64," + base64.b64encode(code.encode()).decode()


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def main():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    css = (WEB / "css" / "style.css").read_text(encoding="utf-8")
    html = replace_once(html, '<link rel="stylesheet" href="css/style.css">', f"<style>\n{css}</style>")

    found = re.search(r'<script type="importmap">(.*?)</script>', html, re.S)
    imports = json.loads(found[1])
    imports["imports"].update(module_url(p) for p in sorted((WEB / "js").rglob("*.js")))
    html = html.replace(found[0], f'<script type="importmap">{json.dumps(imports)}</script>')

    # The page keeps calling fetch('data/...'); serve those two calls from embedded text.
    blocks = []
    for name in ("results.json", "models.json"):
        text = (WEB / "data" / name).read_text(encoding="utf-8").replace("</", "<\\/")
        blocks.append(f'<script type="application/json" id="data/{name}">{text}</script>')
    shim = """<script>
  const realFetch = window.fetch.bind(window);
  window.fetch = (url, options) => {
    const block = typeof url === 'string' && url.startsWith('data/') && document.getElementById(url);
    return block ? Promise.resolve(new Response(block.textContent)) : realFetch(url, options);
  };
</script>"""
    html = replace_once(html, '<script type="module" src="js/main.js"></script>', "")
    tail = "\n".join([*blocks, shim, "<script type=\"module\">import 'app/main.js';</script>"])
    html = replace_once(html, "</body>", tail + "\n</body>")
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT.name}: {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
