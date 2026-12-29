"""Join the master report sections into docs/REPORT_MASTER.md. Usage: python scripts/report_build.py
Order: docs/report_sections/NN_*.md (00-15), A0 appendix intro, A2 settings table, Appendix C = docs/evidence/EVIDENCE_SUPPORT_QUOTES.md."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; S = ROOT / "docs" / "report_sections"
parts = sorted(p for p in S.glob("[0-9][0-9]_*.md")) + [S / "A0_appendix_intro.md", S / "A2_synthetic_settings.md"]
txt = [p.read_text(encoding="utf-8").strip().replace("](../../reports/", "](../reports/") for p in parts]   # the joined file is one folder higher
ev = (ROOT / "docs" / "evidence" / "EVIDENCE_SUPPORT_QUOTES.md").read_text(encoding="utf-8").strip()
txt.append(ev.replace("# Evidence file: support actions (verbatim quotes)", "## Appendix C. Evidence file: verbatim quotes", 1))
out = ROOT / "docs" / "REPORT_MASTER.md"; out.write_text("\n\n---\n\n".join(txt) + "\n", encoding="utf-8")
print("joined", len(parts) + 1, "parts ->", out.relative_to(ROOT), sum(len(t.split()) for t in txt), "words")

# ---- HTML version with the figures embedded (one file that shows all charts; needs: pip install markdown)
import base64, re
try:
    import markdown
except ImportError:
    markdown = None
    print("HTML skipped: pip install markdown")
if markdown is not None:
    md = out.read_text(encoding="utf-8")
    def embed(m):
        alt, src = m.group(1), m.group(2)
        f = (out.parent / src).resolve()
        if not f.exists():
            return f"*[missing figure: {src}]*"
        return f"![{alt}](data:image/png;base64,{base64.b64encode(f.read_bytes()).decode()})"
    md = re.sub(r"!\[([^\]]*)\]\(([^)]+\.png)\)", embed, md)
    body = markdown.markdown(md, extensions=["tables"])
    css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em;line-height:1.45;color:#222}"
           "table{border-collapse:collapse;margin:1em 0;font-size:0.9em}th,td{border:1px solid #ccc;padding:4px 8px;vertical-align:top}"
           "th{background:#eef3fa}img{max-width:100%;border:1px solid #eee}h1,h2{color:#2b5c9e}blockquote{color:#444;border-left:3px solid #ccc;margin-left:0;padding-left:1em}")
    html = out.with_suffix(".html")
    html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Brain Weather: master report</title><style>{css}</style></head><body>{body}</body></html>", encoding="utf-8")
    print("HTML with embedded figures ->", html.relative_to(ROOT), f"{html.stat().st_size/1e6:.1f} MB")
