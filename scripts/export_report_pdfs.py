"""YZM5110 Türkçe ve İngilizce Markdown raporlarını akademik A4 PDF olarak dışa aktarır."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import markdown
import weasyprint

_ACADEMIC_CSS = """
@page {
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
    @bottom-right {
        content: counter(page) " / " counter(pages);
        font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
        font-size: 8.5pt;
        color: #64748b;
    }
}
body {
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
    font-size: 9.8pt;
    line-height: 1.44;
    color: #0f172a;
}
h1 {
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 15.5pt;
    line-height: 1.25;
    color: #0f172a;
    margin-top: 0;
    margin-bottom: 8pt;
    border-bottom: 1.6pt solid #1e3a8a;
    padding-bottom: 5pt;
}
h2 {
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 12pt;
    color: #1e3a8a;
    margin-top: 13pt;
    margin-bottom: 5pt;
    border-bottom: 0.7pt solid #cbd5e1;
    padding-bottom: 2pt;
    page-break-after: avoid;
}
h3 {
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 10.3pt;
    color: #1e293b;
    margin-top: 9pt;
    margin-bottom: 4pt;
    page-break-after: avoid;
}
p, li {
    text-align: justify;
    margin-top: 3pt;
    margin-bottom: 4pt;
}
ul, ol {
    margin-top: 3pt;
    margin-bottom: 5pt;
    padding-left: 16pt;
}
code {
    font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
    font-size: 8.5pt;
    background: #f1f5f9;
    padding: 1pt 3pt;
    border-radius: 2pt;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 7pt 0 9pt 0;
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 8.0pt;
    page-break-inside: avoid;
}
th {
    background: #1e3a8a;
    color: #ffffff;
    font-weight: bold;
    padding: 4pt 5pt;
    border: 0.6pt solid #1e3a8a;
    text-align: left;
}
th code {
    background: rgba(255, 255, 255, 0.18);
    color: #ffffff;
}
td {
    padding: 3.5pt 5pt;
    border: 0.5pt solid #cbd5e1;
    vertical-align: top;
}
tr:nth-child(even) td {
    background: #f8fafc;
}
img {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 8pt auto;
    page-break-inside: avoid;
}
hr {
    border: none;
    border-top: 0.7pt solid #cbd5e1;
    margin: 8pt 0;
}
.math-block {
    font-family: "Liberation Serif", "DejaVu Serif", serif;
    font-size: 9.8pt;
    text-align: center;
    background: #f8fafc;
    border: 0.5pt solid #e2e8f0;
    border-radius: 4pt;
    padding: 5pt 8pt;
    margin: 6pt 0;
}
.math-inline {
    font-family: "Liberation Serif", "DejaVu Serif", serif;
    font-style: italic;
}
"""


def _latex_expr_to_html(expr: str) -> str:
    """Rapor içindeki temel LaTeX matematik ifadelerini temiz HTML tipografisine çevirir."""
    s = expr.strip()
    s = s.replace(r"\!", "").replace(r"\,", " ").replace(r"\;", " ")
    s = s.replace(r"\_", "&#95;")
    s = s.replace(r"\left(", "(").replace(r"\right)", ")")
    s = s.replace(r"\times", "×").replace(r"\cdot", "·")
    s = s.replace(r"\le", "≤").replace(r"\ge", "≥").replace(r"\in", "∈")
    s = s.replace(r"\to", "→").replace(r"\rightarrow", "→")
    s = s.replace(r"\sum_i", "∑<sub>i</sub>")
    s = s.replace(r"\|", "∥")
    s = re.sub(r"\\(?:text|operatorname|mathrm)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbb\{([A-Z])\}", r"<b>\1</b>", s)
    s = s.replace(r"\min", "min").replace(r"\max", "max").replace(r"\ln", "ln")
    s = s.replace(r"\tau", "τ").replace(r"\lambda", "λ")
    s = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_([a-zA-Z0-9])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([a-zA-Z0-9])", r"<sup>\1</sup>", s)
    return s


def _ensure_blank_lines_for_python_markdown(md_text: str) -> str:
    """`python-markdown` için liste ve tablo bloklarından önce boş satır bulunmasını garantiler."""
    out: list[str] = []
    in_table = False
    in_list = False
    for line in md_text.splitlines():
        stripped = line.strip()
        is_table = stripped.startswith("|") and stripped.endswith("|")
        is_list = bool(re.match(r"^(\d+\.\s+|[-*]\s+)", stripped))
        if is_table and not in_table and out and out[-1].strip() != "":
            out.append("")
        if is_list and not in_list and out and out[-1].strip() != "":
            out.append("")
        out.append(line)
        in_table = is_table
        in_list = is_list
    return "\n".join(out)


def _convert_markdown_to_pdf(md_path: Path, pdf_path: Path) -> None:
    raw = _ensure_blank_lines_for_python_markdown(md_path.read_text(encoding="utf-8"))

    # Display math $$...$$
    raw = re.sub(
        r"\$\$(.+?)\$\$",
        lambda m: f'<div class="math-block">{_latex_expr_to_html(m.group(1))}</div>',
        raw,
        flags=re.DOTALL,
    )
    # Inline math $...$
    raw = re.sub(
        r"(?<!\$)\$([^\$\n]+?)\$(?!\$)",
        lambda m: f'<span class="math-inline">{_latex_expr_to_html(m.group(1))}</span>',
        raw,
    )

    html_body = markdown.markdown(raw, extensions=["tables", "fenced_code"])
    full_html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<style>{_ACADEMIC_CSS}</style></head><body>{html_body}</body></html>"
    )
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    weasyprint.HTML(string=full_html, base_url=str(md_path.parent.resolve())).write_pdf(
        str(pdf_path)
    )


def main() -> None:
    """TR ve EN raporlarını PDF'e derler ve `<LastName>_YZM5110_Practical.pdf` dosyasını oluşturur."""
    report_dir = Path(__file__).resolve().parent.parent.parent / "YZM5110-M1"
    tr_md = report_dir / "YZM5110_Practical_Report_TR.md"
    en_md = report_dir / "YZM5110_Practical_Report_EN.md"

    # Ana YZM5110_Practical_Report.md dosyasını da güncel TR versiyonuyla senkron tut
    shutil.copy2(tr_md, report_dir / "YZM5110_Practical_Report.md")

    tr_pdf = report_dir / "Turhan_YZM5110_Practical_TR.pdf"
    en_pdf = report_dir / "Turhan_YZM5110_Practical_EN.pdf"
    default_pdf = report_dir / "Turhan_YZM5110_Practical.pdf"

    _convert_markdown_to_pdf(tr_md, tr_pdf)
    _convert_markdown_to_pdf(en_md, en_pdf)
    shutil.copy2(en_pdf, default_pdf)
    print(f"[OK] Üretilen PDF raporları:\n  - {tr_pdf}\n  - {en_pdf}\n  - {default_pdf}")


if __name__ == "__main__":
    main()
