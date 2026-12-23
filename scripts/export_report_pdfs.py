"""YZM5110 Türkçe ve İngilizce Markdown raporlarını çift sütunlu IEEE A4 PDF formatında derler."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import markdown
import weasyprint

_IEEE_CSS = """
@page {
    size: A4;
    margin: 13.5mm 13mm 14.5mm 13mm;
    @top-left {
        content: "YZM5110 — MULTIMODAL LEARNING PRACTICAL PROJECT (DEC. 2026)";
        font-family: "Liberation Serif", "Times New Roman", "DejaVu Serif", serif;
        font-size: 7.2pt;
        color: #333333;
        letter-spacing: 0.3pt;
    }
    @bottom-center {
        content: counter(page);
        font-family: "Liberation Serif", "Times New Roman", "DejaVu Serif", serif;
        font-size: 8.5pt;
        color: #000000;
    }
}
@page :first {
    @top-left {
        content: "";
    }
}
body {
    font-family: "Liberation Serif", "Times New Roman", "DejaVu Serif", Georgia, serif;
    font-size: 8.65pt;
    line-height: 1.27;
    color: #000000;
    margin: 0;
    padding: 0;
}
.ieee-header {
    text-align: center;
    margin-bottom: 9pt;
    padding-bottom: 6pt;
    border-bottom: 0.6pt solid #000000;
}
.ieee-header h1 {
    font-family: "Liberation Serif", "Times New Roman", "DejaVu Serif", serif;
    font-size: 16.5pt;
    font-weight: bold;
    line-height: 1.18;
    color: #000000;
    margin: 0 0 6pt 0;
    border: none;
    padding: 0;
}
.ieee-header p {
    text-align: center;
    font-size: 9.0pt;
    line-height: 1.32;
    margin: 1.5pt 0;
    color: #000000;
}
.ieee-columns {
    column-count: 2;
    column-gap: 5.2mm;
    column-fill: balance;
}
.span-all {
    column-span: all;
    margin: 5pt 0 6pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
}
.col-box {
    margin: 4pt 0 5pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
}
h2 {
    font-family: "Liberation Serif", "Times New Roman", "DejaVu Serif", serif;
    font-size: 9.6pt;
    font-weight: bold;
    text-transform: uppercase;
    text-align: center;
    letter-spacing: 0.35pt;
    color: #000000;
    margin-top: 8.5pt;
    margin-bottom: 3.5pt;
    border: none;
    padding: 0;
    break-after: avoid;
    page-break-after: avoid;
}
h3 {
    font-family: "Liberation Serif", "Times New Roman", "DejaVu Serif", serif;
    font-size: 8.9pt;
    font-weight: normal;
    font-style: italic;
    text-align: left;
    color: #000000;
    margin-top: 5.5pt;
    margin-bottom: 2.2pt;
    break-after: avoid;
    page-break-after: avoid;
}
p, li {
    text-align: justify;
    margin-top: 0;
    margin-bottom: 3.2pt;
}
.ieee-abstract p {
    font-size: 8.2pt;
    line-height: 1.24;
    font-weight: bold;
    margin-bottom: 3.5pt;
}
ul, ol {
    margin-top: 1.5pt;
    margin-bottom: 3.8pt;
    padding-left: 13pt;
}
code {
    font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
    font-size: 7.8pt;
    background: transparent;
    color: #000000;
    padding: 0;
}
.tbl-cap {
    font-family: "Liberation Serif", "Times New Roman", serif;
    font-size: 7.7pt;
    text-align: center;
    text-transform: uppercase;
    letter-spacing: 0.2pt;
    color: #000000;
    margin: 2pt 0 2.2pt 0;
    font-weight: bold;
    break-after: avoid;
}
.fig-cap {
    font-family: "Liberation Serif", "Times New Roman", serif;
    font-size: 7.75pt;
    line-height: 1.22;
    text-align: justify;
    color: #000000;
    margin: 2.2pt 0 3pt 0;
}
table {
    width: 100%;
    border-collapse: collapse;
    border-top: 1.1pt solid #000000;
    border-bottom: 1.1pt solid #000000;
    margin: 1.5pt 0 4pt 0;
    font-family: "Liberation Serif", "Times New Roman", serif;
    font-size: 7.5pt;
    line-height: 1.20;
    break-inside: avoid;
    page-break-inside: avoid;
}
th {
    background: transparent;
    color: #000000;
    font-weight: bold;
    padding: 2.4pt 3.2pt;
    border-top: none;
    border-left: none;
    border-right: none;
    border-bottom: 0.65pt solid #000000;
    text-align: left;
}
td {
    background: transparent;
    color: #000000;
    padding: 2.0pt 3.2pt;
    border-top: none;
    border-left: none;
    border-right: none;
    border-bottom: 0.25pt solid #d1d5db;
    vertical-align: top;
}
tr:last-child td {
    border-bottom: none;
}
img {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 2pt auto;
    break-inside: avoid;
    page-break-inside: avoid;
}
.img-arch img {
    max-height: 84mm;
    width: auto;
}
.img-hud img {
    max-height: 76mm;
    width: auto;
}
.img-chart img {
    max-height: 48mm;
    width: auto;
}
hr {
    border: none;
    border-top: 0.5pt solid #000000;
    margin: 5pt 0;
}
.math-block {
    font-family: "Liberation Serif", "Times New Roman", serif;
    font-size: 8.5pt;
    text-align: center;
    padding: 2.5pt 4pt;
    margin: 3pt 0;
    color: #000000;
}
.math-inline {
    font-family: "Liberation Serif", "Times New Roman", serif;
    font-style: italic;
}
.refs ul {
    list-style: none;
    padding-left: 0;
    margin-left: 0;
}
.refs p, .refs li {
    font-size: 7.75pt;
    line-height: 1.22;
    margin-bottom: 2.4pt;
    text-indent: -12pt;
    padding-left: 12pt;
}
"""


def _latex_expr_to_html(expr: str) -> str:
    """Rapor içindeki LaTeX matematik ifadelerini temiz siyah-beyaz IEEE tipografisine çevirir."""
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
    s = s.replace(r"\tau", "τ").replace(r"\lambda", "λ").replace(r"\Delta", "Δ")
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


def _render_md_fragment(md_fragment: str) -> str:
    """Tek bir Markdown parçasını matematik ve özel IEEE sınıf işaretleriyle HTML'e çevirir."""
    raw = _ensure_blank_lines_for_python_markdown(md_fragment)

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

    # Özel HTML yorum bloklarını (`<!-- span:cls --> ... <!-- /span -->`) div sarmalayıcılarına çevir
    def _replace_block(match: re.Match[str]) -> str:
        cls_name = match.group(1).strip() or "span-all"
        inner_html = markdown.markdown(match.group(2).strip(), extensions=["tables", "fenced_code"])
        return f'\n<div class="{cls_name}">{inner_html}</div>\n'

    raw = re.sub(
        r"<!--\s*box:([a-zA-Z0-9_\-\s]+)\s*-->(.+?)<!--\s*/box\s*-->",
        _replace_block,
        raw,
        flags=re.DOTALL,
    )

    html = markdown.markdown(raw, extensions=["tables", "fenced_code"])
    # Tablo ve şekil başlıklarını IEEE sınıfıyla biçimlendir
    html = re.sub(
        r"<p><strong>((?:TABLO|TABLE)\s+[IVX]+:.+?)</strong></p>",
        r'<div class="tbl-cap">\1</div>',
        html,
    )
    html = re.sub(
        r"<p><em>((?:Şekil|Fig\.)\s+\d+\..+?)</em></p>",
        r'<div class="fig-cap">\1</div>',
        html,
    )
    return html


def _convert_markdown_to_pdf(md_path: Path, pdf_path: Path, lang: str = "en") -> None:
    text = md_path.read_text(encoding="utf-8")
    if "\n---\n" in text:
        header_md, body_md = text.split("\n---\n", 1)
    else:
        header_md, body_md = "", text

    header_html = _render_md_fragment(header_md) if header_md else ""
    body_html = _render_md_fragment(body_md)

    full_html = (
        f"<!DOCTYPE html><html lang='{lang}'><head><meta charset='utf-8'>"
        f"<style>{_IEEE_CSS}</style></head><body>"
        f"<header class='ieee-header'>{header_html}</header>"
        f"<main class='ieee-columns'>{body_html}</main>"
        "</body></html>"
    )
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    weasyprint.HTML(string=full_html, base_url=str(md_path.parent.resolve())).write_pdf(
        str(pdf_path)
    )


def main() -> None:
    """Mevcut YZM5110 IEEE Markdown raporlarını PDF'e derler (`Turhan_YZM5110_Practical_{TR,EN}.pdf`)."""
    report_dir = Path(__file__).resolve().parent.parent.parent / "YZM5110-M1"
    tr_md = report_dir / "YZM5110_Practical_Report_TR.md"
    en_md = report_dir / "YZM5110_Practical_Report_EN.md"

    produced: list[Path] = []
    if tr_md.exists():
        tr_pdf = report_dir / "Turhan_YZM5110_Practical_TR.pdf"
        _convert_markdown_to_pdf(tr_md, tr_pdf, lang="tr")
        produced.append(tr_pdf)

    if en_md.exists():
        en_pdf = report_dir / "Turhan_YZM5110_Practical_EN.pdf"
        default_pdf = report_dir / "Turhan_YZM5110_Practical.pdf"
        _convert_markdown_to_pdf(en_md, en_pdf, lang="en")
        shutil.copy2(en_pdf, default_pdf)
        produced.extend([en_pdf, default_pdf])

    print("[OK] Üretilen IEEE PDF raporları:")
    for p in produced:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
