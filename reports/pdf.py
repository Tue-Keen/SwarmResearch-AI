"""Converts a Markdown report to PDF with ReportLab (no system libraries needed)."""

from __future__ import annotations

import io
import logging
import os
from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import markdown
from bs4 import BeautifulSoup, NavigableString, Tag
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFError, TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

log = logging.getLogger("swarmresearch.pdf")
_INLINE = {"strong": "b", "b": "b", "em": "i", "i": "i"}
_WIDTHS = {
    ("Claim", "Statement", "Status", "Why", "Evidence"): (0.08, 0.34, 0.15, 0.31, 0.12),
    ("ID", "Metric", "Entity", "Period", "Value", "Source"): (0.07, 0.31, 0.17, 0.15, 0.2, 0.1),
}


@lru_cache(maxsize=1)
def _fonts() -> tuple[str, str]:
    """A Unicode font if the system has one; the built-in fonts cover only Latin text."""
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    choices = [
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), "DejaVuSans-Bold.ttf"),
        (windows / "arial.ttf", "arialbd.ttf"),
        (Path("/System/Library/Fonts/Supplemental/Arial.ttf"), "Arial Bold.ttf"),
    ]
    for regular, bold in choices:
        try:
            pdfmetrics.registerFont(TTFont("Body", str(regular)))
            pdfmetrics.registerFont(TTFont("Body-Bold", str(regular.with_name(bold))))
        except (OSError, TTFError):
            continue
        pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")
        return "Body", "Body-Bold"
    log.warning("No Unicode font found; the PDF will show only Latin characters")
    return "Helvetica", "Helvetica-Bold"


def _styles() -> dict[str, ParagraphStyle]:
    regular, bold = _fonts()
    ink = colors.HexColor("#1f2933")
    body = ParagraphStyle("body", fontName=regular, fontSize=10, leading=14.5, textColor=ink, spaceAfter=7)
    return {
        "p": body,
        "li": ParagraphStyle("li", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=4),
        "h1": ParagraphStyle("h1", parent=body, fontName=bold, fontSize=19, leading=24, spaceAfter=8),
        "h2": ParagraphStyle(
            "h2", parent=body, fontName=bold, fontSize=13, leading=17, spaceBefore=12, spaceAfter=6, keepWithNext=1
        ),
        "h3": ParagraphStyle("h3", parent=body, fontName=bold, fontSize=11, leading=15, spaceBefore=6, keepWithNext=1),
        "td": ParagraphStyle("td", parent=body, fontSize=8, leading=10.5, spaceAfter=0, splitLongWords=1),
        "th": ParagraphStyle("th", parent=body, fontName=bold, fontSize=8, leading=10.5, spaceAfter=0),
    }


def _inline(node: Tag) -> str:
    parts = []
    for child in node.children:
        if isinstance(child, NavigableString):
            parts.append(escape(str(child)))
        elif child.name == "br":
            parts.append("<br/>")
        elif child.name in _INLINE:
            tag = _INLINE[child.name]
            parts.append(f"<{tag}>{_inline(child)}</{tag}>")
        elif child.name == "a" and str(child.get("href", "")).startswith(("http://", "https://")):
            parts.append(f'<a href={quoteattr(child["href"])} color="#1d5fa8">{_inline(child)}</a>')
        elif child.name not in ("ul", "ol", "script", "style"):
            parts.append(_inline(child))
    return "".join(parts)


def _table(node: Tag, styles: dict[str, ParagraphStyle], width: float) -> Table:
    rows = [[Paragraph(_inline(c), styles[c.name]) for c in row.find_all(["th", "td"])] for row in node.find_all("tr")]
    headers = tuple(c.get_text() for c in node.find_all("th"))
    shares = _WIDTHS.get(headers) or [1 / len(rows[0])] * len(rows[0])
    table = Table(rows, colWidths=[width * s for s in shares], repeatRows=1, splitInRow=1)
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f6")),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d2dc")),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def markdown_to_pdf(text: str, title: str) -> bytes:
    # Raw HTML in the Markdown is dropped by _inline, which keeps only known tags.
    html = markdown.markdown(text, extensions=["tables", "sane_lists"])
    soup = BeautifulSoup(html, "html.parser")
    styles = _styles()
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer, pagesize=A4, title=title, author="SwarmResearch AI",
        leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
    )  # fmt: skip
    story = []
    for node in soup.find_all(True, recursive=False):
        if node.name in ("ul", "ol"):
            for number, item in enumerate(node.find_all("li"), 1):
                bullet = f"{number}." if node.name == "ol" else "•"
                story.append(Paragraph(_inline(item), styles["li"], bulletText=bullet))
        elif node.name == "table":
            story += [_table(node, styles, document.width), Spacer(1, 8)]
        elif node.name in ("h1", "h2"):
            story.append(Paragraph(_inline(node), styles[node.name]))
        elif node.name.startswith("h") and node.name != "hr":
            story.append(Paragraph(_inline(node), styles["h3"]))
        elif markup := _inline(node).strip():
            story.append(Paragraph(markup, styles["p"]))

    regular = _fonts()[0]

    def footer(canvas, doc) -> None:
        canvas.setFont(regular, 8)
        canvas.setFillColor(colors.HexColor("#66727f"))
        canvas.drawRightString(A4[0] - 20 * mm, 10 * mm, f"Page {doc.page}")

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
