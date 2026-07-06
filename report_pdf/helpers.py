import re
import textwrap
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, Table, TableStyle, Spacer
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT

# ── Palette ───────────────────────────────────────────────────────────────────
DARK_BLUE    = colors.HexColor("#0D2B4E")
MID_BLUE     = colors.HexColor("#1A5276")
ACCENT       = colors.HexColor("#2E86C1")
LIGHT_BLUE   = colors.HexColor("#D6EAF8")
AMBER        = colors.HexColor("#D4AC0D")
LIGHT_AMBER  = colors.HexColor("#FEF9E7")
RED          = colors.HexColor("#A93226")
GREEN        = colors.HexColor("#1E8449")
LIGHT_GREEN  = colors.HexColor("#D5F5E3")
PURPLE       = colors.HexColor("#6C3483")
LIGHT_PURPLE = colors.HexColor("#F4ECF7")
GRAY         = colors.HexColor("#566573")
LIGHT_GRAY   = colors.HexColor("#F2F3F4")
WHITE        = colors.white

# Persona colour map — matches your PERSONAS dict keys
PERSONA_COLORS = {
    "Freight_Driver":     (colors.HexColor("#EAF2FF"), colors.HexColor("#1A5276")),
    "Pedestrian":         (LIGHT_GREEN,                GREEN),
    "Cyclist":            (colors.HexColor("#FDEDEC"),  RED),
    "Disability_Elderly": (LIGHT_PURPLE,               PURPLE),
    "Child_Pedestrian":   (LIGHT_AMBER,                AMBER),
    "Driver":             (colors.HexColor("#EBF5FB"),  ACCENT),
}
PERSONA_EMOJI = {
    "Freight_Driver":     "🚛",
    "Pedestrian":         "🚶",
    "Cyclist":            "🚴",
    "Older_Adult_Person_with_Disability": "♿",
    "Child_Pedestrian":   "🧒",
    "Driver":             "🚗",
}
TRACK_COLORS = {"compliance": MID_BLUE, "innovation": GREEN}
COST_COLORS  = {"Low": GREEN, "Medium": AMBER, "High": RED}

# ── Style factory ─────────────────────────────────────────────────────────────
_BASE = getSampleStyleSheet()

def _s(name: str, **kw) -> ParagraphStyle:
    return ParagraphStyle(name, parent=_BASE["Normal"], **kw)

T_COVER  = _s("T_Cover",  fontSize=26, textColor=WHITE, alignment=TA_CENTER,
               fontName="Helvetica-Bold", leading=34, spaceAfter=6)
T_SUB    = _s("T_Sub",    fontSize=12, textColor=LIGHT_BLUE, alignment=TA_CENTER,
               fontName="Helvetica", leading=17, spaceAfter=4)
CH       = _s("CH",       fontSize=14, textColor=WHITE, fontName="Helvetica-Bold",
               leading=20, leftIndent=10)
SEC      = _s("SEC",      fontSize=12, textColor=DARK_BLUE, fontName="Helvetica-Bold",
               leading=16, spaceBefore=8, spaceAfter=4)
SUB      = _s("SUB",      fontSize=10, textColor=MID_BLUE,  fontName="Helvetica-Bold",
               leading=14, spaceBefore=5, spaceAfter=3)
BODY     = _s("BODY",     fontSize=9.5, textColor=colors.HexColor("#1C2833"),
               leading=14, spaceBefore=2, spaceAfter=3, alignment=TA_JUSTIFY)
BODY_L   = _s("BODY_L",   fontSize=9.5, textColor=colors.HexColor("#1C2833"),
               leading=14, spaceBefore=2, spaceAfter=3, alignment=TA_LEFT)
BULL     = _s("BULL",     fontSize=9.5, textColor=colors.HexColor("#1C2833"),
               leading=13, spaceBefore=1, spaceAfter=1, leftIndent=14, bulletIndent=5)
SML      = _s("SML",      fontSize=8.5, textColor=GRAY, fontName="Helvetica-Oblique",
               alignment=TA_CENTER, leading=12, spaceAfter=2)
TH       = _s("TH",       fontSize=8.3, textColor=WHITE, fontName="Helvetica-Bold",
               alignment=TA_CENTER, leading=12)
TC       = _s("TC",       fontSize=8.0, textColor=DARK_BLUE, alignment=TA_CENTER, leading=10)
TCL      = _s("TCL",      fontSize=8.0, textColor=DARK_BLUE, alignment=TA_LEFT, leading=12)
CITE     = _s("CITE",     fontSize=8.5, textColor=MID_BLUE, fontName="Helvetica-Oblique",
               leading=12, leftIndent=10)
ARCH_Q   = _s("ARCH_Q",   fontSize=9.5, textColor=DARK_BLUE, leading=14,
               leftIndent=12, fontName="Helvetica-Oblique", alignment=TA_JUSTIFY)

PAGE_W = 6.8 * inch   # usable width (8.5 - 2×0.85 margins)

# ── Layout helpers ────────────────────────────────────────────────────────────

def _banner(text: str, color=MID_BLUE, text_style=None) -> Table:
    st = text_style or CH
    t = Table([[Paragraph(text, st)]], colWidths=[PAGE_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), color),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING",   (0, 0), (-1, -1), 14),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 14),
    ]))
    return t


def _box(text_or_para, bg=LIGHT_BLUE, border=ACCENT) -> Table:
    cell = text_or_para if not isinstance(text_or_para, str) else Paragraph(text_or_para, BODY)
    t = Table([[cell]], colWidths=[PAGE_W])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), bg),
        ("BOX",           (0, 0), (-1, -1), 1.5, border),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING",   (0, 0), (-1, -1), 12),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 12),
    ]))
    return t


def _score_bar(score: float, max_score: float = 5.0, width: float = 1.2 * inch) -> str:
    """Return a crude text-based bar for the score."""
    filled = round(score / max_score * 10)
    bar = "█" * filled + "░" * (10 - filled)
    return f"{score:.2f}  {bar}"


def _colored_badge(text: str, bg: colors.Color, fg: colors.Color = WHITE,
                   pad_h: int = 4, pad_v: int = 3) -> Table:
    st = _s(f"badge_{id(text)}", fontSize=8.5, textColor=fg,
            fontName="Helvetica-Bold", alignment=TA_CENTER, leading=11)
    t = Table([[Paragraph(text, st)]], colWidths=[0.9 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), bg),
        ("TOPPADDING",    (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
        ("LEFTPADDING",   (0, 0), (-1, -1), pad_h),
        ("RIGHTPADDING",  (0, 0), (-1, -1), pad_h),
    ]))
    return t


def _wrap(text: str, width: int = 90) -> str:
    """Wrap long text for PDF cells."""
    return "\n".join(textwrap.wrap(text, width)) if text else ""


def _safe(text: str) -> str:
    """Escape XML special characters for Paragraph."""
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _soft_wrap(text: str) -> str:
    """Add break opportunities to compact technical labels before PDF rendering."""
    text = str(text or "")
    text = text.replace("_", "_ ").replace("/", "/ ").replace("|", " | ")
    text = re.sub(r"(?<=[a-z])-(?=[A-Za-z])", "- ", text)
    return text
