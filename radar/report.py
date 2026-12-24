"""Weekly_CS_Action_Pack.xlsx: three tabs, tier colours, frozen headers."""
from __future__ import annotations

import io

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

FILENAME = "Weekly_CS_Action_Pack.xlsx"
TIER_ORDER = {"Critical": 0, "Watch": 1, "Healthy": 2}

_HEADER_FILL = PatternFill("solid", start_color="1F2A44")
_HEADER_FONT = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
_BODY_FONT = Font(name="Calibri", size=10)
_THIN = Side(style="thin", color="D9DEE7")
_BORDER = Border(bottom=_THIN)
_TIER_STYLE = {
    "Critical": (PatternFill("solid", start_color="FBDAD7"), Font(name="Calibri", size=10, bold=True, color="9B1C1C")),
    "Watch": (PatternFill("solid", start_color="FDEFC7"), Font(name="Calibri", size=10, bold=True, color="7A5200")),
    "Healthy": (PatternFill("solid", start_color="D8F0E0"), Font(name="Calibri", size=10, bold=True, color="1B6B3A")),
}


def _text(value):
    """Ticket text is untrusted: stop Excel from reading it as a formula."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return value if isinstance(value, str) else str(value)


def _put(ws, row: int, col: int, value, *, number_format: str | None = None, wrap: bool = False,
         align: str | None = None):
    cell = ws.cell(row=row, column=col)
    if isinstance(value, str):
        cell.value = value
        cell.data_type = "s"          # always plain text, even if it starts with = + - @
    else:
        cell.value = value
    cell.font = _BODY_FONT
    cell.border = _BORDER
    cell.alignment = Alignment(vertical="top", wrap_text=wrap, horizontal=align)
    if number_format:
        cell.number_format = number_format
    return cell


def _sheet(wb: Workbook, title: str, headers: list[str], widths: list[int], first: bool = False):
    ws = wb.active if first else wb.create_sheet()
    ws.title = title
    for c, (h, w) in enumerate(zip(headers, widths), start=1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.fill, cell.font = _HEADER_FILL, _HEADER_FONT
        cell.alignment = Alignment(vertical="center", horizontal="left", wrap_text=True)
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.row_dimensions[1].height = 24
    ws.freeze_panes = "A2"
    ws.sheet_view.showGridLines = False
    return ws


def build_workbook(accounts: pd.DataFrame, clusters: pd.DataFrame, tickets: pd.DataFrame) -> bytes:
    wb = Workbook()

    # ---------------------------------------------------------- At_Risk_Accounts
    ws = _sheet(
        wb, "At_Risk_Accounts",
        ["Account", "Risk Tier", "Risk Score", "MRR ($)", "Tickets (14 days)", "Velocity Ratio", "Main Reason"],
        [30, 12, 11, 12, 16, 14, 90], first=True,
    )
    acc = accounts.copy()
    acc["_t"] = acc["tier"].map(TIER_ORDER)
    acc = acc.sort_values(["_t", "score", "mrr"], ascending=[True, False, False])
    for r, row in enumerate(acc.itertuples(), start=2):
        _put(ws, r, 1, _text(row.account_name), align="left")
        fill, font = _TIER_STYLE.get(row.tier, _TIER_STYLE["Healthy"])
        c = _put(ws, r, 2, _text(row.tier), align="center")
        c.fill, c.font = fill, font
        _put(ws, r, 3, float(row.score), number_format="0.0", align="center")
        _put(ws, r, 4, float(row.mrr), number_format="$#,##0")
        _put(ws, r, 5, int(row.tickets_14d), number_format="0", align="center")
        _put(ws, r, 6, float(row.velocity_ratio), number_format='0.0"x"', align="center")
        _put(ws, r, 7, _text(row.reason), wrap=True)
    ws.auto_filter.ref = f"A1:G{max(2, len(acc) + 1)}"
    ws.freeze_panes = "B2"            # header row and account name stay in view

    # ---------------------------------------------------------- Top_Bug_Clusters
    ws = _sheet(
        wb, "Top_Bug_Clusters",
        ["Cluster", "Cluster Label", "Tickets", "Affected Accounts", "MRR at Risk ($)", "Sample Quote"],
        [10, 38, 10, 18, 17, 100],
    )
    for r, row in enumerate(clusters.itertuples(), start=2):
        _put(ws, r, 1, _text(row.cluster_id), align="center")
        _put(ws, r, 2, _text(row.label), wrap=True)
        _put(ws, r, 3, int(row.tickets), number_format="0", align="center")
        _put(ws, r, 4, int(row.accounts_affected), number_format="0", align="center")
        _put(ws, r, 5, float(row.mrr_at_risk), number_format="$#,##0")
        _put(ws, r, 6, _text(row.sample_quote), wrap=True)
    ws.auto_filter.ref = f"A1:F{max(2, len(clusters) + 1)}"

    # ----------------------------------------------------------- Tagged_Tickets
    ws = _sheet(
        wb, "Tagged_Tickets",
        ["Ticket ID", "Account", "Created", "Status", "Subject", "Description (personal data masked)",
         "Predicted Category", "Escalation Phrases", "Cluster", "Cluster Label"],
        [13, 28, 17, 11, 38, 80, 20, 28, 9, 34],
    )
    tk = tickets.sort_values("created_at", ascending=False)
    for r, row in enumerate(tk.itertuples(), start=2):
        _put(ws, r, 1, _text(row.ticket_id))
        _put(ws, r, 2, _text(row.account_name))
        _put(ws, r, 3, pd.Timestamp(row.created_at).to_pydatetime(), number_format="yyyy-mm-dd hh:mm")
        _put(ws, r, 4, _text(row.status))
        _put(ws, r, 5, _text(row.subject), wrap=True)
        _put(ws, r, 6, _text(row.body), wrap=True)
        _put(ws, r, 7, _text(row.category).replace("_", " "))
        _put(ws, r, 8, _text(row.escalation_phrases), wrap=True)
        _put(ws, r, 9, _text(row.cluster_id), align="center")
        _put(ws, r, 10, _text(row.cluster_label), wrap=True)
    ws.auto_filter.ref = f"A1:J{max(2, len(tk) + 1)}"

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
