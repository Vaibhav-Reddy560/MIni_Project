"""PathOS's building blocks as HTML: ContentTile, GroupedRows with RowDivider, SignalGlyph,
DeckSectionHeader, chips and metrics, with the app's measurements.

Rows copy the app's row exactly: 14 pt between glyph and text, a 40 pt glyph, a one-line headline
over a one-line detail, 14/12 padding, dividers inset 72 pt. Text is sentence case; anything longer
than a line goes behind "More".
"""
from __future__ import annotations

from html import escape

from .palette import DEEP, ELEVATED, ICE, MIST, ROLES, VOID, rgba

FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", system-ui, "Helvetica Neue", sans-serif'

# Plain line icons (24 × 24, stroked), standing in for SF Symbols on the web.
ICONS = {
    "calendar": '<rect x="3.5" y="5" width="17" height="15.5" rx="3"/><path d="M3.5 10h17M8 3v4M16 3v4"/>',
    "book": '<path d="M2.5 9.5 12 5l9.5 4.5L12 14z"/><path d="M6.5 11.5v4c0 1.4 2.5 2.8 5.5 2.8s5.5-1.4 5.5-2.8v-4M21.5 9.5v5"/>',
    "mail": '<rect x="3" y="5" width="18" height="14" rx="3"/><path d="m3.5 7.5 8.5 6 8.5-6"/>',
    "task": '<rect x="4" y="4" width="16" height="16" rx="4"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    "event": '<path d="M12 3.5l2 5.5 5.5 2-5.5 2-2 5.5-2-5.5L4.5 11l5.5-2z"/>',
    "metro": '<rect x="5.5" y="3" width="13" height="14" rx="3.5"/><path d="M5.5 10.5h13M9 21l1.2-4M15 21l-1.2-4M9 14h.01M15 14h.01"/>',
    "walk": '<circle cx="13" cy="4.5" r="1.8"/><path d="M10.5 21l1.8-6 2.7 2.5V21M8 12.5l1.8-3.8 3.7-1 2 3.8 2.5 1M12.3 15l-1-5"/>',
    "car": '<path d="M4 16v-3.5L6.2 7h11.6l2.2 5.5V16a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1z"/><path d="M4 12.5h16M7.5 17v2M16.5 17v2"/>',
    "auto": '<path d="M4 17V9a4 4 0 0 1 4-4h7l5 6v6z"/><path d="M4 11h16"/><circle cx="7.5" cy="17.5" r="1.8"/><circle cx="16.5" cy="17.5" r="1.8"/>',
    "bike": '<circle cx="6" cy="16.5" r="3.2"/><circle cx="18" cy="16.5" r="3.2"/><path d="M6 16.5 10 9h5l3 7.5M10 9 8.5 6H6.5M15 9l-1.5-3H16"/>',
    "bus": '<rect x="4.5" y="3" width="15" height="15" rx="3"/><path d="M4.5 11h15M8 21v-3M16 21v-3M8 14.5h.01M16 14.5h.01"/>',
    "clock": '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>',
    "alert": '<path d="M12 4 3 19.5h18z"/><path d="M12 10v4.2M12 17h.01"/>',
    "xmark": '<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>',
    "check": '<path d="m5 12.5 4.5 4.5L19 7"/>',
    "rupee": '<path d="M7 4h10M7 8.5h10M7 4h2.5a4.5 4.5 0 0 1 0 9H7l7.5 7"/>',
    "leaf": '<path d="M5 19c0-8.5 5.5-14 14.5-14 0 9-5.5 14.5-14 14.5"/><path d="M5 19.5l7-7"/>',
    "rain": '<path d="M7 15a4 4 0 0 1 .4-8A6 6 0 0 1 18.8 9 3.5 3.5 0 0 1 18 15.9"/><path d="M8.5 18.5l-1 2.5M12.5 18.5l-1 2.5M16.5 18.5l-1 2.5"/>',
    "inbox": '<path d="M3.5 13 6.5 5h11l3 8v6H3.5z"/><path d="M3.5 13h5l1.2 2.2h4.6L15.5 13h5"/>',
    "table": '<rect x="3.5" y="4" width="17" height="16" rx="3"/><path d="M3.5 9.5h17M9.5 9.5V20M15 9.5V20"/>',
    "chart": '<path d="M5 20v-8M10 20V5M15 20v-6M20 20V9"/>',
    "pin": '<path d="M12 21s-6.5-5.9-6.5-11.5a6.5 6.5 0 0 1 13 0C18.5 15.1 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.3"/>',
    "home": '<path d="M4 11 12 4.5 20 11v9H4z"/><path d="M10 20v-5.5h4V20"/>',
    "lock": '<rect x="5" y="10.5" width="14" height="10" rx="2.5"/><path d="M8.5 10.5V7.5a3.5 3.5 0 0 1 7 0v3"/>',
    "route": '<circle cx="6" cy="18" r="2"/><circle cx="18" cy="6" r="2"/><path d="M8 18h7.5a3 3 0 0 0 0-6h-7a3 3 0 0 1 0-6H16"/>',
    "spark": '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M6 18l2.5-2.5M15.5 8.5 18 6"/>',
}
MODE_ICON = {"metro": "metro", "walk": "walk", "auto": "auto", "cab": "car", "bikeTaxi": "bike", "bike": "bike", "bus": "bus"}


def icon(name: str, size: float = 17) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS.get(name, ICONS["spark"])}</svg>')


def glyph(name: str, role: str | None = None, size: int = 40) -> str:
    """SignalGlyph: the symbol in its role's colour on a 14% disc of it (Ice on 8% with no role)."""
    colour = ROLES.get(role, ICE)
    fill = rgba(colour, 0.14) if role in ROLES else rgba(ICE, 0.08)
    return (f'<div class="po-glyph" style="width:{size}px;height:{size}px;color:{colour};background:{fill}">'
            f'{icon(name, round(size * 0.42, 1))}</div>')


def row(icon_name: str, title: str, detail: str = "", role: str | None = None, trail: str | None = None,
        sub_role: str | None = None, trail_sub: str | None = None) -> str:
    """A trailing readout: the number in Ice, the line under it in its role's colour (Mist with none)."""
    trail_html = ""
    if trail:
        sub_colour = ROLES.get(sub_role, MIST)
        trail_html = (f'<div class="po-trail"><div>{escape(trail)}</div>'
                      + (f'<div class="po-trail-sub" style="color:{sub_colour}">{escape(trail_sub)}</div>' if trail_sub else "")
                      + "</div>")
    return (f'<div class="po-row">{glyph(icon_name, role)}<div class="po-text">'
            f'<div class="po-headline" title="{escape(title)}">{escape(title)}</div>'
            + (f'<div class="po-sub" title="{escape(detail)}">{escape(detail)}</div>' if detail else "")
            + f"</div>{trail_html}</div>")


def rows(items: list[str]) -> str:
    """GroupedRows: rows in one tile, a hairline between each, inset past the glyph."""
    if not items:
        return ""
    return '<div class="po-tile po-rows">' + '<div class="po-divider"></div>'.join(items) + "</div>"


def tile(inner: str, padding: int = 16) -> str:
    return f'<div class="po-tile" style="padding:{padding}px">{inner}</div>'


def section(title: str, trailing: str | None = None) -> str:
    """DeckSectionHeader: footnote-weight Mist label, optional trailing note."""
    return (f'<div class="po-section"><span>{escape(title)}</span>'
            + (f"<span>{escape(trailing)}</span>" if trailing else "") + "</div>")


def chip(text: str, role: str | None = None, icon_name: str | None = None) -> str:
    colour = ROLES.get(role, MIST)
    dot = icon(icon_name, 13) if icon_name else f'<span class="po-dot" style="background:{colour}"></span>'
    return f'<span class="po-chip"><span style="color:{colour};display:inline-flex">{dot}</span>{escape(text)}</span>'


def chips(items: list[str]) -> str:
    return '<div class="po-chips">' + "".join(items) + "</div>"


def metric(value: str, unit: str = "", role: str | None = None, label: str | None = None) -> str:
    """MetricView: a monospaced number in Ice, its unit in the role's colour, an optional caption."""
    colour = ROLES.get(role, MIST)
    return ('<div class="po-metric">' + (f'<div class="po-metric-label">{escape(label)}</div>' if label else "")
            + f'<div><span class="po-metric-value">{escape(value)}</span>'
            + (f'<span class="po-metric-unit" style="color:{colour}">{escape(unit)}</span>' if unit else "") + "</div></div>")


def metrics(items: list[str]) -> str:
    return '<div class="po-metrics">' + '<div class="po-vrule"></div>'.join(items) + "</div>"


def more(bullets: list[str], label: str = "More") -> str:
    """Short text first; the rest behind a tap."""
    if not bullets:
        return ""
    return (f'<details class="po-more"><summary>{escape(label)}</summary><ul>'
            + "".join(f"<li>{escape(b)}</li>" for b in bullets) + "</ul></details>")


def bars(items: list[tuple[str, float, str, str | None]], scale: float | None = None) -> str:
    """Comparison bars: (label, value, shown text, role). The project's models take a role; the
    baselines (PathOS's own methods) stay Mist."""
    top = scale or max((v for _, v, _, _ in items), default=1) or 1
    out = []
    for label, value, shown, role in items:
        colour = ROLES.get(role, MIST)
        width = max(2.0, min(100.0, 100 * value / top))
        out.append(f'<div class="po-bar"><div class="po-bar-head"><span>{escape(label)}</span>'
                   f'<span class="po-bar-value" style="color:{ICE if role else MIST}">{escape(shown)}</span></div>'
                   f'<div class="po-bar-track"><div class="po-bar-fill" style="width:{width:.1f}%;background:{colour}'
                   f'{"" if role else ";opacity:.45"}"></div></div></div>')
    return '<div class="po-bars">' + "".join(out) + "</div>"


def empty(icon_name: str, title: str, detail: str) -> str:
    return rows([row(icon_name, title, detail)])


def note(text: str, role: str | None = None) -> str:
    colour = ROLES.get(role, MIST)
    return f'<div class="po-note" style="color:{colour}">{escape(text)}</div>'


def header(title: str, detail: str) -> str:
    return f'<div class="po-header"><div class="po-title">{escape(title)}</div><div class="po-header-sub">{escape(detail)}</div></div>'


CSS = f"""
:root {{
  --void: {VOID}; --deep: {DEEP}; --elevated: {ELEVATED}; --ice: {ICE}; --mist: {MIST};
  --aurora: {ROLES['you']}; --ion: {ROLES['world']}; --amber: {ROLES['attention']}; --coral: {ROLES['critical']};
  --hairline: {rgba(ICE, 0.06)}; --tile: {rgba(ELEVATED, 0.72)}; --glass: {rgba(ICE, 0.07)};
  color-scheme: dark;
}}
html, body {{ background: var(--void) !important; }}
gradio-app {{
  background:
    radial-gradient(55% 38% at 8% 0%, {rgba(ROLES['world'], 0.07)} 0%, transparent 72%),
    radial-gradient(45% 32% at 100% 100%, {rgba(ROLES['you'], 0.05)} 0%, transparent 72%),
    var(--void) !important;
  min-height: 100vh;
}}
.gradio-container {{ background: transparent !important; max-width: 1080px !important; width: min(1080px, 100%) !important;
  margin: 0 auto !important; font-family: {FONT} !important; color: var(--ice); }}
.gradio-container .main, .gradio-container .wrap, .gradio-container .contain {{ background: transparent !important; }}
.gradio-container .tabitem, .gradio-container .tabs {{ width: 100%; }}
.gradio-container * {{ font-family: {FONT}; }}
footer {{ display: none !important; }}

/* Tabs, as the deck's mode pills */
.gradio-container [role="tablist"] {{ gap: 6px; border: none !important; padding: 4px; margin-bottom: 8px;
  background: var(--tile); border-radius: 999px; box-shadow: inset 0 0 0 1px var(--hairline); width: fit-content; }}
.gradio-container button[role="tab"] {{ border: none !important; border-radius: 999px !important; color: var(--mist) !important;
  font-size: 15px !important; font-weight: 600 !important; padding: 7px 16px !important; background: transparent !important; }}
.gradio-container button[role="tab"][aria-selected="true"] {{ background: {rgba(ICE, 0.1)} !important; color: var(--ice) !important; }}
.gradio-container button[role="tab"]::after, .gradio-container button[role="tab"][aria-selected="true"]::after {{ display: none !important; }}
.gradio-container .tab-container::after {{ display: none !important; }}
.gradio-container .tabitem {{ border: none !important; background: transparent !important; padding: 8px 0 0 !important; }}

/* Buttons: Aurora with Void text for the one action; glass with Ice for the rest */
.gradio-container button.primary, .gradio-container button.secondary {{ border-radius: 999px !important; font-weight: 600 !important;
  font-size: 15px !important; min-height: 44px; }}
.gradio-container button.primary {{ background: var(--aurora) !important; color: var(--void) !important; border: none !important; }}
.gradio-container button.primary:hover {{ filter: brightness(1.06); }}
.gradio-container button.secondary {{ background: var(--glass) !important; color: var(--ice) !important;
  border: 1px solid var(--hairline) !important; }}

/* Inputs and blocks on graphite */
.gradio-container .block, .gradio-container .form {{ background: var(--tile) !important; border-color: var(--hairline) !important;
  border-radius: 22px !important; box-shadow: none !important; }}
.gradio-container .form .block {{ background: transparent !important; }}
.gradio-container .block.po-plain, .gradio-container .po-plain .block, .gradio-container .po-plain {{ background: transparent !important;
  border: none !important; padding: 0 !important; box-shadow: none !important; }}
.gradio-container input, .gradio-container textarea, .gradio-container select {{ background: {rgba(VOID, 0.55)} !important;
  color: var(--ice) !important; border-radius: 12px !important; border: 1px solid var(--hairline) !important; font-size: 15px !important; }}
.gradio-container label span, .gradio-container .block-title, .gradio-container [data-testid="block-info"] {{
  color: var(--mist) !important; font-size: 13px !important; font-weight: 500 !important; text-transform: none !important; letter-spacing: 0 !important; }}
.gradio-container .gallery-item, .gradio-container .image-container, .gradio-container .upload-container {{ border-radius: 16px; }}
.gradio-container .thumbnail-item, .gradio-container .thumbnail-item img, .gradio-container .gallery-item img,
.gradio-container button.thumbnail-item {{ border-radius: 12px !important; }}
.gradio-container .block.po-plain, .gradio-container .po-plain {{ background: transparent !important; border: none !important;
  box-shadow: none !important; padding: 0 !important; }}
.gradio-container .po-plain > .prose, .gradio-container .po-plain .html-container {{ padding: 0 !important; }}
/* A row of inputs with its action: the button is a capsule on the inputs' baseline, never stretched */
.gradio-container .po-controls {{ align-items: flex-end !important; }}
.gradio-container .po-controls > button {{ height: 48px !important; min-height: 48px !important; max-height: 48px !important;
  align-self: flex-end !important; margin-bottom: 10px; }}
.gradio-container button.po-small {{ max-width: 200px; align-self: flex-start; }}
/* A filter as the deck's mode pills */
.gradio-container .po-pills {{ background: transparent !important; border: none !important; padding: 0 !important; }}
.gradio-container .po-pills .wrap {{ gap: 6px !important; background: var(--tile); border-radius: 999px; padding: 4px;
  box-shadow: inset 0 0 0 1px var(--hairline); width: fit-content; }}
.gradio-container .po-pills label {{ border: none !important; background: transparent !important; border-radius: 999px !important;
  padding: 7px 14px !important; color: var(--mist) !important; box-shadow: none !important; }}
.gradio-container .po-pills label.selected, .gradio-container .po-pills label:has(input:checked) {{
  background: {rgba(ICE, 0.1)} !important; color: var(--ice) !important; }}
.gradio-container .po-pills input {{ display: none !important; }}
.gradio-container .po-pills label span {{ color: inherit !important; font-size: 14px !important; font-weight: 600 !important; }}
/* Example tables: rows on graphite, not white */
.gradio-container table, .gradio-container table tr, .gradio-container table td, .gradio-container table th {{
  background: transparent !important; color: var(--ice) !important; border-color: var(--hairline) !important; }}
.gradio-container table tbody tr:hover td {{ background: {rgba(ICE, 0.05)} !important; }}
.gradio-container table th {{ color: var(--mist) !important; font-weight: 500 !important; font-size: 13px !important; }}
.gradio-container .icon-button-wrapper button, .gradio-container .icon-buttons button {{ color: var(--mist) !important; }}

/* PathOS pieces */
.po {{ color: var(--ice); font-size: 15px; line-height: 1.3; }}
.po-header {{ padding: 18px 4px 10px; }}
.po-title {{ font-size: 28px; font-weight: 700; letter-spacing: 0; color: var(--ice); }}
.po-header-sub {{ color: var(--mist); font-size: 15px; margin-top: 4px; }}
.po-tile {{ background: var(--tile); border-radius: 22px; box-shadow: inset 0 0 0 1px var(--hairline); padding: 16px; margin-bottom: 12px; }}
.po-rows {{ padding: 0 !important; overflow: hidden; }}
.po-row {{ display: flex; align-items: center; gap: 14px; padding: 12px 14px; min-height: 64px; box-sizing: border-box; }}
.po-glyph {{ flex: none; border-radius: 50%; display: flex; align-items: center; justify-content: center; }}
.po-text {{ flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 3px; }}
.po-headline {{ font-size: 17px; font-weight: 600; color: var(--ice); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.po-sub {{ font-size: 15px; color: var(--mist); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.po-trail {{ flex: none; text-align: right; font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.po-trail-sub {{ font-size: 13px; color: var(--mist); font-weight: 500; margin-top: 2px; }}
.po-divider {{ height: 1px; background: var(--hairline); margin-left: 72px; }}
.po-section {{ display: flex; justify-content: space-between; color: var(--mist); font-size: 13px; font-weight: 500;
  padding: 18px 4px 8px; white-space: nowrap; }}
.po-chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 12px; }}
.po-chip {{ display: inline-flex; align-items: center; gap: 7px; background: var(--tile); box-shadow: inset 0 0 0 1px var(--hairline);
  border-radius: 999px; padding: 8px 12px; font-size: 12px; font-weight: 600; color: var(--ice); max-width: 100%;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.po-dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; flex: none; }}
.po-metrics {{ display: flex; flex-wrap: wrap; gap: 0; align-items: stretch; }}
.po-metric {{ padding: 2px 16px; }}
.po-metrics .po-metric:first-child {{ padding-left: 2px; }}
.po-vrule {{ width: 1px; background: var(--hairline); }}
.po-metric-label {{ color: var(--mist); font-size: 13px; font-weight: 500; margin-bottom: 2px; white-space: nowrap; }}
.po-metric-value {{ font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; color: var(--ice); }}
.po-metric-unit {{ font-size: 15px; font-weight: 600; margin-left: 2px; }}
.po-hero {{ font-size: 34px; font-weight: 600; font-variant-numeric: tabular-nums; color: var(--ice); }}
.po-note {{ font-size: 13px; font-weight: 500; padding: 2px 4px 8px; }}
.po-more {{ margin-top: 10px; }}
.po-more summary {{ cursor: pointer; color: var(--mist); font-size: 13px; font-weight: 600; list-style: none; padding: 2px 4px; }}
.po-more summary::-webkit-details-marker {{ display: none; }}
.po-more summary::after {{ content: " ›"; }}
.po-more[open] summary::after {{ content: " ‹"; }}
.po-more ul {{ margin: 8px 0 0; padding-left: 20px; color: var(--mist); font-size: 14px; line-height: 1.45; }}
.po-bars {{ display: flex; flex-direction: column; gap: 10px; margin: 4px 0 2px; }}
.po-bar-head {{ display: flex; justify-content: space-between; font-size: 14px; color: var(--mist); margin-bottom: 5px; gap: 12px; }}
.po-bar-value {{ font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.po-bar-track {{ height: 8px; border-radius: 999px; background: {rgba(ICE, 0.06)}; overflow: hidden; }}
.po-bar-fill {{ height: 100%; border-radius: 999px; }}
.po-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }}
.po-grid .po-tile {{ margin-bottom: 0; }}
.po-tile-title {{ display: flex; align-items: center; gap: 12px; margin-bottom: 12px; }}
.po-tile-title .po-headline, .po-tile-title .po-sub {{ white-space: normal; }}
.po-grid .po-section {{ white-space: normal; padding-top: 12px; }}
.po-mark {{ border-radius: 4px; padding: 0 2px; }}
.po-mail-text {{ white-space: pre-wrap; font-size: 15px; line-height: 1.5; color: var(--ice); }}
.po-legend {{ display: flex; gap: 14px; font-size: 12px; color: var(--mist); margin-top: 10px; }}
"""
