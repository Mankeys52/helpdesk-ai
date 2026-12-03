"""HelpDesk AI: classify customer support requests with TF-IDF + Logistic Regression."""

# Copyright (c) 2026 <owner name>. Add the licence you choose (for example MIT) in a LICENSE file.
# Third-party software: Streamlit (Apache-2.0), pandas and scikit-learn (BSD-3-Clause).
# Icons are based on Lucide (ISC licence): https://lucide.dev/license

from html import escape
from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# -------------------------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------------------------
st.set_page_config(
    page_title="HelpDesk AI | Example App",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_PATH = Path(__file__).parent / "tickets.csv"

# Fill these in before publishing. They are shown in the footer and legal notices only when set.
OWNER_NAME = ""  # e.g. "Jane Doe" or "Example School"
CONTACT_EMAIL = ""  # e.g. "privacy@example.com"; used for privacy and legal questions
COPYRIGHT_YEAR = 2026
NOTICES_UPDATED = "December 2026"

EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30,
}

# Each category has a deeper colour for light mode and a lighter one for dark mode.
CATEGORY_META = {
    "Technology": {"icon": "monitor", "light": "#2563EB", "dark": "#7CB0FF", "note": "Technical issues"},
    "Billing": {"icon": "card", "light": "#0F766E", "dark": "#3FD6C4", "note": "Payment questions"},
    "Account Access": {"icon": "lock", "light": "#7C3AED", "dark": "#B79CFF", "note": "Login and access"},
}
FALLBACK_META = {"icon": "flag", "light": "#334E68", "dark": "#A9BCD0", "note": ""}

CATEGORY_DESCRIPTIONS = {
    "Technology": "Route this request to the technical support team.",
    "Billing": "Route this request to the billing and payments team.",
    "Account Access": "Route this request to the account access team.",
}

EXAMPLES = {
    "Technology": "My computer keeps freezing whenever I open multiple applications.",
    "Billing": "I was charged twice for my monthly subscription. Can you help me get a refund?",
    "Account Access": "I forgot my password and cannot log into my account.",
}


# -------------------------------------------------------------------
# ICONS (inline SVG, so they follow the theme colour and need no extra packages)
# -------------------------------------------------------------------
ICONS = {
    "logo": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><path d="m8.5 10 2.5 2.5L16 8"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "monitor": '<rect width="20" height="14" x="2" y="3" rx="2"/><line x1="8" x2="16" y1="21" y2="21"/><line x1="12" x2="12" y1="17" y2="21"/>',
    "card": '<rect width="20" height="14" x="2" y="5" rx="2"/><line x1="2" x2="22" y1="10" y2="10"/>',
    "lock": '<rect width="18" height="11" x="3" y="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "file": '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><line x1="16" x2="8" y1="13" y2="13"/><line x1="16" x2="8" y1="17" y2="17"/>',
    "sparkles": '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3L12 3z"/>',
    "message": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "type": '<polyline points="4 7 4 4 20 4 20 7"/><line x1="9" x2="15" y1="20" y2="20"/><line x1="12" x2="12" y1="4" y2="20"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "flag": '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" x2="4" y1="22" y2="15"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "edit": '<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4z"/>',
    "lightbulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "inbox": '<polyline points="22 12 16 12 14 15 10 15 8 12 2 12"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>',
}


def icon(name: str, size: int = 20) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>'
    )


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def render(markup: str) -> None:
    """Render HTML. Leading spaces and blank lines are removed so that Markdown
    never mistakes indented HTML for a code block."""
    flat = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(flat, unsafe_allow_html=True)


# -------------------------------------------------------------------
# THEME (light and dark share one stylesheet; only these tokens change)
# -------------------------------------------------------------------
THEMES = {
    "light": {
        "color-scheme": "light",
        "page": "#F3F6FB",
        "glow": "rgba(47,111,228,.09)",
        "surface": "#FFFFFF",
        "surface-2": "#F7F9FC",
        "line": "#E2E8F1",
        "line-strong": "#CBD7E6",
        "ink": "#10243D",
        "text": "#3B4E66",
        "muted": "#5E7088",
        "accent": "#2F6FE4",
        "accent-2": "#6FA3FF",
        "accent-soft": "#E8F0FE",
        "btn": "#2B67D8",
        "btn-hover": "#2058BD",
        "btn-shadow": "rgba(43,103,216,.28)",
        "track": "#E6ECF4",
        "shadow": "rgba(16,36,61,.06)",
        "shadow-lg": "rgba(16,36,61,.14)",
        "hero-a": "#0F2742",
        "hero-b": "#1D4577",
        "hero-edge": "rgba(15,39,66,.0)",
        "input-bg": "#F9FBFE",
        "focus": "rgba(47,111,228,.22)",
        "switch-bg": "#C3CFE0",
        "thumb-x": "10px",
    },
    "dark": {
        "color-scheme": "dark",
        "page": "#0A1524",
        "glow": "rgba(91,155,255,.12)",
        "surface": "#112239",
        "surface-2": "#0D1C30",
        "line": "#1F3555",
        "line-strong": "#2E4D77",
        "ink": "#EAF1FA",
        "text": "#B7C6D9",
        "muted": "#8BA0BA",
        "accent": "#5B9BFF",
        "accent-2": "#8FBCFF",
        "accent-soft": "rgba(91,155,255,.16)",
        "btn": "#3470E0",
        "btn-hover": "#4A86F0",
        "btn-shadow": "rgba(0,0,0,.45)",
        "track": "#1B3050",
        "shadow": "rgba(0,0,0,.28)",
        "shadow-lg": "rgba(0,0,0,.45)",
        "hero-a": "#0B1D33",
        "hero-b": "#17375F",
        "hero-edge": "rgba(143,188,255,.18)",
        "input-bg": "#0D1C30",
        "focus": "rgba(106,163,255,.32)",
        "switch-bg": "#3470E0",
        "thumb-x": "24px",
    },
}

BASE_CSS = """
html, body, .stApp, .stApp textarea, .stApp button {
    font-family: system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
}

/* ---------- page ---------- */
.stApp {
    background: radial-gradient(circle at 88% -4%, var(--glow), transparent 28rem), var(--page);
    color: var(--text);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stToolbar"] { visibility: hidden; height: 0; }
.block-container { max-width: 1120px; padding: 2rem 1.5rem 3rem; }
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p { color: var(--muted); }
.stApp [data-testid="stAlert"] p { color: var(--ink); }

/* ---------- top bar ---------- */
.topbar-note {
    display: flex; align-items: center; gap: 8px;
    color: var(--muted); font-size: .88rem; font-weight: 500; padding-top: 6px;
}
/* The theme switch is a button drawn as a pill switch. Streamlit's own toggle always uses its
   default red accent unless a config file overrides it, so this one is fully styled here. */
.st-key-theme_switch { display: flex; justify-content: flex-end; }
.stApp div.st-key-theme_switch button {
    display: inline-flex; align-items: center; gap: 10px; width: auto; min-height: 0;
    padding: 6px 14px 6px 10px; border-radius: 999px;
    background: var(--surface); color: var(--text); border: 1px solid var(--line-strong);
    box-shadow: 0 2px 8px var(--shadow);
}
.stApp div.st-key-theme_switch button::before {
    content: ""; flex: 0 0 34px; width: 34px; height: 20px; border-radius: 999px;
    background: radial-gradient(circle at var(--thumb-x) 50%, #fff 7px, transparent 7.5px), var(--switch-bg);
}
.stApp div.st-key-theme_switch button p { font-size: .88rem; font-weight: 600; }
.stApp div.st-key-theme_switch button:hover { transform: none; border-color: var(--accent); color: var(--ink); }

/* ---------- header ---------- */
.hero {
    position: relative; overflow: hidden;
    border-radius: 24px; padding: 34px 38px; color: #fff;
    background: linear-gradient(120deg, var(--hero-a) 0%, var(--hero-b) 100%);
    border: 1px solid var(--hero-edge);
    box-shadow: 0 18px 40px var(--shadow-lg);
}
.hero::after {
    content: ""; position: absolute; width: 260px; height: 260px; right: -70px; top: -120px;
    border: 1px solid rgba(255,255,255,.14); border-radius: 50%;
    box-shadow: 0 0 0 30px rgba(255,255,255,.035), 0 0 0 62px rgba(255,255,255,.025);
}
.hero-brand { display: flex; align-items: center; gap: 16px; position: relative; z-index: 1; }
.logo {
    width: 58px; height: 58px; border-radius: 17px; flex: 0 0 58px;
    display: flex; align-items: center; justify-content: center; color: #fff;
    background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.24);
}
.hero-title { color: #fff; font-size: clamp(2rem, 4vw, 2.6rem); font-weight: 700; letter-spacing: -.035em; line-height: 1.08; }
.hero-tag { color: #BFD6F6; font-size: .95rem; font-weight: 500; margin-top: 4px; }
.hero-copy { position: relative; z-index: 1; color: #D6E4F5; max-width: 640px; font-size: 1.02rem; line-height: 1.65; margin-top: 20px; }
.hero-chips { position: relative; z-index: 1; display: flex; flex-wrap: wrap; gap: 10px; margin-top: 22px; }
.hero-chip {
    display: inline-flex; align-items: center; gap: 8px; padding: 7px 13px; border-radius: 999px;
    background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.2);
    color: #EAF2FF; font-size: .8rem; font-weight: 600;
}

/* ---------- notice bar ---------- */
.notice {
    display: flex; align-items: flex-start; gap: 12px; padding: 14px 18px; border-radius: 14px;
    background: var(--accent-soft); border: 1px solid var(--line-strong);
    color: var(--text); font-size: .9rem; line-height: 1.55;
}
.notice svg { flex: 0 0 auto; margin-top: 2px; color: var(--accent); }
.notice b { color: var(--ink); font-weight: 700; }

/* ---------- section headers ---------- */
.sec { display: flex; align-items: center; gap: 14px; margin: 2.3rem 0 .3rem; }
.sec-ico {
    width: 42px; height: 42px; border-radius: 13px; flex: 0 0 42px;
    display: flex; align-items: center; justify-content: center;
    background: var(--accent-soft); color: var(--accent);
}
.sec-title { color: var(--ink); font-size: 1.3rem; font-weight: 700; letter-spacing: -.02em; line-height: 1.2; }
.sec-sub { color: var(--muted); font-size: .9rem; margin-top: 2px; }

/* ---------- cards ---------- */
.card {
    background: var(--surface); border: 1px solid var(--line); border-radius: 18px;
    padding: 20px 22px; box-shadow: 0 6px 20px var(--shadow);
    transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}
.card:hover { transform: translateY(-3px); border-color: var(--line-strong); box-shadow: 0 14px 30px var(--shadow-lg); }
.card--metric { min-height: 134px; }
.card--panel { min-height: 176px; }
.card-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
.card-label { color: var(--muted); font-size: .88rem; font-weight: 600; }
.chip-ico {
    width: 38px; height: 38px; border-radius: 12px; flex: 0 0 38px;
    display: inline-flex; align-items: center; justify-content: center;
    background: var(--tint, var(--accent-soft)); color: var(--c, var(--accent));
}
.card-value { color: var(--ink); font-size: 2rem; font-weight: 700; letter-spacing: -.03em; line-height: 1.05; }
.card-note { color: var(--muted); font-size: .8rem; line-height: 1.5; margin-top: 8px; }
.card-title { color: var(--ink); font-size: 1rem; font-weight: 700; }
.card-copy { color: var(--muted); font-size: .86rem; line-height: 1.65; margin-top: 10px; }
.track { height: 8px; border-radius: 99px; background: var(--track); overflow: hidden; margin-top: 16px; }
.track-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--accent), var(--accent-2)); }

/* ---------- classification form ---------- */
[data-testid="stForm"] {
    background: var(--surface); border: 1px solid var(--line); border-radius: 20px;
    padding: 24px 26px 22px; box-shadow: 0 10px 30px var(--shadow);
}
.form-title { color: var(--ink); font-size: 1.05rem; font-weight: 700; }
.form-copy { color: var(--muted); font-size: .88rem; line-height: 1.55; margin: 4px 0 4px; }

/* Streamlit wraps the text area in several divs that carry its own (dark grey) fill and border.
   Clear all of them and style the textarea itself, so the box always matches the active theme. */
.stApp [data-testid="stTextArea"] div,
.stApp [data-testid="stTextAreaRootElement"],
.stApp [data-testid="stTextAreaRootElement"] div {
    background: transparent !important; border: 0 !important; box-shadow: none !important;
}
.stApp [data-testid="stTextArea"] textarea {
    background: var(--input-bg) !important; color: var(--ink) !important; caret-color: var(--accent);
    border: 1px solid var(--line-strong) !important; border-radius: 14px !important;
    font-size: .98rem !important; padding: 14px !important;
    transition: border-color .18s ease, box-shadow .18s ease;
}
.stApp [data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent) !important; box-shadow: 0 0 0 3px var(--focus) !important; outline: none !important;
}
.stApp [data-testid="stTextArea"] textarea::placeholder { color: var(--muted) !important; opacity: .85; }

/* ---------- buttons ---------- */
.stApp :is(button[kind^="primary"], [data-testid^="stBaseButton-primary"], [data-testid^="baseButton-primary"]) {
    background: var(--btn); border: 1px solid var(--btn); color: #fff;
    border-radius: 12px; min-height: 48px; font-weight: 600;
    box-shadow: 0 6px 16px var(--btn-shadow);
    transition: transform .16s ease, box-shadow .16s ease, background-color .16s ease;
}
.stApp :is(button[kind^="primary"], [data-testid^="stBaseButton-primary"], [data-testid^="baseButton-primary"]) * { color: #fff !important; }
.stApp :is(button[kind^="primary"], [data-testid^="stBaseButton-primary"], [data-testid^="baseButton-primary"]):hover {
    background: var(--btn-hover); border-color: var(--btn-hover); transform: translateY(-1px);
    box-shadow: 0 10px 22px var(--btn-shadow);
}
.stApp :is(button[kind="secondary"], [data-testid^="stBaseButton-secondary"], [data-testid^="baseButton-secondary"]) {
    background: var(--surface-2); border: 1px solid var(--line-strong); color: var(--ink);
    border-radius: 12px; min-height: 42px; font-weight: 600;
    transition: transform .16s ease, border-color .16s ease, color .16s ease;
}
.stApp :is(button[kind="secondary"], [data-testid^="stBaseButton-secondary"], [data-testid^="baseButton-secondary"]) * { color: inherit !important; }
.stApp :is(button[kind="secondary"], [data-testid^="stBaseButton-secondary"], [data-testid^="baseButton-secondary"]):hover {
    border-color: var(--accent); color: var(--accent); transform: translateY(-1px);
}
.stApp button:focus-visible { outline: 3px solid var(--focus) !important; outline-offset: 2px; }

/* ---------- prediction result ---------- */
.result {
    display: flex; gap: 18px; align-items: flex-start;
    background: var(--tint); border: 1px solid var(--edge); border-radius: 18px;
    padding: 22px 24px; box-shadow: 0 8px 24px var(--shadow);
}
.result-ico {
    width: 58px; height: 58px; flex: 0 0 58px; border-radius: 17px;
    display: flex; align-items: center; justify-content: center;
    background: var(--surface); color: var(--c); border: 1px solid var(--edge);
}
.result-body { min-width: 0; flex: 1; }
.result-label { color: var(--muted); font-size: .84rem; font-weight: 600; }
.result-category { color: var(--c); font-size: 1.75rem; font-weight: 700; letter-spacing: -.03em; line-height: 1.15; margin-top: 2px; }
.result-desc { color: var(--text); font-size: .93rem; margin-top: 5px; }
.result-req { color: var(--muted); font-size: .85rem; line-height: 1.55; margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--edge); overflow-wrap: anywhere; }
.result-req b { color: var(--text); font-weight: 600; }

.empty {
    display: flex; align-items: center; gap: 16px; padding: 22px 24px; border-radius: 18px;
    background: var(--surface-2); border: 1.5px dashed var(--line-strong); color: var(--muted);
}
.empty-title { color: var(--ink); font-weight: 600; font-size: .98rem; }
.empty-copy { font-size: .88rem; margin-top: 2px; line-height: 1.5; }

/* ---------- examples ---------- */
/* Streamlit gives the expander its own fills for each state (closed, hover, open). Clear them all
   so the card always uses the active theme. */
.stApp [data-testid="stExpander"] {
    background: var(--surface) !important; border: 1px solid var(--line) !important; border-radius: 14px !important;
    box-shadow: 0 3px 10px var(--shadow) !important; overflow: hidden;
    transition: border-color .2s ease, box-shadow .2s ease;
}
.stApp [data-testid="stExpander"]:hover { border-color: var(--line-strong) !important; box-shadow: 0 8px 20px var(--shadow) !important; }
.stApp [data-testid="stExpander"] :is(details, summary, [data-testid="stExpanderDetails"]),
.stApp [data-testid="stExpander"] :is(summary:focus, summary:active, details[open] > summary) {
    background: transparent !important; border: 0 !important; box-shadow: none !important;
}
.stApp [data-testid="stExpander"] summary { transition: background-color .18s ease; }
.stApp div[data-testid="stExpander"] details summary:hover { background: var(--accent-soft) !important; }
.stApp [data-testid="stExpander"] summary,
.stApp [data-testid="stExpander"] summary :is(p, span, div) { color: var(--ink) !important; }
.stApp [data-testid="stExpander"] summary p { font-weight: 600; }
.stApp [data-testid="stExpander"] summary:hover,
.stApp [data-testid="stExpander"] summary:hover :is(p, span, div) { color: var(--accent) !important; }
.stApp [data-testid="stExpander"] summary svg { color: var(--muted) !important; }
.ex-tag {
    display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px 5px 10px; border-radius: 999px;
    background: var(--tint); color: var(--c); font-size: .82rem; font-weight: 600;
}
.ex-text { color: var(--text); font-size: .97rem; line-height: 1.65; margin: 12px 0 2px; padding-left: 14px; border-left: 3px solid var(--c); }

/* ---------- how it works ---------- */
.step-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
.step-num {
    width: 34px; height: 34px; border-radius: 11px; display: flex; align-items: center; justify-content: center;
    background: var(--accent-soft); color: var(--accent); font-size: .85rem; font-weight: 700;
}
.step-ico { color: var(--muted); }
.step-title { color: var(--ink); font-size: .98rem; font-weight: 700; margin-bottom: 6px; }
.step-copy { color: var(--muted); font-size: .85rem; line-height: 1.6; }

/* ---------- disclaimer ---------- */
.card--static:hover { transform: none; border-color: var(--line); box-shadow: 0 6px 20px var(--shadow); }
.disc-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 24px 36px; }
.disc-item { display: flex; align-items: flex-start; gap: 14px; }
.disc-title { color: var(--ink); font-size: .95rem; font-weight: 700; margin-bottom: 4px; }
.disc-copy { color: var(--muted); font-size: .86rem; line-height: 1.6; }

/* ---------- legal notices ---------- */
.legal-h { color: var(--ink); font-size: .95rem; font-weight: 700; margin: 18px 0 6px; }
.legal-h:first-child { margin-top: 6px; }
.legal-p { color: var(--muted); font-size: .88rem; line-height: 1.7; }
.legal-meta { margin-top: 18px; padding-top: 12px; border-top: 1px solid var(--line); font-size: .8rem; }

/* ---------- footer ---------- */
.footer {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px 24px;
    margin-top: 3rem; padding-top: 20px; border-top: 1px solid var(--line);
    color: var(--muted); font-size: .8rem;
}
.footer-brand { display: flex; align-items: center; gap: 10px; }
.footer-brand strong { color: var(--ink); font-weight: 700; }
.footer-logo {
    width: 28px; height: 28px; border-radius: 9px; display: flex; align-items: center; justify-content: center;
    background: var(--accent-soft); color: var(--accent);
}
.footer-note { display: flex; align-items: center; gap: 8px; }

/* ---------- small screens and motion ---------- */
@media (max-width: 700px) {
    .block-container { padding: 1.2rem 1rem 2rem; }
    .hero { padding: 26px 22px; border-radius: 18px; }
    [data-testid="stForm"] { padding: 18px; }
    .result { flex-direction: column; }
    .disc-grid { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; }
    .card:hover { transform: none; }
}
"""


dark_mode = bool(st.session_state.get("dark_mode", False))
theme = THEMES["dark" if dark_mode else "light"]
theme_vars = ":root{" + "".join(f"--{key}:{value};" for key, value in theme.items()) + "}"
st.markdown(f"<style>{theme_vars}{BASE_CSS}</style>", unsafe_allow_html=True)


# -------------------------------------------------------------------
# DATA LOADING, VALIDATION AND MODEL TRAINING
# -------------------------------------------------------------------
@st.cache_data
def load_dataset(csv_contents: str) -> pd.DataFrame:
    return pd.read_csv(StringIO(csv_contents))


def validate_dataset(df: pd.DataFrame):
    required_columns = {"request", "category"}

    if not required_columns.issubset(df.columns):
        return False, "Your CSV must contain both 'request' and 'category' columns."

    if df["request"].isna().any() or df["category"].isna().any():
        return False, "Your dataset contains missing values. Please check the request and category columns."

    if df["request"].astype(str).str.strip().eq("").any():
        return False, "Some requests are blank. Please correct the CSV."

    if df["category"].astype(str).str.strip().eq("").any():
        return False, "Some categories are blank. Please correct the CSV."

    if len(df) != 90:
        return False, f"Expected exactly 90 requests, but found {len(df)}."

    actual_counts = df["category"].value_counts().to_dict()
    if actual_counts != EXPECTED_COUNTS:
        return False, (
            "Category counts are incorrect. Expected 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    return True, "Dataset validated successfully."


@st.cache_resource
def train_model(csv_contents: str):
    df = pd.read_csv(StringIO(csv_contents))
    X = df["request"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


# -------------------------------------------------------------------
# UI HELPERS
# -------------------------------------------------------------------
def category_style(category: str):
    """Return (icon name, text colour, tint, edge) for a category in the active theme."""
    meta = CATEGORY_META.get(category, FALLBACK_META)
    colour = meta["dark"] if dark_mode else meta["light"]
    tint = rgba(colour, 0.14 if dark_mode else 0.09)
    edge = rgba(colour, 0.38 if dark_mode else 0.28)
    return meta["icon"], colour, tint, edge


def section(title: str, subtitle: str, icon_name: str) -> None:
    render(
        f"""
        <div class="sec">
            <div class="sec-ico">{icon(icon_name, 22)}</div>
            <div>
                <div class="sec-title">{title}</div>
                <div class="sec-sub">{subtitle}</div>
            </div>
        </div>
        """
    )


def metric_card(label: str, value: str, note: str, icon_name: str, colour: str, tint: str) -> None:
    render(
        f"""
        <div class="card card--metric" style="--c:{colour};--tint:{tint};">
            <div class="card-top">
                <span class="card-label">{label}</span>
                <span class="chip-ico">{icon(icon_name, 20)}</span>
            </div>
            <div class="card-value">{value}</div>
            <div class="card-note">{note}</div>
        </div>
        """
    )


def toggle_theme() -> None:
    st.session_state["dark_mode"] = not st.session_state.get("dark_mode", False)


def load_example(text: str) -> None:
    st.session_state["request_text"] = text
    st.toast("Example loaded. Select Classify request above to run it.")


# -------------------------------------------------------------------
# HEADER
# -------------------------------------------------------------------
top_left, top_right = st.columns([5, 1.4])
with top_left:
    render(f'<div class="topbar-note">{icon("layers", 16)}<span>Support intelligence platform</span></div>')
with top_right:
    st.button("Dark mode", key="theme_switch", on_click=toggle_theme)

render(
    f"""
    <div class="hero">
        <div class="hero-brand">
            <div class="logo">{icon("logo", 30)}</div>
            <div>
                <div class="hero-title">HelpDesk AI</div>
                <div class="hero-tag">Smart routing for customer support</div>
            </div>
        </div>
        <div class="hero-copy">
            Classify incoming support requests and send them to the right team
            with a simple, transparent machine learning model.
        </div>
        <div class="hero-chips">
            <span class="hero-chip">{icon("sparkles", 15)}TF-IDF + Logistic Regression</span>
            <span class="hero-chip">{icon("shield", 15)}Suggestions reviewed by a person</span>
            <span class="hero-chip">{icon("info", 15)}Example app, fictional data</span>
        </div>
    </div>
    """
)

render(
    f"""
    <div class="notice">
        {icon("info", 18)}
        <div>
            <b>Example app.</b> HelpDesk AI is a demonstration project built for learning. It uses
            fictional data, is not a real support service, and its predictions should not be used
            for real customer or business decisions.
        </div>
    </div>
    """
)


# -------------------------------------------------------------------
# LOAD AND VALIDATE DATASET
# -------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error("The tickets.csv file could not be found. Please place tickets.csv in the same folder as app.py.")
    st.stop()

try:
    csv_contents = DATA_PATH.read_text(encoding="utf-8")
    df = load_dataset(csv_contents)
except Exception as exc:
    st.error("There was a problem reading tickets.csv. Please check that the file is a valid CSV.")
    st.caption(f"Technical detail: {exc}")
    st.stop()

is_valid, validation_message = validate_dataset(df)
if not is_valid:
    st.error(f"Dataset Error: {validation_message}")
    st.stop()

try:
    model, accuracy, test_examples = train_model(csv_contents)
except Exception as exc:
    st.error("The AI model could not be trained. Please check your dataset and try again.")
    st.caption(f"Technical detail: {exc}")
    st.stop()


# -------------------------------------------------------------------
# DATASET OVERVIEW
# -------------------------------------------------------------------
section("Dataset overview", "A balanced collection of fictional support requests powers the classifier.", "layers")

category_counts = df["category"].value_counts().reindex(EXPECTED_COUNTS.keys())

cols = st.columns(4)
with cols[0]:
    metric_card("Total requests", f"{len(df):,}", "Validated dataset", "layers", "var(--accent)", "var(--accent-soft)")
for col, category in zip(cols[1:], EXPECTED_COUNTS):
    icon_name, colour, tint, _ = category_style(category)
    with col:
        metric_card(
            category,
            f"{int(category_counts[category]):,}",
            CATEGORY_META[category]["note"],
            icon_name,
            colour,
            tint,
        )


# -------------------------------------------------------------------
# MODEL PERFORMANCE
# -------------------------------------------------------------------
section("Model performance", "Evaluation results from the held-out test portion of the dataset.", "target")

accuracy_pct = max(0.0, min(100.0, accuracy * 100))
perf1, perf2, perf3 = st.columns([1.05, 1.05, 1.7])
with perf1:
    render(
        f"""
        <div class="card card--panel">
            <div class="card-top">
                <span class="card-label">Test accuracy</span>
                <span class="chip-ico">{icon("target", 20)}</span>
            </div>
            <div class="card-value">{accuracy:.1%}</div>
            <div class="card-note">Correct predictions on test data</div>
            <div class="track"><div class="track-fill" style="width:{accuracy_pct:.1f}%"></div></div>
        </div>
        """
    )
with perf2:
    render(
        f"""
        <div class="card card--panel">
            <div class="card-top">
                <span class="card-label">Test examples</span>
                <span class="chip-ico">{icon("check", 20)}</span>
            </div>
            <div class="card-value">{test_examples}</div>
            <div class="card-note">Requests held out for evaluation</div>
        </div>
        """
    )
with perf3:
    render(
        f"""
        <div class="card card--panel">
            <div class="card-top">
                <span class="card-title">How to read this score</span>
                <span class="chip-ico">{icon("lightbulb", 20)}</span>
            </div>
            <div class="card-copy" style="margin-top:0;">
                Accuracy measures how often the model correctly classified requests
                in the fictional testing dataset. It is not a confidence score for
                an individual prediction, and it does not guarantee that every new
                request will be classified correctly.
            </div>
        </div>
        """
    )


# -------------------------------------------------------------------
# REQUEST CLASSIFICATION
# -------------------------------------------------------------------
section(
    "Request classification",
    "Enter a customer message and let the model suggest the best-fit support category.",
    "edit",
)

with st.form("classification_form", clear_on_submit=False):
    render(
        """
        <div class="form-title">What does the customer need help with?</div>
        <div class="form-copy">Write or paste a sample support request. It is used only to make a prediction and is held in memory for your current session, so please avoid real personal, financial or password details.</div>
        """
    )
    request_text = st.text_area(
        "Customer request",
        key="request_text",
        placeholder="Example: My laptop keeps freezing whenever I open a program...",
        height=150,
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("✦  Classify request", type="primary", use_container_width=True)

if submitted:
    if not request_text.strip():
        st.warning("Please enter a support request before clicking classify.")
    else:
        prediction = model.predict([request_text.strip()])[0]
        st.session_state["last_prediction"] = prediction
        st.session_state["last_request"] = request_text.strip()


# -------------------------------------------------------------------
# PREDICTION RESULTS
# -------------------------------------------------------------------
section("Prediction result", "The suggested team for the most recent request.", "flag")

if st.session_state.get("last_prediction"):
    prediction = st.session_state["last_prediction"]
    icon_name, colour, tint, edge = category_style(prediction)
    description = CATEGORY_DESCRIPTIONS.get(prediction, "Review this request and route it to the appropriate team.")

    last_request = st.session_state.get("last_request", "")
    excerpt = last_request if len(last_request) <= 240 else last_request[:237].rstrip() + "…"
    request_row = f'<div class="result-req"><b>Request:</b> {escape(excerpt)}</div>' if excerpt else ""

    render(
        f"""
        <div class="result" style="--c:{colour};--tint:{tint};--edge:{edge};">
            <div class="result-ico">{icon(icon_name, 28)}</div>
            <div class="result-body">
                <div class="result-label">Predicted support category</div>
                <div class="result-category">{escape(str(prediction))}</div>
                <div class="result-desc">{description}</div>
                {request_row}
            </div>
        </div>
        """
    )
    st.caption("AI-generated suggestion only. Please review the request before routing it.")
else:
    render(
        f"""
        <div class="empty">
            <span class="chip-ico">{icon("inbox", 20)}</span>
            <div>
                <div class="empty-title">No prediction yet</div>
                <div class="empty-copy">Enter a support request above and select Classify request to see the suggested category.</div>
            </div>
        </div>
        """
    )


# -------------------------------------------------------------------
# EXAMPLE REQUESTS
# -------------------------------------------------------------------
section("Example requests", "Explore sample messages from each support category and try them in the classifier.", "message")

for category, example in EXAMPLES.items():
    icon_name, colour, tint, _ = category_style(category)
    with st.expander(f"{category} example"):
        render(
            f"""
            <div style="--c:{colour};--tint:{tint};">
                <span class="ex-tag">{icon(icon_name, 16)}{category}</span>
                <div class="ex-text">{escape(example)}</div>
            </div>
            """
        )
        st.button(
            "Use this example",
            key=f"use_example_{category}",
            on_click=load_example,
            args=(example,),
        )


# -------------------------------------------------------------------
# HOW IT WORKS
# -------------------------------------------------------------------
section("How it works", "Four straightforward steps turn a customer message into a suggested support category.", "cpu")

steps = [
    ("1", "message", "Customer request", "A customer enters a support message into the classification field."),
    ("2", "type", "Text processing", "TF-IDF converts words and short phrases into numerical features."),
    ("3", "cpu", "Machine learning", "Logistic Regression analyzes those features and predicts a category."),
    ("4", "check", "Prediction result", "The suggested team is displayed for a person to review and route."),
]
step_cols = st.columns(4)
for col, (number, icon_name, title, copy) in zip(step_cols, steps):
    with col:
        render(
            f"""
            <div class="card card--panel">
                <div class="step-head">
                    <span class="step-num">{number}</span>
                    <span class="step-ico">{icon(icon_name, 22)}</span>
                </div>
                <div class="step-title">{title}</div>
                <div class="step-copy">{copy}</div>
            </div>
            """
        )


# -------------------------------------------------------------------
# DISCLAIMER
# -------------------------------------------------------------------
section("Disclaimer and limitations", "Please read before relying on anything you see in this app.", "shield")

disclaimer_items = [
    (
        "info",
        "Example application",
        "HelpDesk AI is a demonstration and learning project. It is not a real help desk product, is not "
        "affiliated with any company, and is provided as is, without warranty of any kind.",
    ),
    (
        "database",
        "Fictional training data",
        "The model learns from 90 made-up support requests across three categories. They do not come "
        "from real customers, so results do not reflect real support traffic.",
    ),
    (
        "alert",
        "Known limitations",
        "The model only knows Technology, Billing and Account Access, so any other request is still "
        "forced into one of them. Predictions can be wrong and should always be reviewed by a person.",
    ),
    (
        "lock",
        "Privacy",
        "The app code does not save your text to a file or database, or send it to another service. "
        "It stays in memory for your session only. Please do not enter real personal, financial or "
        "password information.",
    ),
]
disclaimer_html = "".join(
    f"""
    <div class="disc-item">
        <span class="chip-ico">{icon(icon_name, 20)}</span>
        <div>
            <div class="disc-title">{title}</div>
            <div class="disc-copy">{copy}</div>
        </div>
    </div>
    """
    for icon_name, title, copy in disclaimer_items
)
render(f'<div class="card card--static"><div class="disc-grid">{disclaimer_html}</div></div>')

contact_sentence = (
    f" For privacy or legal questions, contact {escape(CONTACT_EMAIL)}." if CONTACT_EMAIL else ""
)
owner_sentence = f"Copyright © {COPYRIGHT_YEAR} {escape(OWNER_NAME)}. " if OWNER_NAME else ""

with st.expander("Legal notices"):
    render(
        f"""
        <div class="legal">
            <div class="legal-h">Terms of use</div>
            <div class="legal-p">This example app is provided for demonstration and educational purposes only, "as is" and
            "as available", without warranties of any kind, express or implied. You use it at your own
            risk. To the extent permitted by law, the author is not liable for any loss or damage arising
            from the use of this app or from reliance on its predictions. Nothing in this app is legal,
            financial or professional advice.</div>

            <div class="legal-h">Privacy notice</div>
            <div class="legal-p">Text you enter is processed only to produce a prediction and is held in memory for your
            current session. The app does not store it in a file or database or share it with third
            parties, and its own code adds no analytics or advertising trackers and loads no third-party
            fonts, scripts or images. As with any website, the server that hosts this app and the
            Streamlit framework it runs on may process technical data such as your IP address and use
            technical cookies or logs that are needed to deliver the page. Please do not enter personal
            data.{contact_sentence}</div>

            <div class="legal-h">AI-generated output</div>
            <div class="legal-p">Predictions are produced automatically by a machine learning model. They are suggestions
            only, may be wrong, and must not be used to make decisions about real people.</div>

            <div class="legal-h">Third-party software and licenses</div>
            <div class="legal-p">Built with Python, Streamlit (Apache License 2.0), pandas and scikit-learn (BSD 3-Clause
            License). Interface icons are based on Lucide, released under the ISC License (Copyright ©
            Lucide Contributors; portions Copyright © Cole Bemis 2013-2022, MIT License). Product and
            company names, if any appear, belong to their respective owners.</div>

            <div class="legal-p legal-meta">{owner_sentence}Notices last updated {NOTICES_UPDATED}.</div>
        </div>
        """
    )


# -------------------------------------------------------------------
# FOOTER
# -------------------------------------------------------------------
footer_owner = f"&nbsp;© {COPYRIGHT_YEAR} {escape(OWNER_NAME)}" if OWNER_NAME else ""

render(
    f"""
    <div class="footer">
        <div class="footer-brand">
            <span class="footer-logo">{icon("logo", 16)}</span>
            <span><strong>HelpDesk AI</strong> &nbsp;Support Request Classifier{footer_owner}</span>
        </div>
        <div class="footer-note">
            {icon("shield", 15)}
            <span>Example project for demonstration only. Predictions may be incorrect.</span>
        </div>
    </div>
    """
)
