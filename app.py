"""
app.py
======
Streamlit dashboard for the WhatsApp Chat Analyzer.
Premium SaaS UI redesign — presentation layer only.

Architecture
------------
* File upload → decode bytes → parse → cache.
* Sidebar: brand header, upload widget, user filter, analysis trigger.
* Main: premium header → KPI cards → Interesting Facts → tabbed analytics.
* Analytics logic is UNCHANGED: all helper.* / preprocessor.* calls identical.
"""
from __future__ import annotations

import logging
from typing import Final

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

import helper
import preprocessor

# ---------------------------------------------------------------------------
# Logging & page config
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
LOGGER = logging.getLogger(__name__)

st.set_page_config(
    page_title="WhatsInsight | WhatsApp Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global matplotlib / seaborn style
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#E5E7EB", "axes.linewidth": 0.8,
    "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#F1F5F9", "grid.linewidth": 0.8,
    "axes.facecolor": "#FFFFFF", "figure.facecolor": "#FFFFFF",
    "xtick.color": "#6B7280", "ytick.color": "#6B7280",
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.labelsize": 10, "axes.labelcolor": "#374151",
    "axes.titlesize": 11, "axes.titlecolor": "#111827", "axes.titleweight": "600",
    "text.color": "#374151", "legend.frameon": False, "figure.dpi": 110,
})
sns.set_theme(style="ticks", context="notebook",
              rc={"axes.facecolor": "#FFFFFF", "figure.facecolor": "#FFFFFF"})

_WA_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "wa_green", ["#F0FDF4", "#86EFAC", "#25D366", "#128C7E", "#064E3B"]
)

# ---------------------------------------------------------------------------
# Design System CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
:root {
    --cp:#25D366;--cpd:#128C7E;--cp50:#F0FDF4;--cp100:#DCFCE7;
    --ca:#3B82F6;--ca50:#EFF6FF;--cs:#22C55E;--cw:#F59E0B;--cd:#EF4444;
    --bg:#F8FAFC;--card:#FFFFFF;--border:#E5E7EB;--blt:#F3F4F6;
    --t1:#111827;--t2:#374151;--t3:#6B7280;--t4:#9CA3AF;
    --sb:#0F172A;--sbs:#1E293B;--sbb:#334155;--sbt:#CBD5E1;
    --rsm:6px;--r:10px;--rlg:14px;--rxl:20px;
    --shsm:0 1px 3px rgba(0,0,0,.07),0 1px 2px rgba(0,0,0,.04);
    --sh:0 4px 16px rgba(0,0,0,.08),0 2px 6px rgba(0,0,0,.04);
    --shlg:0 10px 40px rgba(0,0,0,.1),0 4px 12px rgba(0,0,0,.06);
    --tr:all .18s ease;
}
*,*::before,*::after{box-sizing:border-box;}
.stApp{background:darkseagreen;font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif!important;}
/* Hide Streamlit Main Menu, Footer, and Deploy Button cleanly without affecting the header or sidebar collapse/expand controls */
#MainMenu { visibility: hidden !important; display: none !important; }
footer { visibility: hidden !important; display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stDeployButton"] { display: none !important; }
.main .block-container{padding-top:1.25rem!important;padding-bottom:2.5rem!important;max-width:1400px!important;}
::-webkit-scrollbar{width:5px;height:5px;}
::-webkit-scrollbar-track{background:transparent;}
::-webkit-scrollbar-thumb{background:#CBD5E1;border-radius:99px;}

/* ── Sidebar styling (does NOT override Streamlit's native collapse behaviour) */
section[data-testid="stSidebar"]{
    background:var(--sb)!important;
    border-right:1px solid var(--sbb)!important;
}
section[data-testid="stSidebar"]>div:first-child{
    padding-top:0!important;
}

[data-testid="stSidebar"] *{color:var(--sbt)!important;}
[data-testid="stSidebar"] [data-testid="stFileUploader"]{background:var(--sbs)!important;border:1.5px dashed var(--sbb)!important;border-radius:var(--r)!important;}
[data-testid="stSidebar"] [data-testid="stFileUploader"]:hover{border-color:var(--cp)!important;}
[data-testid="stSidebar"] [data-baseweb="select"]>div:first-child{background:var(--sbs)!important;border-color:var(--sbb)!important;border-radius:var(--rsm)!important;}
[data-testid="stSidebar"] .stButton>button{background:linear-gradient(135deg,var(--cp),var(--cpd))!important;color:#fff!important;border:none!important;border-radius:var(--r)!important;font-weight:600!important;font-size:.875rem!important;padding:.625rem 1rem!important;box-shadow:0 4px 14px rgba(37,211,102,.3)!important;transition:var(--tr)!important;width:100%!important;}
[data-testid="stSidebar"] .stButton>button:hover{transform:translateY(-1px)!important;box-shadow:0 6px 20px rgba(37,211,102,.4)!important;}
[data-testid="stSidebar"] hr{border-color:var(--sbb)!important;margin:.625rem 0!important;}
[data-testid="stSidebar"] [data-testid="stAlert"]{background:rgba(37,211,102,.12)!important;border:1px solid rgba(37,211,102,.3)!important;border-radius:var(--r)!important;}

/* Dashboard header */
.dash-hdr{display:flex;align-items:center;justify-content:space-between;padding:.9rem 1.25rem;background:var(--card);border:1px solid var(--border);border-radius:var(--rlg);margin-bottom:1.25rem;box-shadow:var(--shsm);flex-wrap:wrap;gap:.75rem;}
.dash-brand{display:flex;align-items:center;gap:.875rem;}
.dash-mark{width:42px;height:42px;background:linear-gradient(135deg,#25D366,#128C7E);border-radius:11px;display:flex;align-items:center;justify-content:center;flex-shrink:0;color:white;box-shadow:0 4px 12px rgba(37,211,102,.35);}
.dash-name{font-size:1.2rem;font-weight:700;color:var(--t1);letter-spacing:-.02em;line-height:1.2;}
.dash-tag{font-size:.72rem;color:var(--t3);margin-top:1px;}
.dash-pills{display:flex;gap:.4rem;align-items:center;flex-wrap:wrap;}
.pill{display:inline-flex;align-items:center;gap:.3rem;padding:.25rem .65rem;background:var(--cp50);color:var(--cpd);border:1px solid var(--cp100);border-radius:99px;font-size:.7rem;font-weight:600;white-space:nowrap;}
.pill-gray{background:var(--blt);color:var(--t3);border-color:var(--border);}

/* Section header */
.sec-hdr{display:flex;align-items:center;gap:.625rem;margin-bottom:.875rem;margin-top:.125rem;}
.sec-ico{width:30px;height:30px;background:var(--cp50);border:1px solid var(--cp100);border-radius:7px;display:flex;align-items:center;justify-content:center;color:var(--cpd);flex-shrink:0;}
.sec-title{font-size:.975rem;font-weight:700;color:var(--t1);letter-spacing:-.01em;}
.sec-sub{font-size:.72rem;color:var(--t3);margin-top:1px;}

/* Chart headers */
.ch-hdr{display:flex;align-items:center;gap:.45rem;margin-bottom:.15rem;}
.ch-ico{color:var(--t3);display:flex;align-items:center;}
.ch-title{font-size:.875rem;font-weight:600;color:var(--t1);letter-spacing:-.01em;}
.ch-sub{font-size:.72rem;color:var(--t3);margin-bottom:.75rem;padding-left:1.45rem;}

/* KPI grid */
.kpi-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:.875rem;margin-bottom:1.25rem;}
@media(max-width:1100px){.kpi-grid{grid-template-columns:repeat(2,1fr);}}
@media(max-width:600px){.kpi-grid{grid-template-columns:1fr;}}
.kpi-card{background:var(--card);border:1px solid var(--border);border-radius:var(--rlg);padding:1.125rem 1.125rem 1rem;position:relative;overflow:hidden;transition:transform .2s ease,box-shadow .2s ease;box-shadow:var(--shsm);cursor:default;}
.kpi-card::before{content:'';position:absolute;left:0;top:0;bottom:0;width:3px;border-radius:3px 0 0 3px;background:var(--kc,#25D366);}
.kpi-card:hover{transform:translateY(-3px);box-shadow:var(--sh);}
.kpi-top{display:flex;align-items:flex-start;justify-content:space-between;margin-bottom:.7rem;}
.kpi-ico{width:38px;height:38px;border-radius:9px;display:flex;align-items:center;justify-content:center;background:var(--kb,#F0FDF4);color:var(--kc,#25D366);flex-shrink:0;}
.kpi-lbl{font-size:.67rem;font-weight:600;text-transform:uppercase;letter-spacing:.07em;color:var(--t3);margin-bottom:.2rem;}
.kpi-val{font-size:1.875rem;font-weight:800;color:var(--t1);line-height:1;letter-spacing:-.03em;font-variant-numeric:tabular-nums;margin-bottom:.2rem;}
.kpi-desc{font-size:.72rem;color:var(--t3);line-height:1.4;}

/* Tabs */
.stTabs [data-baseweb="tab-list"]{background:var(--blt)!important;border-radius:10px!important;padding:3px!important;gap:2px!important;border:none!important;}
.stTabs [data-baseweb="tab"]{background:transparent!important;border-radius:7px!important;border:none!important;color:var(--t3)!important;font-size:.825rem!important;font-weight:500!important;padding:.4rem .875rem!important;transition:var(--tr)!important;}
.stTabs [data-baseweb="tab"]:hover:not([aria-selected="true"]){background:darkseagreen!important;color:#fff!important;}
.stTabs [data-baseweb="tab"][aria-selected="true"]{background:var(--card)!important;color:var(--t1)!important;font-weight:600!important;box-shadow:var(--shsm)!important;border-bottom-color:transparent!important;}
[data-testid="stTabPanel"]{padding:1.25rem 0 0 0!important;}

/* Dataframes / expanders / buttons */
[data-testid="stDataFrame"]{border-radius:var(--r)!important;overflow:hidden!important;border:1px solid var(--border)!important;}
[data-testid="stExpander"]{border:1px solid var(--border)!important;border-radius:var(--r)!important;background:var(--card)!important;}
[data-testid="stDownloadButton"]>button{border-radius:var(--r)!important;font-weight:600!important;font-size:.875rem!important;transition:var(--tr)!important;}
.stAlert{border-radius:var(--r)!important;}

/* Metrics */
[data-testid="stMetricLabel"]{font-size:.7rem!important;font-weight:600!important;text-transform:uppercase!important;letter-spacing:.06em!important;color:var(--t3)!important;}
[data-testid="stMetricValue"]{font-size:1.75rem!important;font-weight:800!important;color:var(--t1)!important;letter-spacing:-.02em!important;}

/* Interesting facts */
.facts-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:.875rem;margin-bottom:1.25rem;}
.fact-card{position:relative;background:var(--card);border:1px solid var(--border);border-radius:var(--rlg);padding:1rem;overflow:hidden;cursor:default;transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease;box-shadow:var(--shsm);}
.fact-card::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:var(--cc,var(--cp));border-radius:var(--rlg) var(--rlg) 0 0;}
.fact-card:hover{transform:translateY(-4px);box-shadow:var(--sh);border-color:var(--cc,var(--cp));}
.fact-card:hover .fact-tip{opacity:1;transform:translateY(0);pointer-events:auto;}
.fact-ico{width:32px;height:32px;border-radius:8px;background:color-mix(in srgb,var(--cc,#25D366) 13%,white);display:flex;align-items:center;justify-content:center;color:var(--cc,var(--cp));margin-bottom:.6rem;}
.fact-lbl{font-size:.63rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:var(--cc,var(--cp));margin-bottom:.2rem;}
.fact-desc{font-size:.85rem;line-height:1.5;color:var(--t2);}
.fact-desc b{font-weight:700;color:var(--t1);}
.fact-tip{position:absolute;bottom:.45rem;right:.45rem;background:rgba(17,24,39,.92);color:#E5E7EB;font-size:.63rem;line-height:1.4;padding:.25rem .5rem;border-radius:5px;max-width:160px;text-align:right;opacity:0;transform:translateY(4px);transition:opacity .15s ease,transform .15s ease;pointer-events:none;z-index:10;}

/* Empty state */
.empty-wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:4rem 2rem;max-width:500px;margin:0 auto;}
.empty-ico{width:76px;height:76px;border-radius:20px;background:linear-gradient(135deg,#F0FDF4,#DCFCE7);border:2px dashed #86EFAC;display:flex;align-items:center;justify-content:center;margin:0 auto 1.5rem;color:#22C55E;}
.empty-title{font-size:1.4rem;font-weight:700;color:var(--t1);letter-spacing:-.02em;margin-bottom:.4rem;}
.empty-body{font-size:.9rem;color:var(--t3);line-height:1.6;margin-bottom:1.5rem;}
.how-box{background:var(--card);border:1px solid var(--border);border-radius:var(--rlg);padding:1.125rem 1.25rem;text-align:left;width:100%;}
.how-hd{font-size:.65rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:var(--t3);margin-bottom:.5rem;}
.how-step{display:flex;align-items:flex-start;gap:.575rem;margin-bottom:.45rem;}
.how-step:last-child{margin-bottom:0;}
.step-dot{width:20px;height:20px;border-radius:50%;background:var(--cp);color:#fff;font-size:.63rem;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:1px;}
.step-txt{font-size:.825rem;color:var(--t2);line-height:1.5;}

/* Sidebar branding */
.sb-brand{display:flex;align-items:center;gap:.7rem;padding:1.2rem 1rem .875rem;border-bottom:1px solid #1E293B;margin-bottom:.625rem;}
.sb-mark{width:34px;height:34px;border-radius:9px;background:linear-gradient(135deg,#25D366,#128C7E);display:flex;align-items:center;justify-content:center;color:white;flex-shrink:0;}
.sb-name{font-size:.9rem!important;font-weight:700!important;color:#F1F5F9!important;line-height:1.2;}
.sb-sub{font-size:.68rem!important;color:#475569!important;}
.sb-sec{font-size:.62rem!important;font-weight:700!important;text-transform:uppercase!important;letter-spacing:.08em!important;color:#475569!important;padding:.125rem 0 .35rem;display:block;}
.sb-foot{font-size:.65rem!important;color:#334155!important;text-align:center;padding:.75rem 0 .125rem;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SVG Icon Library  (Lucide-compatible, outline, stroke-width 2)
# ---------------------------------------------------------------------------
_SVG: dict[str, str] = {
    "message-circle": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "file-text":    '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/>',
    "image":        '<rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/>',
    "link-2":       '<path d="M15 7h3a5 5 0 0 1 5 5 5 5 0 0 1-5 5h-3m-6 0H6a5 5 0 0 1-5-5 5 5 0 0 1 5-5h3"/><line x1="8" y1="12" x2="16" y2="12"/>',
    "bar-chart-3":  '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "flame":        '<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/>',
    "clock":        '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16.5 12"/>',
    "activity":     '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "layout-dash":  '<rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/>',
    "line-chart":   '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/>',
    "users":        '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "type":         '<polyline points="4 7 4 4 20 4 20 7"/><line x1="9" x2="15" y1="20" y2="20"/><line x1="12" x2="12" y1="4" y2="20"/>',
    "download":     '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/>',
    "upload-cloud": '<polyline points="16 16 12 12 8 16"/><line x1="12" x2="12" y1="12" y2="21"/><path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/>',
    "calendar":     '<rect x="3" y="4" width="18" height="18" rx="2" ry="2"/><line x1="16" x2="16" y1="2" y2="6"/><line x1="8" x2="8" y1="2" y2="6"/><line x1="3" x2="21" y1="10" y2="10"/>',
    "calendar-days":'<rect width="18" height="18" x="3" y="4" rx="2" ry="2"/><line x1="16" x2="16" y1="2" y2="6"/><line x1="8" x2="8" y1="2" y2="6"/><line x1="3" x2="21" y1="10" y2="10"/><path d="M8 14h.01"/><path d="M12 14h.01"/><path d="M16 14h.01"/><path d="M8 18h.01"/><path d="M12 18h.01"/><path d="M16 18h.01"/>',
    "smile":        '<circle cx="12" cy="12" r="10"/><path d="M8 13s1.5 2 4 2 4-2 4-2"/><line x1="9" x2="9.01" y1="9" y2="9"/><line x1="15" x2="15.01" y1="9" y2="9"/>',
    "zap":          '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "trophy":       '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2z"/>',
    "hourglass":    '<path d="M5 22h14"/><path d="M5 2h14"/><path d="M17 22v-4.172a2 2 0 0 0-.586-1.414L12 12l-4.414 4.414A2 2 0 0 0 7 17.828V22"/><path d="M7 2v4.172a2 2 0 0 0 .586 1.414L12 12l4.414-4.414A2 2 0 0 0 17 6.172V2"/>',
    "cal-check":    '<rect width="18" height="18" x="3" y="4" rx="2" ry="2"/><line x1="16" x2="16" y1="2" y2="6"/><line x1="8" x2="8" y1="2" y2="6"/><line x1="3" x2="21" y1="10" y2="10"/><path d="m9 16 2 2 4-4"/>',
    "info":         '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "cloud":        '<path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9z"/>',
    "grid":         '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/>',
    "search":       '<circle cx="11" cy="11" r="8"/><line x1="21" x2="16.65" y1="21" y2="16.65"/>',
}


def _icon(name: str, size: int = 18, stroke: float = 2.0) -> str:
    """Return an inline Lucide-compatible SVG string."""
    body = _SVG.get(name, _SVG["info"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round">'
        f'{body}</svg>'
    )


# ---------------------------------------------------------------------------
# Interesting Facts → Lucide icon name map
# ---------------------------------------------------------------------------
_FACT_ICON_MAP: dict[str, str] = {
    "Total Messages Sent":   "message-circle",
    "Words Written":         "file-text",
    "Busiest Day of Week":   "calendar-days",
    "Peak Chat Hour":        "clock",
    "Favourite Emoji":       "smile",
    "Longest Chat Streak":   "flame",
    "Media Files Shared":    "image",
    "Links Shared":          "link-2",
    "Busiest Month":         "calendar",
    "Messages per Day":      "bar-chart-3",
    "Most Talkative Person": "trophy",
    "Average Reply Speed":   "zap",
    "Most Used Word":        "type",
    "Chat Lifespan":         "hourglass",
    "Active Days":           "cal-check",
}

# ---------------------------------------------------------------------------
# KPI card configuration  (icon, label, accent, bg, description)
# ---------------------------------------------------------------------------
_KPI: list[tuple[str, str, str, str, str]] = [
    ("message-circle", "Messages",       "#25D366", "#F0FDF4", "Total messages exchanged"),
    ("file-text",      "Words",          "#3B82F6", "#EFF6FF", "Words across all messages"),
    ("image",          "Media",          "#8B5CF6", "#F5F3FF", "Photos, videos & audio"),
    ("link-2",         "Links",          "#F59E0B", "#FFFBEB", "URLs shared in the chat"),
    ("bar-chart-3",    "Avg / Day",      "#06B6D4", "#ECFEFF", "Average per active day"),
    ("flame",          "Longest Streak", "#EF4444", "#FEF2F2", "Consecutive days chatting"),
    ("clock",          "Avg Response",   "#10B981", "#ECFDF5", "Average reply time"),
    ("activity",       "Peak Hour",      "#6366F1", "#EEF2FF", "Most active time of day"),
]

# ---------------------------------------------------------------------------
# Encoding fallback order
# ---------------------------------------------------------------------------
SUPPORTED_ENCODINGS: Final[tuple[str, ...]] = (
    "utf-8-sig", "utf-16", "utf-8", "cp1252", "latin-1",
)


# ---------------------------------------------------------------------------
# Cached helpers  (logic UNCHANGED)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _decode_bytes(file_bytes: bytes) -> str:
    last_err: UnicodeDecodeError | None = None
    for enc in SUPPORTED_ENCODINGS:
        try:
            return file_bytes.decode(enc)
        except UnicodeDecodeError as exc:
            last_err = exc
    raise UnicodeDecodeError(
        last_err.encoding if last_err else "unknown",
        last_err.object   if last_err else b"",
        last_err.start    if last_err else 0,
        last_err.end      if last_err else 1,
        "Unable to decode uploaded file with any supported encoding.",
    )


@st.cache_data(show_spinner=False)
def _parse_chat(file_bytes: bytes) -> pd.DataFrame:
    return preprocessor.preprocess(_decode_bytes(file_bytes))


@st.cache_data(show_spinner=False)
def _cached_pdf(selected_user: str, file_bytes: bytes) -> bytes:
    return helper.generate_pdf_report(selected_user, _parse_chat(file_bytes))


# ---------------------------------------------------------------------------
# Chart / style utilities
# ---------------------------------------------------------------------------
def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#E5E7EB")
    ax.spines["bottom"].set_color("#E5E7EB")
    ax.tick_params(colors="#6B7280", length=0)
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", color="#F3F4F6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _close(fig: plt.Figure) -> None:
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _chart_header(icon_name: str, title: str, subtitle: str = "") -> None:
    sub = f'<div class="ch-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="ch-hdr"><div class="ch-ico">{_icon(icon_name, 15)}</div>'
        f'<div class="ch-title">{title}</div></div>{sub}',
        unsafe_allow_html=True,
    )


def _section_header(icon_name: str, title: str, subtitle: str = "") -> None:
    sub = f'<div class="sec-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="sec-hdr"><div class="sec-ico">{_icon(icon_name, 15)}</div>'
        f'<div><div class="sec-title">{title}</div>{sub}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page-level components
# ---------------------------------------------------------------------------
def _render_header(
    *,
    file_loaded: bool = False,
    file_name: str = "",
    msg_count: int = 0,
    selected_user: str = "",
) -> None:
    if file_loaded:
        pills = (
            f'<span class="pill">{_icon("file-text", 11)}&nbsp;{file_name}</span>'
            f'<span class="pill">&nbsp;{msg_count:,} messages</span>'
            f'<span class="pill pill-gray">{selected_user}</span>'
        )
        pills_html = f'<div class="dash-pills">{pills}</div>'
    else:
        pills_html = ""
    st.markdown(
        f'<div class="dash-hdr"><div class="dash-brand">'
        f'<div class="dash-mark">{_icon("message-circle", 22)}</div>'
        f'<div><div class="dash-name">WhatsApp Analytics</div>'
        f'<div class="dash-tag">Chat Intelligence Dashboard</div></div>'
        f'</div>{pills_html}</div>',
        unsafe_allow_html=True,
    )


def _render_empty_state() -> None:
    st.markdown(
        f'<div class="empty-wrap">'
        f'<div class="empty-ico">{_icon("upload-cloud", 36, 1.5)}</div>'
        f'<div class="empty-title">Upload your chat export</div>'
        f'<div class="empty-body">Select a WhatsApp <code>.txt</code> export from the '
        f'sidebar to start discovering insights about your conversations.</div>'
        f'<div class="how-box"><div class="how-hd">How to export from WhatsApp</div>'
        f'<div class="how-step"><div class="step-dot">1</div><div class="step-txt">Open a chat in WhatsApp</div></div>'
        f'<div class="how-step"><div class="step-dot">2</div><div class="step-txt">Tap the three dots → <b>More</b> → <b>Export chat</b></div></div>'
        f'<div class="how-step"><div class="step-dot">3</div><div class="step-txt">Choose <b>Without media</b></div></div>'
        f'<div class="how-step"><div class="step-dot">4</div><div class="step-txt">Upload the <code>.txt</code> file in the sidebar</div></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Chart helpers  (same logic, updated presentation)
# ---------------------------------------------------------------------------
def _plot_line(
    title: str,
    frame: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    color: str,
    icon: str = "line-chart",
    subtitle: str = "",
) -> None:
    _chart_header(icon, title, subtitle)
    if frame.empty or x_col not in frame.columns or y_col not in frame.columns:
        st.info("No data available for this view.")
        return
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(frame[x_col], frame[y_col], color=color, linewidth=2.2, zorder=3)
    ax.fill_between(frame[x_col], frame[y_col], alpha=0.10, color=color)
    ax.set_xlabel(x_col.replace("_", " ").title())
    ax.set_ylabel("Messages")
    ax.tick_params(axis="x", rotation=45)
    _style_ax(ax)
    _close(fig)


def _plot_bar(
    title: str,
    series: pd.Series,
    color: str,
    *,
    figsize: tuple[int, int] = (10, 3.5),
    horizontal: bool = False,
    icon: str = "bar-chart-3",
    subtitle: str = "",
) -> None:
    _chart_header(icon, title, subtitle)
    if series is None or series.empty:
        st.info("No data available for this view.")
        return
    labels, values = series.index.astype(str), series.values
    fig, ax = plt.subplots(figsize=figsize)
    if horizontal:
        ax.barh(labels, values, color=color, height=0.6, zorder=3)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#F3F4F6", linewidth=0.8)
        ax.grid(axis="y", visible=False)
    else:
        ax.bar(labels, values, color=color, width=0.65, zorder=3, edgecolor="none")
        ax.tick_params(axis="x", rotation=45)
    ax.set_ylabel("Messages" if not horizontal else "")
    _style_ax(ax)
    _close(fig)


# ---------------------------------------------------------------------------
# Section renderers
# ---------------------------------------------------------------------------
def _render_kpi_cards(selected_user: str, df: pd.DataFrame) -> None:
    """Render the 8-card KPI grid (replaces st.metric rows). Logic unchanged."""
    num_messages, num_words, num_media, num_links = helper.fetch_stats(selected_user, df)
    avg_per_day = helper.average_messages_per_day(selected_user, df)
    streak      = helper.longest_conversation_streak(selected_user, df)
    response    = helper.response_time_analysis(selected_user, df)
    active_hour = helper.most_active_hour(selected_user, df)

    non_zero = active_hour[active_hour > 0]
    top_hour = int(non_zero.idxmax()) if not non_zero.empty else None

    def _fmt_h(h: int | None) -> str:
        if h is None:
            return "—"
        return f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}"

    values = [
        f"{num_messages:,}",
        f"{num_words:,}",
        f"{num_media:,}",
        f"{num_links:,}",
        str(avg_per_day),
        f"{streak['streak_days']} days" if streak["streak_days"] else "—",
        f"{response['average_minutes']} min" if response["samples"] else "—",
        _fmt_h(top_hour),
    ]

    html = '<div class="kpi-grid">'
    for (ico, lbl, color, bg, desc), val in zip(_KPI, values):
        html += (
            f'<div class="kpi-card" style="--kc:{color};--kb:{bg}">'
            f'<div class="kpi-top"><div class="kpi-ico">{_icon(ico, 20)}</div></div>'
            f'<div class="kpi-lbl">{lbl}</div>'
            f'<div class="kpi-val">{val}</div>'
            f'<div class="kpi-desc">{desc}</div></div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def _render_interesting_facts(selected_user: str, df: pd.DataFrame) -> None:
    """Render Interesting Facts cards with SVG icons (no emoji). Logic unchanged."""
    facts = helper.interesting_facts(selected_user, df)
    if not facts:
        return
    _section_header("info", "Interesting Facts", "A quick glance at what makes your chat unique")
    html = '<div class="facts-grid">'
    for fact in facts:
        color    = fact.get("color",       "#25D366")
        title    = fact.get("title",       "")
        desc     = fact.get("description", "")
        tip      = fact.get("tooltip",     "")
        ico_name = _FACT_ICON_MAP.get(title, "message-circle")
        tip_html = f'<div class="fact-tip">{tip}</div>' if tip else ""
        html += (
            f'<div class="fact-card" style="--cc:{color}">'
            f'<div class="fact-ico">{_icon(ico_name, 16)}</div>'
            f'<div class="fact-lbl">{title}</div>'
            f'<div class="fact-desc">{desc}</div>{tip_html}</div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def _render_overview_tab(selected_user: str, df: pd.DataFrame) -> None:
    col1, col2 = st.columns(2)
    with col1:
        _plot_line("Monthly Timeline", helper.monthly_timeline(selected_user, df),
                   "time", "message", color="#25D366", icon="line-chart",
                   subtitle="Messages sent per month")
        _plot_line("Daily Timeline", helper.daily_timeline(selected_user, df),
                   "only_date", "message", color="#3B82F6", icon="activity",
                   subtitle="Messages sent per day")
    with col2:
        _plot_bar("Most Active Day", helper.week_activity_map(selected_user, df),
                  "#8B5CF6", icon="bar-chart-3", subtitle="Messages by day of week")
        _plot_bar("Most Active Month", helper.month_activity_map(selected_user, df),
                  "#F59E0B", icon="calendar", subtitle="Messages by calendar month")


def _render_trends_tab(selected_user: str, df: pd.DataFrame) -> None:
    _chart_header("grid", "Activity Heatmap", "Message density by day and hour")
    heatmap = helper.activity_heatmap(selected_user, df)
    if heatmap.empty:
        st.info("No activity heatmap could be built from the selected data.")
    else:
        fig, ax = plt.subplots(figsize=(14, 4.5))
        sns.heatmap(heatmap, cmap=_WA_CMAP, linewidths=0.3, linecolor="#F3F4F6",
                    ax=ax, cbar_kws={"shrink": 0.6})
        ax.set_xlabel("Hour period")
        ax.set_ylabel("Day of week")
        ax.tick_params(axis="x", rotation=45)
        _close(fig)

    _chart_header("bar-chart-3", "Monthly Growth", "Month-over-month message count")
    growth = helper.monthly_growth(selected_user, df)
    if growth.empty:
        st.info("No monthly growth data available.")
    else:
        st.dataframe(growth, use_container_width=True)

    _chart_header("clock", "Messages by Hour", "Hourly message distribution across the day")
    active_hour = helper.most_active_hour(selected_user, df)
    if active_hour.empty:
        st.info("No hour-level activity data available.")
    else:
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.fill_between(active_hour.index.astype(int), active_hour.values,
                        alpha=0.15, color="#06B6D4")
        ax.plot(active_hour.index.astype(int), active_hour.values,
                color="#06B6D4", linewidth=2.2, zorder=3)
        ax.set_xticks(range(0, 24, 2))
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Messages")
        _style_ax(ax)
        _close(fig)


def _render_users_tab(selected_user: str, df: pd.DataFrame) -> None:
    if selected_user == "Overall":
        # ── Existing: Most Active Members ───────────────────────────────────
        _chart_header("users", "Most Active Members", "Message count per participant")
        busy_users, busy_users_df = helper.most_busy_users(df)
        if busy_users.empty:
            st.info("No user breakdown is available.")
        else:
            col1, col2 = st.columns([2, 1])
            with col1:
                fig, ax = plt.subplots(figsize=(10, 3.5))
                ax.bar(busy_users.index.astype(str), busy_users.values,
                       color="#25D366", width=0.65, zorder=3, edgecolor="none")
                ax.tick_params(axis="x", rotation=45)
                ax.set_ylabel("Messages")
                _style_ax(ax)
                _close(fig)
            with col2:
                st.dataframe(busy_users_df, use_container_width=True)

        # ── NEW: User Comparison — grouped bar chart + table ─────────────────
        _section_header(
            "layout-dash",
            "User Comparison",
            "Side-by-side statistics for every participant",
        )
        comparison = helper.compare_users(df)
        if comparison.empty:
            st.info("Not enough data for a user comparison.")
        else:
            cmp_col1, cmp_col2 = st.columns([3, 2])
            with cmp_col1:
                _chart_header(
                    "bar-chart-3",
                    "Grouped Comparison Chart",
                    "Messages · Words · Media · Links · Avg Msg Length per user",
                )
                metrics = [
                    ("messages",           "Messages",          "#25D366"),
                    ("words",              "Words",             "#3B82F6"),
                    ("media_messages",     "Media Shared",      "#8B5CF6"),
                    ("links",              "Links Shared",      "#F59E0B"),
                    ("avg_message_length", "Avg Msg Length",    "#EF4444"),
                ]
                fig_cmp = go.Figure()
                for col_key, label, color in metrics:
                    if col_key in comparison.columns:
                        fig_cmp.add_trace(
                            go.Bar(
                                name=label,
                                x=comparison["user"].astype(str),
                                y=comparison[col_key],
                                marker_color=color,
                                text=comparison[col_key].round(1),
                                textposition="outside",
                                textfont=dict(size=9),
                            )
                        )
                fig_cmp.update_layout(
                    barmode="group",
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    font=dict(family="Inter, sans-serif", size=11, color="#374151"),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1,
                        font=dict(size=10),
                    ),
                    xaxis=dict(
                        tickfont=dict(size=10),
                        gridcolor="#F3F4F6",
                        linecolor="#E5E7EB",
                    ),
                    yaxis=dict(
                        gridcolor="#F3F4F6",
                        linecolor="#E5E7EB",
                        zeroline=False,
                    ),
                    margin=dict(l=0, r=0, t=40, b=10),
                    height=380,
                )
                st.plotly_chart(fig_cmp, use_container_width=True)

            with cmp_col2:
                _chart_header(
                    "layout-dash",
                    "Comparison Table",
                    "Full stats per participant",
                )
                display_df = comparison.copy()
                display_df.columns = [
                    c.replace("_", " ").title() for c in display_df.columns
                ]
                display_df = display_df.rename(columns={
                    "Media Messages": "Media",
                    "Avg Message Length": "Avg Len",
                })
                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        comparison = helper.compare_users(df, [selected_user])
        if comparison.empty:
            st.info("No comparison data available for the selected user.")
        else:
            st.dataframe(comparison, use_container_width=True)

    _chart_header("link-2", "Top Shared Domains", "Most frequently shared link destinations")
    top_domains = helper.top_shared_domains(selected_user, df)
    if top_domains.empty:
        st.info("No shared links were found in the selected chat scope.")
    else:
        st.dataframe(top_domains, use_container_width=True)


def _render_text_tab(selected_user: str, df: pd.DataFrame) -> None:
    _chart_header("cloud", "Word Cloud", "Most frequent words in the conversation")
    try:
        wordcloud = helper.create_wordcloud(selected_user, df)
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        _close(fig)
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Word cloud rendering failed.")
        st.warning(f"Word cloud could not be generated: {exc}")

    # ── NEW: Top 20 Most Used Words — Plotly horizontal bar ──────────────────
    _chart_header("type", "Top 20 Most Used Words", "Frequency of the most common words in this chat")
    common_words = helper.most_common_words(selected_user, df)
    if common_words.empty:
        st.info("No common words could be calculated.")
    else:
        words_sorted = common_words.sort_values(1, ascending=True).tail(20)
        fig_words = go.Figure(
            go.Bar(
                x=words_sorted[1],
                y=words_sorted[0].astype(str),
                orientation="h",
                marker=dict(
                    color=words_sorted[1],
                    colorscale=[
                        [0.0, "#BFDBFE"],
                        [0.5, "#3B82F6"],
                        [1.0, "#1D4ED8"],
                    ],
                    showscale=False,
                    line=dict(width=0),
                ),
                text=words_sorted[1],
                textposition="outside",
                textfont=dict(size=10, color="#374151"),
                hovertemplate="<b>%{y}</b><br>Count: %{x:,}<extra></extra>",
            )
        )
        fig_words.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font=dict(family="Inter, sans-serif", size=11, color="#374151"),
            xaxis=dict(
                title="Frequency",
                gridcolor="#F3F4F6",
                linecolor="#E5E7EB",
                zeroline=False,
            ),
            yaxis=dict(
                title="",
                tickfont=dict(size=11),
                linecolor="#E5E7EB",
                gridcolor="rgba(0,0,0,0)",
            ),
            margin=dict(l=10, r=60, t=20, b=30),
            height=520,
        )
        st.plotly_chart(fig_words, use_container_width=True)

    # ── NEW: Emoji Analysis — table + Plotly interactive pie ─────────────────
    _chart_header("smile", "Emoji Analysis", "Most frequently used emoji in the chat")
    emoji_df = helper.emoji_helper(selected_user, df)
    if emoji_df.empty:
        st.info("No emojis were detected in this chat scope.")
    else:
        col1, col2 = st.columns([1, 1.4])
        with col1:
            _chart_header("layout-dash", "Emoji Frequency Table", "All emojis ranked by usage")
            st.dataframe(
                emoji_df.rename(columns={0: "Emoji", 1: "Count"}),
                use_container_width=True,
                hide_index=True,
            )
        with col2:
            _chart_header("smile", "Top 10 Emojis", "Distribution of the 10 most-used emojis")
            top10 = emoji_df.head(10).copy()
            pie_colors = [
                "#25D366", "#128C7E", "#3B82F6", "#8B5CF6",
                "#F59E0B", "#EF4444", "#06B6D4", "#6366F1",
                "#10B981", "#F97316",
            ]
            fig_emoji = go.Figure(
                go.Pie(
                    labels=top10[0].astype(str),
                    values=top10[1],
                    hole=0.35,
                    marker=dict(
                        colors=pie_colors[: len(top10)],
                        line=dict(color="#FFFFFF", width=2),
                    ),
                    textinfo="label+percent",
                    textfont=dict(size=12),
                    hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
                    pull=[0.03] * len(top10),
                    direction="clockwise",
                    sort=True,
                )
            )
            fig_emoji.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(family="Inter, sans-serif", size=11, color="#374151"),
                showlegend=True,
                legend=dict(
                    orientation="v",
                    yanchor="middle",
                    y=0.5,
                    xanchor="left",
                    x=1.02,
                    font=dict(size=11),
                ),
                margin=dict(l=10, r=10, t=10, b=10),
                height=400,
            )
            st.plotly_chart(fig_emoji, use_container_width=True)

    with st.expander("Response time & streak details", expanded=False):
        response = helper.response_time_analysis(selected_user, df)
        streak   = helper.longest_conversation_streak(selected_user, df)
        st.json({
            "average_response_minutes": response["average_minutes"],
            "median_response_minutes":  response["median_minutes"],
            "response_time_samples":    response["samples"],
            "longest_streak_days":      streak["streak_days"],
            "streak_start":             str(streak["start_date"] or "N/A"),
            "streak_end":               str(streak["end_date"]   or "N/A"),
        })


def _render_export_tab(
    selected_user: str, df: pd.DataFrame, file_bytes: bytes
) -> None:
    _section_header("download", "Download Reports", "Export your analysis as CSV or PDF")
    summary   = helper.build_summary_report(selected_user, df)
    csv_bytes = summary.to_csv(index=False).encode("utf-8")
    safe_name = selected_user.lower().replace(" ", "_")

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="Download CSV Summary",
            data=csv_bytes,
            file_name=f"whatsapp_summary_{safe_name}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col2:
        with st.spinner("Preparing PDF…"):
            pdf_bytes = _cached_pdf(selected_user, file_bytes)
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name=f"whatsapp_report_{safe_name}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    _chart_header("bar-chart-3", "Summary Table", "All computed metrics in one view")
    st.dataframe(summary, use_container_width=True)


# ---------------------------------------------------------------------------
# Sidebar — branding header + upload widget
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    f'<div class="sb-brand">'
    f'<div class="sb-mark">{_icon("message-circle", 18)}</div>'
    f'<div><div class="sb-name">WhatsApp Analytics</div>'
    f'<div class="sb-sub">Chat Intelligence</div></div></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown('<span class="sb-sec">Upload</span>', unsafe_allow_html=True)
uploaded_file = st.sidebar.file_uploader(
    "Chat export file",
    type=["txt"],
    help="Export a chat from WhatsApp → ⋮ → More → Export chat → Without media",
    label_visibility="collapsed",
)

# ---------------------------------------------------------------------------
# Early exit — no file uploaded
# ---------------------------------------------------------------------------
if uploaded_file is None:
    _render_header()
    _render_empty_state()
    st.stop()

# ---------------------------------------------------------------------------
# Parse the uploaded file  (logic UNCHANGED)
# ---------------------------------------------------------------------------
file_bytes = uploaded_file.getvalue()
try:
    with st.spinner("Analysing your chat export…"):
        df = _parse_chat(file_bytes)
except UnicodeDecodeError:
    st.error("The file could not be decoded. Try re-exporting as plain text and uploading again.")
    LOGGER.error("UnicodeDecodeError on uploaded file: %s", uploaded_file.name)
    st.stop()
except Exception as exc:  # noqa: BLE001
    LOGGER.exception("Failed to parse uploaded chat export.")
    st.error(f"Unable to parse the chat export: {exc}")
    st.stop()

if df.empty:
    st.error(
        "The file was read successfully, but no valid WhatsApp messages were detected. "
        "Make sure you uploaded a WhatsApp `.txt` export (not a screenshot or other file type)."
    )
    st.stop()

LOGGER.info(
    "Loaded '%s' — %d rows, %d unique users.",
    uploaded_file.name, len(df),
    df.loc[~df["is_group_notification"], "user"].nunique()
    if "is_group_notification" in df.columns else "?",
)

# ---------------------------------------------------------------------------
# Sidebar — controls shown after a valid file is loaded
# ---------------------------------------------------------------------------
st.sidebar.success(f"✅ {len(df):,} messages loaded")

real_users = (
    df.loc[~df["user"].eq("group_notification"), "user"]
    .dropna().astype(str).unique().tolist()
)
real_users.sort()
real_users.insert(0, "Overall")

st.sidebar.markdown('<span class="sb-sec">Analysis</span>', unsafe_allow_html=True)
selected_user    = st.sidebar.selectbox("Analyse", real_users, index=0,
                                        label_visibility="collapsed")
show_raw_preview = st.sidebar.checkbox("Show raw data preview", value=False)
run_analysis     = st.sidebar.button("Run Analysis", type="primary", use_container_width=True)

st.sidebar.markdown("---")
with st.sidebar.expander("How to export a chat"):
    st.markdown("""
    1. Open a chat in WhatsApp
    2. Tap **⋮ → More → Export chat**
    3. Choose **Without media**
    4. Upload the `.txt` file above
    """)

st.sidebar.markdown(
    '<div class="sb-foot">WhatsApp Analytics · v2.0</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------------
_render_header(
    file_loaded=True,
    file_name=uploaded_file.name,
    msg_count=len(df),
    selected_user=selected_user,
)

if show_raw_preview:
    with st.expander("Raw data preview (first 25 rows)", expanded=False):
        st.dataframe(df.head(25), use_container_width=True)

if run_analysis:
    _render_kpi_cards(selected_user, df)
    st.markdown("<br>", unsafe_allow_html=True)
    _render_interesting_facts(selected_user, df)
    st.markdown("<br>", unsafe_allow_html=True)

    overview_tab, trends_tab, users_tab, text_tab, export_tab = st.tabs([
        "  Overview",
        "  Trends",
        "  People",
        "  Content",
        "  Export",
    ])

    with overview_tab:
        _render_overview_tab(selected_user, df)
    with trends_tab:
        _render_trends_tab(selected_user, df)
    with users_tab:
        _render_users_tab(selected_user, df)
    with text_tab:
        _render_text_tab(selected_user, df)
    with export_tab:
        _render_export_tab(selected_user, df, file_bytes)

else:
    st.markdown(
        f'<div class="empty-wrap" style="padding:3rem 2rem">'
        f'<div class="empty-ico" style="width:60px;height:60px">'
        f'{_icon("bar-chart-3", 28, 1.5)}</div>'
        f'<div class="empty-title" style="font-size:1.1rem">Ready to analyse</div>'
        f'<div class="empty-body">Select a user from the sidebar and click '
        f'<b>Run Analysis</b> to generate your dashboard.</div></div>',
        unsafe_allow_html=True,
    )
