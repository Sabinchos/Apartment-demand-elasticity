import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Дашборд эластичности спроса",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE     = Path(__file__).parent
DASH_DIR = BASE / "data/processed/multilevel_elasticity/dashboard"
COEF_PATH = BASE / "data/processed/multilevel_elasticity/model_output/elasticity_coefficients.json"

CLASS_COLOR = {"комфорт": "#1f77b4", "бизнес": "#ff7f0e"}
ROOM_LABELS  = {"0": "Студия", "1": "1", "2": "2", "3": "3", "4": "4", "4+": "4+", "5": "5+"}

DIM_ORDER = ["region", "okrug", "class", "project", "room"]
FILTER_DIM = {
    "macro_region":        ("macro_region",        "region"),
    "okrug":               ("okrug",               "okrug"),
    "project_class_model": ("project_class_model", "class"),
    "project_group_id":    ("project_group_id",    "project"),
    "room_group":          ("room_group",           "room"),
}

BETA_SOURCE_LABEL = {
    "segment": "индивидуальная оценка",
    "level":   "оценка по типу сегмента",
    "global":  "оценка всего рынка",
}

st.markdown("""
<style>
.block-container { padding-top:1.8rem; padding-bottom:2rem; }
h1 { margin-bottom:0.3rem; }
h3 { margin-top:0.5rem; margin-bottom:0.2rem;
     font-size:1.35rem !important; line-height:1.18 !important; }
.kpi-card {
    border:1px solid rgba(49,51,63,.18); border-radius:14px;
    padding:12px 14px; height:100px;
    background:rgba(250,250,250,.78);
    display:flex; flex-direction:column; justify-content:flex-start;
}
.kpi-label { font-size:.82rem; color:rgba(49,51,63,.68);
             line-height:1.15; min-height:26px; }
.kpi-value { font-size:1.10rem; font-weight:700; color:rgb(38,39,48);
             line-height:1.15; word-break:break-word; margin-top:3px; }
.kpi-delta { font-size:.80rem; line-height:1.1; margin-top:6px; }
.kpi-delta-empty    { display:block; min-height:0; }
.kpi-delta-positive { color:#1a7f37; font-weight:600; }
.kpi-delta-negative { color:#d1242f; font-weight:600; }
.kpi-delta-neutral  { color:rgba(49,51,63,.60); }
.block-note { font-size:.90rem; color:rgba(49,51,63,.68);
              margin-top:-.2rem; margin-bottom:.75rem; }
div[data-testid="stDataFrame"] div[role="gridcell"],
div[data-testid="stDataFrame"] div[role="columnheader"] {
    font-size:.76rem !important; line-height:1.05rem !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    scopes    = pd.read_parquet(DASH_DIR / "multilevel_dashboard_scopes.parquet")
    fmap      = pd.read_parquet(DASH_DIR / "multilevel_filter_map.parquet")
    scenarios = pd.read_parquet(DASH_DIR / "multilevel_elasticity_scenarios.parquet")
    map_obj   = pd.read_parquet(DASH_DIR / "multilevel_map_objects.parquet")
    comp      = pd.read_parquet(DASH_DIR / "multilevel_competitor_features.parquet")
    with open(COEF_PATH) as f:
        coefs = json.load(f)
    for df in (scopes, fmap, map_obj, comp):
        for col in ("project_group_id", "room_group"):
            if col in df.columns:
                df[col] = df[col].astype(str).replace("nan", pd.NA).replace("None", pd.NA)
    return scopes, fmap, scenarios, map_obj, comp, coefs


_scopes_all, fmap, _scenarios_all, _map_obj_all, _comp_all, coefs = load_data()
BETA_OLS = coefs["ols_multilevel"]["beta"]
BETA_DML = coefs["dml"]["beta"]

_period_meta = (
    _scopes_all[["period_label", "forecast_month", "source_month_label"]]
    .drop_duplicates()
    .copy()
)
if "forecast_month" in _period_meta.columns:
    _period_meta["forecast_month"] = pd.to_datetime(_period_meta["forecast_month"], errors="coerce")
    _period_meta = _period_meta.sort_values(["forecast_month", "period_label"])
PERIOD_OPTIONS = _period_meta["period_label"].dropna().astype(str).tolist()
DEFAULT_PERIOD = "май 2025" if "май 2025" in PERIOD_OPTIONS else (PERIOD_OPTIONS[-1] if PERIOD_OPTIONS else None)


def fmt_m2(v):
    if pd.isna(v): return "-"
    if 0 < v < 10: return "<10 м²"
    return f"{v:,.0f} м²".replace(",", " ")

def fmt_price(v):
    return f"{v:,.0f} руб./м²".replace(",", " ") if pd.notna(v) else "-"

def fmt_pct(v):
    return f"{v:+.1f}%" if pd.notna(v) else "-"

def fmt_mln(v):
    if v is None or pd.isna(v): return "-"
    return f"{v/1_000_000:.1f} млн руб."

def fmt_int(v):
    if v is None or pd.isna(v): return "-"
    return f"{int(round(v)):,.0f}".replace(",", " ")

def fmt_area(v):
    if v is None or pd.isna(v): return "-"
    return f"{v:.1f} м²"

def fmt_prob(v):
    if v is None or pd.isna(v): return "-"
    return f"{float(v) * 100:.0f}%"

def _first_notna(row, cols, default=None):
    for c in cols:
        if row is not None and c in row.index and pd.notna(row.get(c)):
            return row.get(c)
    return default

def kpi_card(label, value, delta=None, delta_class="neutral"):
    dhtml = (
        f'<div class="kpi-delta kpi-delta-{delta_class}">{delta}</div>'
        if delta else '<div class="kpi-delta kpi-delta-empty"></div>'
    )
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{dhtml}</div>',
        unsafe_allow_html=True,
    )

def safe_opts(series):
    return sorted(series.dropna().astype(str).unique())

def build_segment_level(active_dims: set) -> str | None:
    parts = [d for d in DIM_ORDER if d in active_dims]
    return "_".join(parts) if parts else None

def find_segment(sel_region, sel_okrug, sel_class, sel_proj_id, sel_room):
    active = {}
    if sel_region:  active["region"]  = ("macro_region",        sel_region)
    if sel_okrug:   active["okrug"]   = ("okrug",               sel_okrug)
    if sel_class:   active["class"]   = ("project_class_model", sel_class)
    if sel_proj_id: active["project"] = ("project_group_id",    str(sel_proj_id))
    if sel_room:    active["room"]    = ("room_group",           str(sel_room))
    if not active:
        return None, None
    level = build_segment_level(set(active.keys()))
    mask = fmap["segment_level"] == level
    for _dim, (col, val) in active.items():
        mask = mask & (fmap[col].astype(str) == str(val))
    match = fmap[mask]
    if match.empty:
        return None, level
    return match.iloc[0]["segment_id"], level

def _has_dashboard_data(sid):
    if not sid: return False
    m = scopes[scopes["segment_id"] == sid]
    return not m.empty and pd.notna(m.iloc[0].get("Q_base_m2")) and pd.notna(m.iloc[0].get("beta_assigned"))

def find_segment_with_fallback(sel_region, sel_okrug, sel_class, sel_proj_id, sel_room):
    sid, lvl = find_segment(sel_region, sel_okrug, sel_class, sel_proj_id, sel_room)
    if _has_dashboard_data(sid):
        return sid, lvl, None

    if sel_room:
        sid, lvl = find_segment(sel_region, sel_okrug, sel_class, sel_proj_id, None)
        if _has_dashboard_data(sid):
            return sid, lvl, f"Нет данных для выбранной комнатности. Расчет на уровне: **{lvl}**."

    if sel_proj_id:
        for _args in [
            (sel_region, sel_okrug, sel_class, None, sel_room),
            (sel_region, sel_okrug, sel_class, None, None),
        ]:
            sid, lvl = find_segment(*_args)
            if _has_dashboard_data(sid):
                return sid, lvl, f"Для выбранного жилого комплекса нет отдельного проектного прогноза. KPI рассчитаны на ближайшем доступном уровне: **{lvl}**."

    if sel_class:
        for _args in [
            (sel_region, sel_okrug, None, None, None),
            (sel_region, None,      None, None, None),
        ]:
            sid, lvl = find_segment(*_args)
            if _has_dashboard_data(sid):
                return sid, lvl, (
                    f"Класс «{sel_class}» не найден в данном разрезе. "
                    f"Расчет на уровне: **{lvl}**."
                )

    if sel_okrug:
        sid, lvl = find_segment(sel_region, None, None, None, None)
        if _has_dashboard_data(sid):
            return sid, lvl, (
                f"Данные по округу «{sel_okrug}» недоступны. "
                f"Расчет на уровне: **{lvl}**."
            )

    if sel_region and (sel_okrug or sel_class or sel_proj_id):
        sid, lvl = find_segment(sel_region, None, None, None, None)
        if _has_dashboard_data(sid):
            return sid, lvl, f"Точный сегмент не найден. Расчет на уровне: **{lvl}**."

    return None, None, None

_proj_lkp = (
    _map_obj_all[["project_group_id", "project_group_name"]]
    .dropna(subset=["project_group_id", "project_group_name"])
    .drop_duplicates()
)
PROJ_NAME_TO_ID = dict(zip(
    _proj_lkp["project_group_name"].astype(str),
    _proj_lkp["project_group_id"].astype(str),
))
PROJ_ID_TO_NAME = dict(zip(
    _proj_lkp["project_group_id"].astype(str),
    _proj_lkp["project_group_name"].astype(str),
))

def _is_bad_project_name(x) -> bool:
    if pd.isna(x):
        return True
    s = str(x).strip()
    if s == "":
        return True
    low = s.lower()
    if low in {"nan", "none", "null", "-", "без названия", "неизвестно"}:
        return True
    if s.isdigit() and len(s) >= 5:
        return True
    return False

_BAD_PROJECT_IDS = set(
    _map_obj_all.loc[
        _map_obj_all["project_group_name"].apply(_is_bad_project_name),
        "project_group_id",
    ]
    .dropna()
    .astype(str)
    .unique()
)

if _BAD_PROJECT_IDS:
    _map_obj_all = _map_obj_all[
        ~_map_obj_all["project_group_id"].astype(str).isin(_BAD_PROJECT_IDS)
    ].copy()
    _comp_all = _comp_all[
        ~_comp_all["project_group_id"].astype(str).isin(_BAD_PROJECT_IDS)
    ].copy()

    _proj_lkp = (
        _map_obj_all[["project_group_id", "project_group_name"]]
        .dropna(subset=["project_group_id", "project_group_name"])
        .drop_duplicates()
    )
    PROJ_NAME_TO_ID = dict(zip(
        _proj_lkp["project_group_name"].astype(str),
        _proj_lkp["project_group_id"].astype(str),
    ))
    PROJ_ID_TO_NAME = dict(zip(
        _proj_lkp["project_group_id"].astype(str),
        _proj_lkp["project_group_name"].astype(str),
    ))

MIN_PROJECT_Q_BASE = 10.0

_FILTER_KEYS = ["f_region", "f_okrug", "f_class", "f_proj", "f_room"]
for _k in _FILTER_KEYS:
    if _k not in st.session_state:
        st.session_state[_k] = None

def reset_filters():
    for _k in _FILTER_KEYS:
        st.session_state[_k] = None

ROOM_DISPLAY_TO_RAW = {v: k for k, v in ROOM_LABELS.items()}

def _guard(key, opts):
    cur = st.session_state.get(key)
    if cur is not None and cur not in opts:
        del st.session_state[key]


st.sidebar.header("Фильтры")
st.sidebar.markdown(
    "<div style='font-size:.82rem;color:rgba(49,51,63,.6);margin-bottom:8px'>"
    "Расчет доступен для любого уровня агрегации рынка.</div>",
    unsafe_allow_html=True,
)

sel_period = st.sidebar.selectbox(
    "Прогнозируемый месяц", PERIOD_OPTIONS,
    index=PERIOD_OPTIONS.index(DEFAULT_PERIOD) if DEFAULT_PERIOD in PERIOD_OPTIONS else 0,
    key="f_period",
    help="Месяц, на который строится прогноз. Например, май 2025 рассчитывается по данным апреля 2025 и историческим lag/rolling-признакам.",
)

scopes    = _scopes_all[_scopes_all["period_label"] == sel_period].copy()
scenarios = _scenarios_all[_scenarios_all["period_label"] == sel_period].copy()
map_obj   = _map_obj_all[_map_obj_all["period_label"] == sel_period].copy()
comp      = _comp_all[_comp_all["period_label"] == sel_period].copy()

_forecast_period_label = (
    scopes["forecast_period_label"].dropna().iloc[0]
    if "forecast_period_label" in scopes.columns and scopes["forecast_period_label"].notna().any()
    else sel_period
)
_source_month_label = (
    scopes["source_month_label"].dropna().iloc[0]
    if "source_month_label" in scopes.columns and scopes["source_month_label"].notna().any()
    else "-"
)

st.sidebar.markdown("<hr style='margin:6px 0 10px'>", unsafe_allow_html=True)

_ss_proj_name = st.session_state.get("f_proj")
_ss_proj_id   = PROJ_NAME_TO_ID.get(str(_ss_proj_name)) if _ss_proj_name else None
_ss_room_raw  = ROOM_DISPLAY_TO_RAW.get(st.session_state.get("f_room") or "")

_mo_base = map_obj.copy()
if _ss_proj_id:
    _mo_base = _mo_base[_mo_base["project_group_id"].astype(str) == str(_ss_proj_id)]
if _ss_room_raw:
    _room_comp_proj_ids = set(
        comp[comp["room_group"].astype(str) == str(_ss_room_raw)]["project_group_id"].dropna().astype(str).unique()
    )
    _mo_base = _mo_base[_mo_base["project_group_id"].astype(str).isin(_room_comp_proj_ids)]

region_opts = safe_opts(_mo_base["macro_region"])
_guard("f_region", region_opts)
sel_region = st.sidebar.selectbox(
    "Регион", region_opts, index=None, placeholder="Выберите...", key="f_region",
)

_mo_r = _mo_base.copy()
if sel_region: _mo_r = _mo_r[_mo_r["macro_region"].astype(str) == sel_region]
okrug_opts = safe_opts(_mo_r["okrug"])
_guard("f_okrug", okrug_opts)
sel_okrug = st.sidebar.selectbox(
    "Округ", okrug_opts, index=None, placeholder="Выберите...", key="f_okrug",
)

_mo_ro = _mo_r.copy()
if sel_okrug: _mo_ro = _mo_ro[_mo_ro["okrug"].astype(str) == sel_okrug]
class_opts = safe_opts(_mo_ro["project_class"])
_guard("f_class", class_opts)
sel_class = st.sidebar.selectbox(
    "Класс", class_opts, index=None, placeholder="Выберите...", key="f_class",
)

_proj_df = map_obj.copy()
if sel_region: _proj_df = _proj_df[_proj_df["macro_region"].astype(str) == sel_region]
if sel_okrug:  _proj_df = _proj_df[_proj_df["okrug"].astype(str) == sel_okrug]
if sel_class:  _proj_df = _proj_df[_proj_df["project_class"].astype(str) == sel_class]
if _ss_room_raw:
    _room_comp_proj_ids = set(
        comp[comp["room_group"].astype(str) == str(_ss_room_raw)]["project_group_id"].dropna().astype(str).unique()
    )
    _proj_df = _proj_df[_proj_df["project_group_id"].astype(str).isin(_room_comp_proj_ids)]
proj_opts = safe_opts(_proj_df["project_group_name"])
_guard("f_proj", proj_opts)
sel_proj_name = st.sidebar.selectbox(
    "Жилой комплекс", proj_opts,
    index=None, placeholder="Выберите...", key="f_proj",
)
sel_proj_id = PROJ_NAME_TO_ID.get(str(sel_proj_name)) if sel_proj_name else None

_comp_df = comp.copy()
if sel_region:  _comp_df = _comp_df[_comp_df["macro_region"].astype(str) == sel_region]
if sel_okrug:   _comp_df = _comp_df[_comp_df["okrug"].astype(str) == sel_okrug]
if sel_class:   _comp_df = _comp_df[_comp_df["project_class"].astype(str) == sel_class]
if sel_proj_id: _comp_df = _comp_df[_comp_df["project_group_id"].astype(str) == str(sel_proj_id)]
room_raw  = safe_opts(_comp_df["room_group"])
room_disp = [ROOM_LABELS.get(r, r) for r in room_raw]
room_d2r  = {d: r for d, r in zip(room_disp, room_raw)}
_guard("f_room", room_disp)
sel_room_display = st.sidebar.selectbox(
    "Комнатность", room_disp, index=None, placeholder="Выберите...", key="f_room",
)
sel_room = room_d2r.get(sel_room_display) if sel_room_display else None

_eff_region = sel_region
_eff_okrug  = sel_okrug
_eff_class  = sel_class
if sel_proj_id:
    _pm = map_obj[map_obj["project_group_id"].astype(str) == str(sel_proj_id)]
    if not _pm.empty:
        _pmr = _pm.iloc[0]
        if not _eff_region and pd.notna(_pmr.get("macro_region")):
            _eff_region = str(_pmr["macro_region"])
        if not _eff_okrug and pd.notna(_pmr.get("okrug")):
            _eff_okrug = str(_pmr["okrug"])
        if not _eff_class and pd.notna(_pmr.get("project_class")):
            _eff_class = str(_pmr["project_class"])

seg_id, seg_level, seg_fallback_note = find_segment_with_fallback(
    _eff_region, _eff_okrug, _eff_class, sel_proj_id, sel_room
)
if seg_id and not _has_dashboard_data(seg_id):
    seg_id = None
    seg_level = None
seg_row = scopes[scopes["segment_id"] == seg_id].iloc[0] if seg_id else None

p0 = float(seg_row["P_base"]) if seg_row is not None and pd.notna(seg_row["P_base"]) else None
_proj_row = (
    map_obj[map_obj["project_group_id"].astype(str) == str(sel_proj_id)].iloc[0]
    if sel_proj_id and not map_obj[map_obj["project_group_id"].astype(str) == str(sel_proj_id)].empty
    else None
)
_cur_price = (
    float(_proj_row["price_w_avg"])
    if _proj_row is not None and pd.notna(_proj_row.get("price_w_avg"))
    else p0
)

if seg_row is not None and p0 is not None and p0 > 0:
    _sl_step = 10_000
    _sl_def  = int((_cur_price // _sl_step) * _sl_step) if _cur_price else int(p0)
    _sl_min  = max(50_000, int((p0 * 0.60 // _sl_step) * _sl_step))
    _sl_max  = int((p0 * 1.60 // _sl_step + 1) * _sl_step)
    _sl_def  = max(_sl_min, min(_sl_max, _sl_def))
    my_price = st.sidebar.slider(
        "Плановая цена, руб./м²",
        min_value=_sl_min, max_value=_sl_max,
        value=_sl_def, step=_sl_step, format="%d руб./м²",
    )
    price_delta_pct = (my_price - p0) / p0 * 100
else:
    my_price = None
    price_delta_pct = 0.0

st.sidebar.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
st.sidebar.button("Сбросить фильтры", use_container_width=True, on_click=reset_filters)



def _get_prev_q_base_for_segment(segment_id, current_period_label):
    """Q_base предыдущего прогнозируемого месяца для того же segment_id."""
    if not segment_id or "period_label" not in _scopes_all.columns:
        return None, None

    cur_meta = _period_meta[_period_meta["period_label"].astype(str) == str(current_period_label)].copy()
    if cur_meta.empty or "forecast_month" not in cur_meta.columns:
        return None, None

    cur_month = pd.to_datetime(cur_meta["forecast_month"].iloc[0], errors="coerce")
    if pd.isna(cur_month):
        return None, None

    prev_meta = _period_meta[
        pd.to_datetime(_period_meta["forecast_month"], errors="coerce") < cur_month
    ].sort_values("forecast_month")

    if prev_meta.empty:
        return None, None

    for _, r in prev_meta.iloc[::-1].iterrows():
        prev_label = str(r["period_label"])
        prev_rows = _scopes_all[
            (_scopes_all["period_label"].astype(str) == prev_label) &
            (_scopes_all["segment_id"].astype(str) == str(segment_id))
        ]
        if not prev_rows.empty and pd.notna(prev_rows.iloc[0].get("Q_base_m2")):
            return float(prev_rows.iloc[0]["Q_base_m2"]), prev_label

    return None, None

if seg_row is not None and my_price is not None:
    q0       = float(seg_row["Q_base_m2"]) if pd.notna(seg_row["Q_base_m2"]) else None
    beta     = float(seg_row["beta_assigned"]) if pd.notna(seg_row["beta_assigned"]) else None
    beta_src = str(seg_row["beta_source"])
    shock    = price_delta_pct / 100
    q_sc     = q0 * (1 + shock) ** beta if q0 is not None and beta is not None else None
    dq_pct   = ((q_sc / q0) - 1) * 100 if q0 is not None and q0 > 0 and q_sc is not None else None
else:
    q0 = q_sc = dq_pct = beta = None
    beta_src = None

rev_base      = (p0 * q0)        if (p0 is not None and q0 is not None)            else None
rev_sc        = (my_price * q_sc) if (my_price is not None and q_sc is not None)    else None

p0_ui = round(p0) if p0 is not None and pd.notna(p0) else None
q0_ui = round(q0) if q0 is not None and pd.notna(q0) else None
q_sc_ui = round(q_sc) if q_sc is not None and pd.notna(q_sc) else None

rev_base_ui = (p0_ui * q0_ui) if (p0_ui is not None and q0_ui is not None) else None
rev_sc_ui = (my_price * q_sc_ui) if (my_price is not None and q_sc_ui is not None) else None
rev_delta_pct = ((rev_sc_ui / rev_base_ui) - 1) * 100 if (rev_base_ui and rev_base_ui > 0 and rev_sc_ui is not None) else None

_prev_q_base, _prev_q_label = _get_prev_q_base_for_segment(seg_id, sel_period) if seg_id else (None, None)
if q0 is not None and _prev_q_base is not None and _prev_q_base > 0:
    _q_dyn_pct = (q0 / _prev_q_base - 1) * 100
    if _q_dyn_pct > 3:
        _q_dyn_label = "рост"
        _q_dyn_class = "positive"
    elif _q_dyn_pct < -3:
        _q_dyn_label = "снижение"
        _q_dyn_class = "negative"
    else:
        _q_dyn_label = "стабильность"
        _q_dyn_class = "neutral"
else:
    _q_dyn_pct = None
    _q_dyn_label = "недоступно"
    _q_dyn_class = "neutral"

comp_row = None
if sel_proj_id and sel_room:
    _cr = comp[
        (comp["project_group_id"].astype(str) == str(sel_proj_id)) &
        (comp["room_group"].astype(str) == str(sel_room))
    ]
    comp_row = _cr.iloc[0] if not _cr.empty else None

def _get_market_stats(eff_region=None, eff_okrug=None, eff_class=None):
    _reg = eff_region
    _okr = eff_okrug
    _cls = eff_class
    if comp_row is not None:
        return {
            "w_avg":  comp_row.get("market_price_w_avg"),
            "median": comp_row.get("market_price_median"),
            "min":    comp_row.get("market_price_min"),
            "max":    comp_row.get("market_price_max"),
            "source": "конкуренты проекта",
        }
    if sel_room:
        dfc = comp.copy()
        if _reg:        dfc = dfc[dfc["macro_region"].astype(str) == _reg]
        if _okr:        dfc = dfc[dfc["okrug"].astype(str) == _okr]
        if _cls:        dfc = dfc[dfc["project_class"].astype(str) == _cls]
        dfc = dfc[dfc["room_group"].astype(str) == str(sel_room)]
        if sel_proj_id: dfc = dfc[dfc["project_group_id"].astype(str) != str(sel_proj_id)]
        prices = dfc["price_w_avg"].dropna()
        if len(prices) < 2:
            return {"w_avg": None, "median": None, "min": None, "max": None, "source": "рынок"}
        weights = dfc.loc[prices.index, "supply_m2"].fillna(0)
        valid_w = weights > 0
        w_avg = (
            float(np.average(prices[valid_w], weights=weights[valid_w]))
            if valid_w.sum() >= 2 else float(prices.mean())
        )
        return {
            "w_avg":  w_avg,
            "median": float(prices.median()),
            "min":    float(prices.min()),
            "max":    float(prices.max()),
            "source": "рынок по комнатности",
        }
    df = map_obj.copy()
    if _reg:        df = df[df["macro_region"].astype(str) == _reg]
    if _okr:        df = df[df["okrug"].astype(str) == _okr]
    if _cls:        df = df[df["project_class"].astype(str) == _cls]
    if sel_proj_id: df = df[df["project_group_id"].astype(str) != str(sel_proj_id)]
    prices = df["price_w_avg"].dropna()
    if len(prices) < 2:
        return {"w_avg": None, "median": None, "min": None, "max": None, "source": "рынок"}
    weights = df.loc[prices.index, "supply_m2"].fillna(0)
    valid_w = weights > 0
    w_avg = (
        float(np.average(prices[valid_w], weights=weights[valid_w]))
        if valid_w.sum() >= 2 else float(prices.mean())
    )
    return {
        "w_avg":  w_avg,
        "median": float(prices.median()),
        "min":    float(prices.min()),
        "max":    float(prices.max()),
        "source": "рынок (проекты в разрезе)",
    }

_fallback_dropped_class = bool(seg_fallback_note and "Класс" in seg_fallback_note)
_mkt_eff_class = None if _fallback_dropped_class else _eff_class

_mkt_stats = (
    _get_market_stats(eff_region=_eff_region, eff_okrug=_eff_okrug, eff_class=_mkt_eff_class)
    if any([sel_region, sel_okrug, sel_class, sel_proj_id, sel_room]) else {}
)
_mkt_price = (
    float(_mkt_stats["w_avg"])
    if _mkt_stats.get("w_avg") is not None and pd.notna(_mkt_stats.get("w_avg"))
    else None
)
_mkt_median_price = (
    float(_mkt_stats["median"])
    if _mkt_stats.get("median") is not None and pd.notna(_mkt_stats.get("median"))
    else None
)

_offer_wavg_price = p0
_offer_median_price = (
    float(seg_row["P_median_base"])
    if seg_row is not None and "P_median_base" in seg_row.index and pd.notna(seg_row.get("P_median_base"))
    else _mkt_median_price
)


def _get_current_supply_metrics():
    """Лоты и средняя площадь по текущему выбранному разрезу на базе предложения."""
    df = comp.copy()
    if _eff_region:
        df = df[df["macro_region"].astype(str) == _eff_region]
    if _eff_okrug:
        df = df[df["okrug"].astype(str) == _eff_okrug]
    if _mkt_eff_class:
        df = df[df["project_class"].astype(str) == _mkt_eff_class]
    if sel_proj_id:
        df = df[df["project_group_id"].astype(str) == str(sel_proj_id)]
    if sel_room:
        df = df[df["room_group"].astype(str) == str(sel_room)]

    n_lots = pd.to_numeric(df.get("n_lots", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()
    supply_m2 = pd.to_numeric(df.get("supply_m2", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()
    avg_area = supply_m2 / n_lots if n_lots > 0 else np.nan
    return n_lots, supply_m2, avg_area

_n_lots_current, _supply_m2_current, _avg_area_current = _get_current_supply_metrics()


st.title("Дашборд эластичности спроса на квартиры")

with st.expander("Как использовать дашборд", expanded=False):
    st.markdown("""
**Назначение дашборда.**  
Дашборд показывает прогноз спроса на квартиры на выбранный месяц и позволяет оценить, как изменение плановой цены влияет на спрос и выручку через коэффициент эластичности.

**1. Выберите прогнозируемый месяц и рыночный разрез.**  
Можно выбрать регион, округ, класс, жилой комплекс и комнатность. Фильтры взаимосвязаны: можно начинать как с региона/класса, так и с конкретного жилого комплекса.  
Метрики предложения считаются по подготовленной базе предложения: количество лотов, объем предложения, средняя площадь, средневзвешенная и медианная цена предложения.

**2. Интерпретируйте верхние карточки.**  
`Q_base` — базовый прогноз спроса модели на выбранный месяц.  
`P_base` — средневзвешенная цена предложения выбранного разреза.  
Базовая выручка считается как `P_base × Q_base`.  
Плановая цена задается слайдером и используется только для сценарного расчета: она не меняет базовый прогноз `Q_base`.

**3. Оцените сценарный эффект цены.**  
Сценарный спрос рассчитывается по формуле:

`Q_сценарный = Q_base × (P_plan / P_base)^β`

Карточки **«Сценарный спрос»** и **«Сценарная выручка»** показывают результат при выбранной плановой цене.  
Кривая эластичности показывает, как спрос меняется при разных изменениях цены, а таблица **«Готовые сценарии»** показывает стандартные ценовые шоки от -30% до +30%.

**4. Используйте карту для анализа предложения и окружения.**  
Карта отображает объекты предложения на уровне жилых комплексов. Если выбрана комнатность, на карте остаются жилые комплексы, где есть предложения этой комнатности, а цена, объем предложения и количество лотов в подсказке считаются по выбранной комнатности.  
Важно: наличие объекта на карте означает, что он есть в подготовленной базе предложения, но не гарантирует отдельный проектный прогноз спроса. Прогноз строится только для уровней, где есть расчетная история спроса; если проектного прогноза нет, KPI рассчитываются на ближайшем доступном уровне агрегации.

**Коротко:**  
карточки предложения показывают, что есть на рынке; `Q_base` показывает, сколько м² модель ожидает продать; сценарный блок показывает, что изменится при другой цене; карта помогает увидеть рыночное окружение.
""")

if seg_row is not None:
    with st.expander("Методология расчета метрик и сценариев", expanded=False):
        _ratio = (my_price / p0) if (my_price is not None and p0 not in [None, 0]) else float("nan")
        _scenario_price = p0
        _scenario_dq = 0.0
        _scenario_rev_delta = 0.0
        _m_qp10 = _first_notna(seg_row, ["Q_p10_m2", "Q_p10"])
        _m_qp50 = _first_notna(seg_row, ["Q_p50_m2", "Q_p50"])
        _m_qp90 = _first_notna(seg_row, ["Q_p90_m2", "Q_p90"])
        _m_range_result = (
            f"{fmt_m2(_m_qp10)} — {fmt_m2(_m_qp90)}; P50 {fmt_m2(_m_qp50)}"
            if any(pd.notna(x) for x in [_m_qp10, _m_qp50, _m_qp90])
            else "-"
        )
        _rows = [
            {"Блок": "KPI", "Показатель": "Базовый спрос", "Формула": "Q_base", "Подстановка": fmt_m2(q0), "Результат": fmt_m2(q0)},
            {"Блок": "KPI", "Показатель": "Прогнозная динамика спроса", "Формула": "Q_base / Q_base_prev − 1", "Подстановка": f"{fmt_m2(q0)} / {fmt_m2(_prev_q_base)} − 1" if _prev_q_base else "-", "Результат": f"{_q_dyn_label}; {fmt_pct(_q_dyn_pct)}" if _q_dyn_pct is not None else "-"},
            {"Блок": "KPI", "Показатель": "Диапазон базового спроса", "Формула": "P10 / P50 / P90", "Подстановка": "квантильные прогнозы базового спроса", "Результат": _m_range_result},
            {"Блок": "KPI", "Показатель": "Объем предложения", "Формула": "supply_m2", "Подстановка": "сумма площадей лотов в предложении выбранного разреза", "Результат": fmt_m2(_supply_m2_current)},
            {"Блок": "KPI", "Показатель": "Количество лотов", "Формула": "n_lots", "Подстановка": "количество квартир/лотов в предложении выбранного разреза", "Результат": fmt_int(_n_lots_current)},
            {"Блок": "KPI", "Показатель": "Средняя площадь", "Формула": "supply_m2 / n_lots", "Подстановка": f"{fmt_m2(_supply_m2_current)} / {fmt_int(_n_lots_current)}", "Результат": fmt_area(_avg_area_current)},
            {"Блок": "KPI", "Показатель": "Средневзвешенная цена предложения (P_base)", "Формула": "weighted_offer_price_m2", "Подстановка": fmt_price(p0), "Результат": fmt_price(p0)},
            {"Блок": "KPI", "Показатель": "Медиана цены предложения", "Формула": "median_offer_price_m2", "Подстановка": fmt_price(_offer_median_price), "Результат": fmt_price(_offer_median_price)},
            {"Блок": "KPI", "Показатель": "Базовая выручка", "Формула": "P_base × Q_base", "Подстановка": f"{fmt_price(p0_ui)} × {fmt_m2(q0_ui)}", "Результат": fmt_mln(rev_base_ui)},
            {"Блок": "KPI", "Показатель": "Плановая цена", "Формула": "P_plan (слайдер)", "Подстановка": fmt_price(my_price), "Результат": fmt_price(my_price)},
            {"Блок": "KPI", "Показатель": "Отклонение от средневзвешенной цены", "Формула": "P_plan / P_base − 1", "Подстановка": f"{fmt_price(my_price)} / {fmt_price(p0)} − 1", "Результат": fmt_pct(price_delta_pct)},
            {"Блок": "KPI", "Показатель": "Сценарный спрос", "Формула": "Q_base × (P_plan/P_base)^β", "Подстановка": f"{fmt_m2(q0)} × ({_ratio:.4f})^{beta:.3f}" if (pd.notna(_ratio) and beta is not None and pd.notna(beta)) else "-", "Результат": fmt_m2(q_sc)},
            {"Блок": "KPI", "Показатель": "Сценарная выручка", "Формула": "P_plan × Q_scenario", "Подстановка": f"{fmt_price(my_price)} × {fmt_m2(q_sc_ui)}", "Результат": fmt_mln(rev_sc_ui)},
            {"Блок": "KPI", "Показатель": "Эластичность OLS (β)", "Формула": "β", "Подстановка": BETA_SOURCE_LABEL.get(beta_src or "", beta_src or ""), "Результат": f"{beta:.3f}" if beta is not None and pd.notna(beta) else "-"},
            {"Блок": "Готовые сценарии", "Показатель": "Изм. цены, %", "Формула": "ΔP", "Подстановка": "стандартный ценовой шок: -30% ... +30%", "Результат": "выбранная строка сценария"},
            {"Блок": "Готовые сценарии", "Показатель": "Цена сценария", "Формула": "P_base × (1 + ΔP)", "Подстановка": "для 0%: P_base × 1", "Результат": fmt_price(_scenario_price)},
            {"Блок": "Готовые сценарии", "Показатель": "Базовый спрос", "Формула": "Q_base", "Подстановка": fmt_m2(q0), "Результат": fmt_m2(q0)},
            {"Блок": "Готовые сценарии", "Показатель": "Сценарный спрос", "Формула": "Q_base × (Цена сценария/P_base)^β", "Подстановка": "для 0%: Q_base × 1^β", "Результат": fmt_m2(q0)},
            {"Блок": "Готовые сценарии", "Показатель": "Изм. спроса, %", "Формула": "Q_scenario / Q_base − 1", "Подстановка": "для 0%: Q_base / Q_base − 1", "Результат": fmt_pct(_scenario_dq)},
            {"Блок": "Готовые сценарии", "Показатель": "Базовая выручка", "Формула": "P_base × Q_base", "Подстановка": f"{fmt_price(p0_ui)} × {fmt_m2(q0_ui)}", "Результат": fmt_mln(rev_base_ui)},
            {"Блок": "Готовые сценарии", "Показатель": "Сценарная выручка", "Формула": "Цена сценария × Q_scenario", "Подстановка": f"{fmt_price(p0_ui)} × {fmt_m2(q0_ui)}", "Результат": fmt_mln(rev_base_ui)},
            {"Блок": "Готовые сценарии", "Показатель": "Изм. выручки, %", "Формула": "Revenue_scenario / Revenue_base − 1", "Подстановка": "для 0%: Rev_base / Rev_base − 1", "Результат": fmt_pct(_scenario_rev_delta)},
        ]
        import pandas as _pd_tbl
        st.dataframe(_pd_tbl.DataFrame(_rows), use_container_width=True, hide_index=True)


_active_label = " · ".join(filter(None, [
    sel_region, sel_okrug, sel_class, sel_proj_name,
    ROOM_LABELS.get(str(sel_room), sel_room) if sel_room else None,
]))
st.caption(
    f"Разрез: **{_active_label or 'весь рынок'}**"
    + (f" → `{seg_level}`" if seg_level else "")
    + (f" - {BETA_SOURCE_LABEL.get(beta_src, beta_src)}" if beta_src else "")
)

if seg_fallback_note:
    st.info(seg_fallback_note)
elif seg_row is None and any([sel_region, sel_okrug, sel_class, sel_proj_id, sel_room]):
    st.warning(
        "Сегмент для выбранной комбинации фильтров не найден. "
        "Попробуйте другое сочетание или уберите один из фильтров."
    )

_KPI_GAP = "<div style='height:12px'></div>"

if _offer_wavg_price and my_price and _offer_wavg_price > 0:
    _prem = (my_price - _offer_wavg_price) / _offer_wavg_price * 100
else:
    _prem = None

_pctl = None
if my_price and any([sel_region, sel_okrug, sel_class, sel_proj_id, sel_room]):
    if sel_room:
        _pctl_df = comp.copy()
        if _eff_region:     _pctl_df = _pctl_df[_pctl_df["macro_region"].astype(str) == _eff_region]
        if _eff_okrug:      _pctl_df = _pctl_df[_pctl_df["okrug"].astype(str) == _eff_okrug]
        if _mkt_eff_class:  _pctl_df = _pctl_df[_pctl_df["project_class"].astype(str) == _mkt_eff_class]
        if sel_proj_id:     _pctl_df = _pctl_df[_pctl_df["project_group_id"].astype(str) != str(sel_proj_id)]
        _pctl_df = _pctl_df[_pctl_df["room_group"].astype(str) == str(sel_room)]
        _pctl_prices = _pctl_df["price_w_avg"].dropna()
    else:
        _pctl_df = map_obj.copy()
        if _eff_region:     _pctl_df = _pctl_df[_pctl_df["macro_region"].astype(str) == _eff_region]
        if _eff_okrug:      _pctl_df = _pctl_df[_pctl_df["okrug"].astype(str) == _eff_okrug]
        if _mkt_eff_class:  _pctl_df = _pctl_df[_pctl_df["project_class"].astype(str) == _mkt_eff_class]
        if sel_proj_id:     _pctl_df = _pctl_df[_pctl_df["project_group_id"].astype(str) != str(sel_proj_id)]
        _pctl_prices = _pctl_df["price_w_avg"].dropna()
    if len(_pctl_prices) >= 2:
        _pctl = float((_pctl_prices < my_price).sum() / len(_pctl_prices) * 100)

k1, k2, k3, k4 = st.columns(4)
with k1:
    kpi_card("Базовый спрос сегмента", fmt_m2(q0), "прогноз на месяц, Delta LGB", "neutral")
with k2:
    kpi_card("Объём предложения", fmt_m2(_supply_m2_current), "сумма площадей лотов", "neutral")
with k3:
    kpi_card("Количество лотов", fmt_int(_n_lots_current), "лоты в предложении", "neutral")
with k4:
    kpi_card("Средняя площадь", fmt_area(_avg_area_current), "м² на лот", "neutral")

st.markdown(_KPI_GAP, unsafe_allow_html=True)

k5, k6, k7, k8 = st.columns(4)
with k5:
    kpi_card("Базовая выручка / мес.", fmt_mln(rev_base_ui), "P_base × Q_base", "neutral")
with k6:
    kpi_card("Средневзвешенная цена предложения", fmt_price(_offer_wavg_price), "P_base", "neutral")
with k7:
    kpi_card("Медиана цены предложения", fmt_price(_offer_median_price), None, "neutral")
with k8:
    _dc = "positive" if (dq_pct or 0) > 0.05 else ("negative" if (dq_pct or 0) < -0.05 else "neutral")
    _dq_label = f"{fmt_pct(dq_pct)} к базовому спросу" if dq_pct is not None else None
    kpi_card("Сценарный спрос", fmt_m2(q_sc), _dq_label, _dc)

st.markdown(_KPI_GAP, unsafe_allow_html=True)

k9, k10, k11, k12 = st.columns(4)
with k9:
    _p_dc = "positive" if (price_delta_pct or 0) > 0.05 else ("negative" if (price_delta_pct or 0) < -0.05 else "neutral")
    _p_delta = f"{price_delta_pct:+.1f}% к P_base" if my_price else None
    kpi_card("Плановая цена", fmt_price(my_price) if my_price else "-", _p_delta, _p_dc)
with k10:
    _rdc = "positive" if (rev_delta_pct or 0) > 0.05 else ("negative" if (rev_delta_pct or 0) < -0.05 else "neutral")
    _rd_label = f"{fmt_pct(rev_delta_pct)} к базовой выручке" if rev_delta_pct is not None else None
    kpi_card("Сценарная выручка / мес.", fmt_mln(rev_sc_ui), _rd_label, _rdc)
with k11:
    _pc = "negative" if (_prem or 0) > 5 else ("positive" if (_prem or 0) < -5 else "neutral")
    _pctl_label = f"ценовой перцентиль: {_pctl:.0f}%" if _pctl is not None else None
    kpi_card("Отклонение от средневзвешенной цены", fmt_pct(_prem), _pctl_label, _pc)
with k12:
    _beta_str = f"{beta:.3f}" if beta is not None and pd.notna(beta) else "-"
    _src_lbl  = BETA_SOURCE_LABEL.get(beta_src or "", beta_src or "")[:28]
    kpi_card("Эластичность OLS (β)", _beta_str, _src_lbl if beta_src else None, "neutral")

st.markdown(_KPI_GAP, unsafe_allow_html=True)

if q_sc is not None and dq_pct is not None and my_price is not None:
    _d_dir = "снижается" if dq_pct < 0 else "растёт"
    _interp = (
        f"При плановой цене **{fmt_price(my_price)}** прогнозный спрос {_d_dir} "
        f"на **{abs(dq_pct):.1f}%** - составит **{fmt_m2(q_sc)}**."
    )
    if rev_delta_pct is not None:
        _r_dir = "увеличивается" if rev_delta_pct > 0 else "снижается"
        _interp += f" Ожидаемая выручка при этом {_r_dir} на **{abs(rev_delta_pct):.1f}%** ({fmt_mln(rev_sc_ui)})."
    st.info(_interp)

if my_price is not None and abs(price_delta_pct) >= 20:
    st.warning(
        f"Сценарий предполагает изменение цены на **{price_delta_pct:+.1f}%**. "
        "Такое отклонение превышает типичный диапазон краткосрочной ценовой динамики - "
        "интерпретируйте результат осторожно."
    )

if q0 is not None and q0 < 10:
    st.warning(
        f"Q_base = {q0:.1f} м² - очень низкий прогнозный спрос для этого сегмента. "
        "Интерпретируйте сценарные результаты осторожно."
    )

_q_p10 = _q_p50 = _q_p90 = None
if seg_row is not None:
    _q_p10 = _first_notna(seg_row, ["Q_p10_m2", "Q_p10"])
    _q_p50 = _first_notna(seg_row, ["Q_p50_m2", "Q_p50"])
    _q_p90 = _first_notna(seg_row, ["Q_p90_m2", "Q_p90"])

st.markdown("")

col_left, col_right = st.columns([0.64, 0.36], gap="large")

with col_left:
    st.markdown("### Кривая эластичности спроса")
    st.markdown(
        '<div class="block-note">'
        'Кривая показывает, как сценарный спрос меняется при изменении цены: Q = Q_base × (P_plan / P_base)<sup>β</sup>.</div>',
        unsafe_allow_html=True,
    )
    if seg_row is None or my_price is None:
        st.info("Выберите фильтры в боковой панели.")
    else:
        _margin = max(0.32, abs(shock) + 0.10)
        sh = np.linspace(-_margin, _margin, 300)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sh * 100,
            y=[q0 * (1 + s) ** beta / 1000 for s in sh],
            mode="lines", name=f"Кривая спроса (OLS, β={beta:.3f})",
            line=dict(color="#2c7bb6", width=2.6),
        ))
        fig.add_vline(x=0, line_dash="dot", line_color="#8c8c8c", line_width=1.4)
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="lines",
            name="Средневзвешенная цена предложения (P_base)",
            line=dict(color="#8c8c8c", width=1.4, dash="dot"),
            showlegend=True,
        ))
        if _offer_median_price and p0 and p0 > 0:
            _offer_med_delta = (_offer_median_price - p0) / p0 * 100
            fig.add_vline(x=_offer_med_delta, line_dash="dash",
                          line_color="#f28e2b", line_width=1.8)
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="lines",
                name="Медиана цены предложения",
                line=dict(color="#f28e2b", width=1.8, dash="dash"),
                showlegend=True,
            ))
        fig.add_trace(go.Scatter(
            x=[price_delta_pct],
            y=[q0 * (1 + shock) ** beta / 1000] if q0 is not None else [None],
            mode="markers+text",
            name=f"Плановая цена ({price_delta_pct:+.1f}% от базы)",
            marker=dict(size=14, color="#d7191c"),
            text=[f"{q0*(1+shock)**beta/1000:.2f} тыс.м²"] if q0 is not None else [""],
            textposition="top center", textfont=dict(size=10),
        ))
        fig.update_layout(
            xaxis_title="Изменение цены, %",
            yaxis_title="Спрос, тыс. м²",
            xaxis=dict(ticksuffix="%"),
            height=520,
            margin=dict(l=20, r=20, t=10, b=20),
            legend=dict(x=0.98, y=0.98, xanchor="right", yanchor="top",
                        bgcolor="rgba(255,255,255,.86)",
                        bordercolor="rgba(0,0,0,.12)", borderwidth=1,
                        font=dict(size=10)),
        )
        st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.markdown("### Базовый прогноз")
    if seg_row is not None:
        _dyn_sub = (
            f"Q_base к предыдущему месяцу: {fmt_pct(_q_dyn_pct)}"
            if _q_dyn_pct is not None
            else "предыдущий месяц недоступен"
        )
        st.markdown(
            f"""
            <div class="kpi-card" style="height:118px; margin-bottom:12px;">
                <div class="kpi-label">Прогнозная динамика спроса</div>
                <div class="kpi-value">{_q_dyn_label}</div>
                <div class="kpi-delta kpi-delta-{_q_dyn_class}">{_dyn_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if any(pd.notna(x) for x in [_q_p10, _q_p50, _q_p90]):
            st.markdown(
                f"""
                <div class="kpi-card" style="height:118px; margin-bottom:18px;">
                    <div class="kpi-label">Диапазон базового спроса</div>
                    <div class="kpi-value">{fmt_m2(_q_p10)} — {fmt_m2(_q_p90)}</div>
                    <div class="kpi-delta kpi-delta-neutral">
                        P10 {fmt_m2(_q_p10)} · P50 {fmt_m2(_q_p50)} · P90 {fmt_m2(_q_p90)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("Выберите фильтры в боковой панели.")

    st.markdown("### Позиция плановой цены")
    _mkt_src = _mkt_stats.get("source", "рынок") if _mkt_stats else "рынок"
    st.markdown(
        '<div class="block-note">Плановая цена на фоне диапазона цен предложения '
        'в выбранном разрезе.</div>',
        unsafe_allow_html=True,
    )
    if my_price is None or seg_row is None:
        st.info("Выберите фильтры в боковой панели.")
    else:
        _vals = [v for v in [p0, _offer_median_price, my_price] if v is not None and pd.notna(v)]
        if len(_vals) >= 2:
            _mn = max(50_000.0, min(_vals) * 0.85)
            _mx = max(_vals) * 1.15
            if _mx <= _mn:
                _mx = _mn * 1.25
            fig_pos = go.Figure()
            fig_pos.add_trace(go.Bar(
                y=["Предложение"], x=[(_mx - _mn) / 1000], base=[_mn / 1000],
                orientation="h", marker_color="rgba(44,123,182,.18)",
                marker_line_width=0, showlegend=False, hoverinfo="skip",
            ))
            if _offer_median_price is not None and pd.notna(_offer_median_price):
                fig_pos.add_trace(go.Scatter(
                    y=["Предложение"], x=[_offer_median_price / 1000], mode="markers",
                    name=f"Медиана цены предложения ({_offer_median_price/1000:.0f}k)",
                    marker=dict(size=16, color="#f28e2b", symbol="line-ns",
                                line=dict(width=3, color="#f28e2b")),
                ))
            if p0 is not None and pd.notna(p0):
                fig_pos.add_trace(go.Scatter(
                    y=["Предложение"], x=[p0 / 1000], mode="markers",
                    name=f"Средневзвешенная цена предложения ({p0/1000:.0f}k)",
                    marker=dict(size=16, color="#8c8c8c", symbol="line-ns",
                                line=dict(width=3, color="#8c8c8c")),
                ))
            fig_pos.add_trace(go.Scatter(
                y=["Предложение"], x=[my_price / 1000], mode="markers",
                name=f"Плановая ({my_price/1000:.0f}k)",
                marker=dict(size=16, color="#d7191c", symbol="circle",
                            line=dict(width=2, color="#fff")),
            ))
            fig_pos.add_annotation(x=_mn/1000, y=-0.05, text=f"min {_mn/1000:.0f}k",
                showarrow=False, font=dict(size=9, color="#888"),
                yref="paper", yanchor="bottom", xanchor="left")
            fig_pos.add_annotation(x=_mx/1000, y=-0.05, text=f"max {_mx/1000:.0f}k",
                showarrow=False, font=dict(size=9, color="#888"),
                yref="paper", yanchor="bottom", xanchor="right")
            fig_pos.update_layout(
                xaxis_title="Цена, тыс. руб./м²",
                xaxis=dict(range=[_mn/1000, _mx/1000]),
                height=220, margin=dict(l=10, r=10, t=5, b=58),
                legend=dict(orientation="h", x=0.5, xanchor="center",
                            y=-1.2, font=dict(size=10)),
                bargap=0.4, yaxis=dict(showticklabels=False),
            )
            st.plotly_chart(fig_pos, use_container_width=True)
        else:
            st.info("Недостаточно данных для построения графика цен.")

st.markdown("### Готовые сценарии")
st.markdown(
    '<div class="block-note">Прогноз спроса и выручки на выбранный месяц при стандартных ценовых шоках. Во второй колонке показана цена сценария: в строке 0% она равна P_base — средневзвешенной цене предложения; в остальных строках рассчитывается как P_base × (1 + изм. цены).</div>',
    unsafe_allow_html=True,
)
if seg_row is not None and seg_id:
    tbl = (
        scenarios[scenarios["segment_id"] == seg_id]
        [[c for c in ["shock_pct", "P_scenario", "Q_base_m2", "Q_base_total_m2",
                        "Q_scenario", "Q_scenario_total",
                        "Q_scenario_p10", "Q_scenario_p50", "Q_scenario_p90",
                        "delta_q_pct"] if c in scenarios.columns]]
        .copy()
    )
    if p0 is not None and p0 > 0:
        _p_scenario_ui = tbl["P_scenario"].round()
        _q_base_ui = tbl["Q_base_m2"].round()
        _q_scenario_ui = tbl["Q_scenario"].round()
        tbl["rev_base_mln"]  = (round(p0) * _q_base_ui) / 1_000_000
        tbl["rev_sc_mln"]    = (_p_scenario_ui * _q_scenario_ui) / 1_000_000
        tbl["delta_rev_pct"] = (tbl["rev_sc_mln"] / tbl["rev_base_mln"] - 1) * 100
    tbl = tbl.rename(columns={
        "shock_pct":   "Изм. цены, %",
        "P_scenario":  "Цена сценария, руб./м²",
        "Q_base_m2":   "Базовый спрос, м²",
        "Q_scenario":  "Сценарный спрос, м²",
        "delta_q_pct": "Изм. спроса, %",
    })
    tbl["Изм. цены, %"] = tbl["Изм. цены, %"].apply(lambda x: f"{x:+.0f}%")
    tbl["Изм. спроса, %"] = tbl["Изм. спроса, %"].apply(lambda x: f"{x:+.1f}%")
    tbl["Базовый спрос, м²"] = tbl["Базовый спрос, м²"].apply(lambda x: f"{x:,.0f}".replace(",", " "))
    tbl["Сценарный спрос, м²"] = tbl["Сценарный спрос, м²"].apply(lambda x: f"{x:,.0f}".replace(",", " "))
    tbl["Цена сценария, руб./м²"] = tbl["Цена сценария, руб./м²"].apply(lambda x: f"{x:,.0f}".replace(",", " "))
    if "rev_base_mln" in tbl.columns:
        tbl["Базовая выручка, млн"] = tbl["rev_base_mln"].apply(lambda x: f"{x:.1f}")
        tbl["Сценарная выручка, млн"] = tbl["rev_sc_mln"].apply(lambda x: f"{x:.1f}")
        tbl["Изм. выручки, %"] = tbl["delta_rev_pct"].apply(lambda x: f"{x:+.1f}%")
        show_cols = ["Изм. цены, %", "Цена сценария, руб./м²", "Базовый спрос, м²",
                     "Сценарный спрос, м²", "Изм. спроса, %",
                     "Базовая выручка, млн", "Сценарная выручка, млн", "Изм. выручки, %"]
    else:
        show_cols = ["Изм. цены, %", "Цена сценария, руб./м²", "Базовый спрос, м²",
                     "Сценарный спрос, м²", "Изм. спроса, %"]
    st.dataframe(tbl[show_cols], use_container_width=True, hide_index=True, height=420)
else:
    st.info("Сценарии появятся после выбора разреза.")

st.markdown("### Карта объектов предложения")
st.markdown(
    '<div class="block-note">'
    'Карта отображает объекты предложения бизнес- и комфорт-класса в выбранном разрезе. '
    'Если выбран конкретный жилой комплекс, он подсвечивается красной точкой, остальные точки показывают рыночное окружение. '
    'Наличие объекта на карте означает, что он есть в подготовленной базе предложения, но не гарантирует отдельный прогноз спроса по нему.</div>',      
    unsafe_allow_html=True,
)

if sel_room:
    _map_metric_df = comp.copy()
    if _eff_region:
        _map_metric_df = _map_metric_df[_map_metric_df["macro_region"].astype(str) == _eff_region]
    if _eff_okrug:
        _map_metric_df = _map_metric_df[_map_metric_df["okrug"].astype(str) == _eff_okrug]
    if _mkt_eff_class:
        _map_metric_df = _map_metric_df[_map_metric_df["project_class"].astype(str) == _mkt_eff_class]
    _map_metric_df = _map_metric_df[_map_metric_df["room_group"].astype(str) == str(sel_room)].copy()

    _map_lookup_cols = [
        c for c in [
            "project_group_id", "project_group_name", "developer", "lat", "lng",
            "map_ready", "Q_base_project", "beta_project"
        ]
        if c in map_obj.columns
    ]
    _map_lookup = (
        map_obj[_map_lookup_cols]
        .dropna(subset=["project_group_id"])
        .drop_duplicates(subset=["project_group_id"])
    )

    _map_df = _map_metric_df.merge(
        _map_lookup,
        on="project_group_id",
        how="left",
        suffixes=("", "_map"),
    )
    _map_df = _map_df.dropna(subset=["lat", "lng"]).copy()
    _map_df["map_room_label"] = ROOM_LABELS.get(str(sel_room), str(sel_room))
    _map_df["map_metric_level"] = "выбранная комнатность"
else:
    _map_df = map_obj.dropna(subset=["lat", "lng"]).copy()
    if _eff_region:
        _map_df = _map_df[_map_df["macro_region"].astype(str) == _eff_region]
    if _eff_okrug:
        _map_df = _map_df[_map_df["okrug"].astype(str) == _eff_okrug]
    if _mkt_eff_class:
        _map_df = _map_df[_map_df["project_class"].astype(str) == _mkt_eff_class]
    _map_df["map_room_label"] = "все комнатности"
    _map_df["map_metric_level"] = "жилой комплекс"

if _map_df.empty:
    st.warning("Нет проектов с координатами для выбранных фильтров.")
else:
    def _sz(supply):
        if pd.isna(supply) or supply <= 0:
            return 8.0
        return float(np.clip(6 + np.log1p(float(supply) / 200) * 2, 8, 16))

    fig_map = go.Figure()

    _sel_pid = str(sel_proj_id) if sel_proj_id else "__none__"

    for cls, grp in _map_df.groupby("project_class", observed=True):
        _g = grp[grp["project_group_id"].astype(str) != _sel_pid]
        if _g.empty:
            continue

        _developer_series = (
            _g["developer"].fillna("-")
            if "developer" in _g.columns
            else pd.Series(["-"] * len(_g), index=_g.index)
        )
        _n_lots_series = (
            _g["n_lots"].apply(fmt_int)
            if "n_lots" in _g.columns
            else pd.Series(["-"] * len(_g), index=_g.index)
        )
        _map_ready_series = (
            _g["map_ready"]
            if "map_ready" in _g.columns
            else pd.Series([False] * len(_g), index=_g.index)
        )

        fig_map.add_trace(go.Scattermapbox(
            lat=_g["lat"].tolist(),
            lon=_g["lng"].tolist(),
            mode="markers",
            marker=dict(
                size=[_sz(v) for v in _g.get("supply_m2", pd.Series(dtype=float))],
                color=CLASS_COLOR.get(str(cls), "#999"),
                opacity=0.65,
            ),
            name=str(cls),
            showlegend=True,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Разработчик: %{customdata[1]}<br>"
                "Комнатность: %{customdata[2]}<br>"
                "Средневзвешенная цена предложения: %{customdata[3]}<br>"
                "Объём предложения: %{customdata[4]}<br>"
                "Количество лотов: %{customdata[5]}<br>"
                "Статус: %{customdata[6]}<br>"
                "Метрики точки: %{customdata[7]}<extra></extra>"
            ),
            customdata=list(zip(
                _g["project_group_name"].fillna("-"),
                _developer_series,
                _g["map_room_label"].fillna("-"),
                _g.get("price_w_avg", pd.Series(dtype=float)).apply(fmt_price),
                _g.get("supply_m2", pd.Series(dtype=float)).apply(fmt_m2),
                _n_lots_series,
                _map_ready_series.map(lambda x: "расчетный объект" if x else "рыночный объект"),
                _g["map_metric_level"].fillna("жилой комплекс"),
            )),
        ))

    if sel_proj_id:
        _sp = _map_df[_map_df["project_group_id"].astype(str) == _sel_pid]
        if not _sp.empty:
            r = _sp.iloc[0]
            _bp = r.get("beta_project")
            _bp_str = (
                f"{float(_bp):.3f}"
                if _bp is not None and pd.notna(_bp)
                else "нет проектной оценки"
            )
            _qbp = r.get("Q_base_project")
            _qbp_str = (
                fmt_m2(_qbp)
                if _qbp is not None and pd.notna(_qbp)
                else "нет проектного прогноза"
            )
            _calc_level_str = seg_level if seg_level else "-"
            _sel_lots = fmt_int(r.get("n_lots")) if "n_lots" in r.index else "-"
            _sel_room_label = r.get("map_room_label", "все комнатности")
            _sel_metric_level = r.get("map_metric_level", "жилой комплекс")

            fig_map.add_trace(go.Scattermapbox(
                lat=[r["lat"]],
                lon=[r["lng"]],
                mode="markers+text",
                marker=dict(size=28, color="#d7191c"),
                text=["★"],
                textfont=dict(size=16, color="white"),
                textposition="middle center",
                name=str(r.get("project_group_name", "Выбранный жилой комплекс")),
                showlegend=True,
                hovertemplate=(
                    f"<b>★ {r.get('project_group_name','-')}</b><br>"
                    f"Класс: {r.get('project_class','-')}<br>"
                    f"Комнатность: {_sel_room_label}<br>"
                    f"Средневзвешенная цена предложения: {fmt_price(r.get('price_w_avg'))}<br>"
                    f"Объём предложения: {fmt_m2(r.get('supply_m2'))}<br>"
                    f"Количество лотов: {_sel_lots}<br>"
                    f"Прогноз спроса проекта (Q_base): {_qbp_str}<br>"
                    f"Эластичность проекта OLS (β): {_bp_str}<br>"
                    f"KPI сверху рассчитаны на уровне: {_calc_level_str}<br>"
                    f"Метрики точки: {_sel_metric_level}"
                    "<extra></extra>"
                ),
            ))

    if sel_proj_id and not _map_df[_map_df["project_group_id"].astype(str) == _sel_pid].empty:
        _c = _map_df[_map_df["project_group_id"].astype(str) == _sel_pid].iloc[0]
        center, zoom = {"lat": float(_c["lat"]), "lon": float(_c["lng"])}, 11
    elif not _map_df.empty:
        center = {"lat": float(_map_df["lat"].mean()), "lon": float(_map_df["lng"].mean())}
        zoom = 9 if sel_region else 8
    else:
        center, zoom = {"lat": 55.75, "lon": 37.62}, 8

    fig_map.update_layout(
        mapbox=dict(style="open-street-map", center=center, zoom=zoom),
        height=580,
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(
            orientation="v",
            x=0.01,
            y=0.99,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(255,255,255,.84)",
            bordercolor="rgba(0,0,0,.10)",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    st.plotly_chart(fig_map, use_container_width=True, config={"scrollZoom": True})
