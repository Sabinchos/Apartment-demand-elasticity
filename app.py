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

PERIOD_OPTIONS = ["янв–мар 2025", "фев–апр 2025", "мар–май 2025"]
DEFAULT_PERIOD = "мар–май 2025"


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
            return sid, lvl, f"Нет данных для выбранной комнатности. Расчёт на уровне: **{lvl}**."

    if sel_proj_id:
        for _args in [
            (sel_region, sel_okrug, sel_class, None, sel_room),
            (sel_region, sel_okrug, sel_class, None, None),
        ]:
            sid, lvl = find_segment(*_args)
            if _has_dashboard_data(sid):
                return sid, lvl, f"Для проекта нет расчётных данных. Расчёт на уровне: **{lvl}**."

    if sel_class:
        for _args in [
            (sel_region, sel_okrug, None, None, None),
            (sel_region, None,      None, None, None),
        ]:
            sid, lvl = find_segment(*_args)
            if _has_dashboard_data(sid):
                return sid, lvl, (
                    f"Класс «{sel_class}» не найден в данном разрезе. "
                    f"Расчёт на уровне: **{lvl}**."
                )

    if sel_okrug:
        sid, lvl = find_segment(sel_region, None, None, None, None)
        if _has_dashboard_data(sid):
            return sid, lvl, (
                f"Данные по округу «{sel_okrug}» недоступны. "
                f"Расчёт на уровне: **{lvl}**."
            )

    if sel_region and (sel_okrug or sel_class or sel_proj_id):
        sid, lvl = find_segment(sel_region, None, None, None, None)
        if _has_dashboard_data(sid):
            return sid, lvl, f"Точный сегмент не найден. Расчёт на уровне: **{lvl}**."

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
    "Период анализа", PERIOD_OPTIONS,
    index=PERIOD_OPTIONS.index(DEFAULT_PERIOD), key="f_period",
)

scopes    = _scopes_all[_scopes_all["period_label"] == sel_period].copy()
scenarios = _scenarios_all[_scenarios_all["period_label"] == sel_period].copy()
map_obj   = _map_obj_all[_map_obj_all["period_label"] == sel_period].copy()
comp      = _comp_all[_comp_all["period_label"] == sel_period].copy()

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
rev_delta_pct = ((rev_sc / rev_base) - 1) * 100 if (rev_base and rev_base > 0 and rev_sc is not None) else None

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


st.title("Дашборд эластичности спроса на квартиры")

with st.expander("Как читать дашборд", expanded=False):
    st.markdown(
        "**Шаг 1.** Выберите **Период анализа** в боковой панели - данные рассчитаны "
        "для трёх скользящих 3-месячных окон (янв-мар, фев-апр, мар-май 2025).\n\n"
        "**Шаг 2.** Задайте фильтры по уровням: Регион → Округ → Класс → Жилой комплекс → "
        "Комнатность. Фильтры взаимозависимы - каждый последующий сужает список опций. "
        "Расчёт доступен для **любого уровня агрегации**, выбирать все уровни не обязательно.\n\n"
        "**Шаг 3.** Дашборд автоматически определит **рыночный разрез** (segment_level) "
        "и покажет метрики для него. Если индивидуальных данных нет - включится fallback "
        "на более широкий уровень с соответствующим предупреждением.\n\n"
        "**Шаг 4.** Передвиньте слайдер **Плановая цена** - появится сценарный расчёт.\n\n"
        "---\n"
        "| Метрика | Что означает |\n"
        "|---|---|\n"
        "| **Q_base** | Базовый прогноз спроса (м²/мес.) для выбранного разреза - "
        "среднее предсказание LightGBM за период |\n"
        "| **Сценарный спрос** | Прогноз спроса при выбранной плановой цене: "
        "Q = Q_base × (1 + ΔP)^β |\n"
        "| **P_base** | Средняя взвешенная цена предложения в сегменте за период |\n"
        "| **β (OLS)** | Коэффициент эластичности спроса по цене: при изменении цены "
        "на 1% спрос меняется на β% |\n"
        "| **DML** | Альтернативная оценка β методом двойного машинного обучения - "
        "robustness-check, не основная модель |\n"
        "| **Средневзвешенная цена рынка** | Средняя цена конкурентов, взвешенная "
        "по объёму предложения (м²) |\n"
        "| **Медиана рынка** | Срединная цена среди проектов в выбранном разрезе |\n"
        "| **Ценовой перцентиль** | Доля объектов на рынке дешевле плановой цены |\n"
        "| **Базовая выручка** | P_base × Q_base - ожидаемая выручка при текущей цене |\n"
        "| **Сценарная выручка** | Плановая цена × Сценарный спрос |\n\n"
        "> Спрос может снижаться при росте цены, но **выручка при этом может расти** - "
        "именно это соотношение является ключевым для ценовой стратегии девелопера."
    )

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

k1, k2, k3 = st.columns(3)
with k1:
    kpi_card("Базовый спрос сегмента", fmt_m2(q0))
with k2:
    _dc = "positive" if (dq_pct or 0) > 0.05 else ("negative" if (dq_pct or 0) < -0.05 else "neutral")
    _dq_label = f"{fmt_pct(dq_pct)} к базовому спросу" if dq_pct is not None else None
    kpi_card("Сценарный спрос", fmt_m2(q_sc), _dq_label, _dc)
with k3:
    _beta_str = f"{beta:.3f}" if beta is not None and pd.notna(beta) else "-"
    _src_lbl  = BETA_SOURCE_LABEL.get(beta_src or "", beta_src or "")[:28]
    kpi_card("Эластичность OLS (β)", _beta_str, _src_lbl if beta_src else None, "neutral")

st.markdown(_KPI_GAP, unsafe_allow_html=True)

k4, k5, k6 = st.columns(3)
with k4:
    _p_dc = "positive" if (price_delta_pct or 0) > 0.05 else ("negative" if (price_delta_pct or 0) < -0.05 else "neutral")
    _p_delta = f"{price_delta_pct:+.1f}% к средней цене сегмента" if my_price else None
    kpi_card("Плановая цена", fmt_price(my_price) if my_price else "-", _p_delta, _p_dc)
with k5:
    kpi_card("Средневзвешенная цена рынка", fmt_price(_mkt_price))
with k6:
    kpi_card("Медиана цены рынка", fmt_price(_mkt_median_price))

st.markdown(_KPI_GAP, unsafe_allow_html=True)

k7, k8, k9 = st.columns(3)
with k7:
    if _mkt_price and my_price and _mkt_price > 0:
        _prem = (my_price - _mkt_price) / _mkt_price * 100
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
    _pc = "negative" if (_prem or 0) > 5 else ("positive" if (_prem or 0) < -5 else "neutral")
    _pctl_label = f"ценовой перцентиль: {_pctl:.0f}%" if _pctl is not None else None
    kpi_card("Отклонение от рыночной цены", fmt_pct(_prem), _pctl_label, _pc)
with k8:
    kpi_card("Базовая выручка / мес.", fmt_mln(rev_base), "средняя цена сегмента × базовый спрос", "neutral")
with k9:
    _rdc = "positive" if (rev_delta_pct or 0) > 0.05 else ("negative" if (rev_delta_pct or 0) < -0.05 else "neutral")
    _rd_label = f"{fmt_pct(rev_delta_pct)} к базовой выручке" if rev_delta_pct is not None else None
    kpi_card("Сценарная выручка / мес.", fmt_mln(rev_sc), _rd_label, _rdc)

st.markdown(_KPI_GAP, unsafe_allow_html=True)

if q_sc is not None and dq_pct is not None and my_price is not None:
    _d_dir = "снижается" if dq_pct < 0 else "растёт"
    _interp = (
        f"При плановой цене **{fmt_price(my_price)}** прогнозный спрос {_d_dir} "
        f"на **{abs(dq_pct):.1f}%** - составит **{fmt_m2(q_sc)}**."
    )
    if rev_delta_pct is not None:
        _r_dir = "увеличивается" if rev_delta_pct > 0 else "снижается"
        _interp += f" Ожидаемая выручка при этом {_r_dir} на **{abs(rev_delta_pct):.1f}%** ({fmt_mln(rev_sc)})."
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
st.markdown("")

col_left, col_right = st.columns([0.56, 0.44], gap="large")

with col_left:
    st.markdown("### Спрос сегмента при изменении цены")
    st.markdown(
        '<div class="block-note">'
        'Кривая сценарного спроса Q = Q_base × (1 + ΔP)<sup>β</sup>.</div>',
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
        fig.add_trace(go.Scatter(
            x=sh * 100,
            y=[q0 * (1 + s) ** BETA_DML / 1000 for s in sh],
            mode="lines", name=f"Альтернативная оценка (DML, β={BETA_DML:.3f})",
            line=dict(color="#9e9e9e", width=1.6, dash="dash"),
        ))
        fig.add_vline(x=0, line_dash="dot", line_color="#aaa", line_width=1.2)
        if _mkt_price and p0 and p0 > 0:
            _mkt_delta = (_mkt_price - p0) / p0 * 100
            fig.add_vline(x=_mkt_delta, line_dash="dot",
                          line_color="#e8a838", line_width=1.5)
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="lines",
                name="Средневзвешенная цена рынка",
                line=dict(color="#e8a838", width=1.5, dash="dot"),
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
            height=400,
            margin=dict(l=20, r=20, t=10, b=20),
            legend=dict(x=0.98, y=0.98, xanchor="right", yanchor="top",
                        bgcolor="rgba(255,255,255,.86)",
                        bordercolor="rgba(0,0,0,.12)", borderwidth=1,
                        font=dict(size=10)),
        )
        st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.markdown("### Позиция плановой цены")
    _mkt_src = _mkt_stats.get("source", "рынок") if _mkt_stats else "рынок"
    st.markdown(
        '<div class="block-note">Плановая цена на фоне рыночного диапазона цен '
        'в выбранном разрезе.</div>',
        unsafe_allow_html=True,
    )
    if my_price is None or seg_row is None:
        st.info("Выберите фильтры в боковой панели.")
    else:
        _mn  = _mkt_stats.get("min")
        _mx  = _mkt_stats.get("max")
        _med = _mkt_stats.get("median")
        _mn  = float(_mn)  if _mn  is not None and pd.notna(_mn)  else None
        _mx  = float(_mx)  if _mx  is not None and pd.notna(_mx)  else None
        _med = float(_med) if _med is not None and pd.notna(_med) else None
        if _mn is not None and _mx is not None and _mx > _mn:
            fig_pos = go.Figure()
            fig_pos.add_trace(go.Bar(
                y=["Рынок"], x=[(_mx - _mn) / 1000], base=[_mn / 1000],
                orientation="h", marker_color="rgba(44,123,182,.18)",
                marker_line_width=0, showlegend=False, hoverinfo="skip",
            ))
            if _med is not None:
                fig_pos.add_trace(go.Scatter(
                    y=["Рынок"], x=[_med / 1000], mode="markers",
                    name=f"Медиана рынка ({_med/1000:.0f}k)",
                    marker=dict(size=16, color="#e8a838", symbol="line-ns",
                                line=dict(width=3, color="#e8a838")),
                ))
            if _mkt_price is not None:
                fig_pos.add_trace(go.Scatter(
                    y=["Рынок"], x=[_mkt_price / 1000], mode="markers",
                    name=f"Средневзвешенная ({_mkt_price/1000:.0f}k)",
                    marker=dict(size=16, color="#4393c3", symbol="line-ns",
                                line=dict(width=3, color="#4393c3")),
                ))
            fig_pos.add_trace(go.Scatter(
                y=["Рынок"], x=[my_price / 1000], mode="markers",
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
                xaxis=dict(range=[_mn/1000*0.92, _mx/1000*1.08]),
                height=170, margin=dict(l=10, r=10, t=5, b=58),
                legend=dict(orientation="h", x=0.5, xanchor="center",
                            y=-1.2, font=dict(size=10)),
                bargap=0.4, yaxis=dict(showticklabels=False),
            )
            st.plotly_chart(fig_pos, use_container_width=True)
        else:
            st.info("Недостаточно данных для построения графика цен.")

st.markdown("### Готовые сценарии")
st.markdown(
    '<div class="block-note">Прогноз спроса и выручки при стандартных ценовых шоках.</div>',
    unsafe_allow_html=True,
)
if seg_row is not None and seg_id:
    tbl = (
        scenarios[scenarios["segment_id"] == seg_id]
        [["shock_pct", "P_scenario", "Q_base_m2", "Q_scenario", "delta_q_pct"]]
        .copy()
    )
    if p0 is not None and p0 > 0:
        tbl["rev_base_mln"]  = (p0 * tbl["Q_base_m2"]) / 1_000_000
        tbl["rev_sc_mln"]    = (tbl["P_scenario"] * tbl["Q_scenario"]) / 1_000_000
        tbl["delta_rev_pct"] = (tbl["rev_sc_mln"] / tbl["rev_base_mln"] - 1) * 100
    tbl = tbl.rename(columns={
        "shock_pct":   "Δ цены, %",
        "P_scenario":  "P, руб./м²",
        "Q_base_m2":   "Q_base, м²",
        "Q_scenario":  "Q сцен., м²",
        "delta_q_pct": "Δ спроса, %",
    })
    tbl["Δ цены, %"]   = tbl["Δ цены, %"].apply(lambda x: f"{x:+.0f}%")
    tbl["Δ спроса, %"] = tbl["Δ спроса, %"].apply(lambda x: f"{x:+.1f}%")
    tbl["Q_base, м²"]  = tbl["Q_base, м²"].apply(lambda x: f"{x:,.0f}".replace(",", " "))
    tbl["Q сцен., м²"] = tbl["Q сцен., м²"].apply(lambda x: f"{x:,.0f}".replace(",", " "))
    tbl["P, руб./м²"]  = tbl["P, руб./м²"].apply(lambda x: f"{x:,.0f}".replace(",", " "))
    if "rev_base_mln" in tbl.columns:
        tbl["Выручка_base, млн"] = tbl["rev_base_mln"].apply(lambda x: f"{x:.1f}")
        tbl["Выручка_сцен, млн"] = tbl["rev_sc_mln"].apply(lambda x: f"{x:.1f}")
        tbl["Δ выручки, %"]      = tbl["delta_rev_pct"].apply(lambda x: f"{x:+.1f}%")
        show_cols = ["Δ цены, %", "P, руб./м²", "Q_base, м²", "Q сцен., м²",
                     "Δ спроса, %", "Выручка_base, млн", "Выручка_сцен, млн", "Δ выручки, %"]
    else:
        show_cols = ["Δ цены, %", "P, руб./м²", "Q_base, м²", "Q сцен., м²", "Δ спроса, %"]
    st.dataframe(tbl[show_cols], use_container_width=True, hide_index=True, height=420)
else:
    st.info("Сценарии появятся после выбора разреза.")

st.markdown("### Карта проектов")
st.markdown(
    '<div class="block-note">'
    'Красная точка - выбранный жилой комплекс, остальные - объекты рыночного окружения. '
    'На карте отображаются только проекты, присутствующие в очищенной базе предложений '
    'за выбранный период анализа.</div>',
    unsafe_allow_html=True,
)

_map_df = map_obj.dropna(subset=["lat", "lng"]).copy()
if sel_region: _map_df = _map_df[_map_df["macro_region"].astype(str) == sel_region]
if sel_okrug:  _map_df = _map_df[_map_df["okrug"].astype(str) == sel_okrug]
if sel_class:  _map_df = _map_df[_map_df["project_class"].astype(str) == sel_class]
if sel_room:
    _map_room_proj_ids = set(
        comp[comp["room_group"].astype(str) == str(sel_room)]["project_group_id"].dropna().astype(str).unique()
    )
    _map_df = _map_df[_map_df["project_group_id"].astype(str).isin(_map_room_proj_ids)]

if _map_df.empty:
    st.warning("Нет проектов с координатами для выбранных фильтров.")
else:
    def _sz(supply):
        if pd.isna(supply) or supply <= 0: return 8.0
        return float(np.clip(6 + np.log1p(supply / 200) * 2, 8, 16))

    fig_map = go.Figure()

    _sel_pid = str(sel_proj_id) if sel_proj_id else "__none__"
    for cls, grp in _map_df.groupby("project_class", observed=True):
        _g = grp[grp["project_group_id"].astype(str) != _sel_pid]
        if _g.empty: continue
        fig_map.add_trace(go.Scattermapbox(
            lat=_g["lat"].tolist(), lon=_g["lng"].tolist(),
            mode="markers",
            marker=dict(
                size=[_sz(v) for v in _g.get("supply_m2", pd.Series(dtype=float))],
                color=CLASS_COLOR.get(str(cls), "#999"), opacity=0.65,
            ),
            name=str(cls), showlegend=True,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Разработчик: %{customdata[1]}<br>"
                "Цена: %{customdata[2]}<br>"
                "Предложение: %{customdata[3]}<br>"
                "Статус: %{customdata[4]}<extra></extra>"
            ),
            customdata=list(zip(
                _g["project_group_name"].fillna("-"),
                _g.get("developer", pd.Series(["-"] * len(_g))).fillna("-"),
                _g.get("price_w_avg", pd.Series(dtype=float)).apply(fmt_price),
                _g.get("supply_m2", pd.Series(dtype=float)).apply(fmt_m2),
                _g.get("map_ready", pd.Series([False]*len(_g))).map(
                    lambda x: "расчётный объект" if x else "рыночный объект"
                ),
            )),
        ))

    if sel_proj_id:
        _sp = _map_df[_map_df["project_group_id"].astype(str) == _sel_pid]
        if not _sp.empty:
            r = _sp.iloc[0]
            _bp = r.get('beta_project')
            try:
                _bp_str = f"{float(_bp):.3f}"
            except (TypeError, ValueError):
                _bp_str = '-'
            fig_map.add_trace(go.Scattermapbox(
                lat=[r["lat"]], lon=[r["lng"]],
                mode="markers+text",
                marker=dict(size=28, color="#d7191c"),
                text=["★"], textfont=dict(size=16, color="white"),
                textposition="middle center",
                name=str(r.get("project_group_name", "Выбранный ЖК")),
                showlegend=True,
                hovertemplate=(
                    f"<b>★ {r.get('project_group_name','-')}</b><br>"
                    f"Класс: {r.get('project_class','-')}<br>"
                    f"Средняя цена в прайсе: {fmt_price(r.get('price_w_avg'))}<br>"
                    f"Q_base проекта: {fmt_m2(r.get('Q_base_project'))}<br>"
                    f"Эластичность OLS (β): {_bp_str}"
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
        height=580, margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(orientation="v", x=0.01, y=0.99,
                    xanchor="left", yanchor="top",
                    bgcolor="rgba(255,255,255,.84)",
                    bordercolor="rgba(0,0,0,.10)", borderwidth=1,
                    font=dict(size=11)),
    )
    st.plotly_chart(fig_map, use_container_width=True, config={"scrollZoom": True})

if sel_proj_id and comp_row is not None:
    with st.expander("Конкурентный анализ проекта", expanded=False):
        _proj_comp = comp[comp["project_group_id"].astype(str) == str(sel_proj_id)].copy()
        if sel_room:
            _proj_comp = _proj_comp[_proj_comp["room_group"].astype(str) == str(sel_room)]
        if not _proj_comp.empty:
            _proj_comp["Комнатность"] = _proj_comp["room_group"].astype(str).map(
                lambda x: ROOM_LABELS.get(x, x)
            )
            _show = _proj_comp.rename(columns={
                "price_w_avg":         "Цена ЖК, руб./м²",
                "market_price_w_avg":  "Цена рынка, руб./м²",
                "price_premium_pct":   "Премия, %",
                "price_percentile":    "Перцентиль, %",
                "n_competitors":       "Конкурентов",
                "comp_level":          "Уровень сравнения",
                "supply_m2":           "Предложение ЖК, м²",
            })[["Комнатность", "Цена ЖК, руб./м²", "Цена рынка, руб./м²",
                 "Премия, %", "Перцентиль, %", "Конкурентов", "Уровень сравнения"]]
            st.dataframe(_show, use_container_width=True, hide_index=True)

with st.expander("Расшифровка метрик и методология", expanded=False):
    st.markdown(
        "#### Метрики спроса и цены\n"
        "- **Q_base** - базовый прогноз спроса (м²/мес.) для выбранного разреза. "
        "Рассчитывается как среднее предсказание модели LightGBM за выбранный 3-месячный период.\n"
        "- **Q_сценарный** - прогноз спроса при плановой цене по формуле: "
        "Q = Q_base × (1 + ΔP)^β, где ΔP - относительное изменение цены.\n"
        "- **P_base** - средневзвешенная цена предложения в сегменте за период (вес = объём предложения в м²).\n"
        "- **Плановая цена** - цена, задаваемая пользователем через слайдер.\n\n"
        "#### Эластичность\n"
        "- **β (OLS)** - коэффициент ценовой эластичности спроса. При β = -2.0: рост цены "
        "на 1% → снижение спроса на ~2%. Оценён методом within-FE OLS по многоуровневой "
        "панели (31 уровень агрегации). Назначается по схеме: segment → level → global (fallback).\n"
        "- **β (DML)** - альтернативная оценка методом двойного машинного обучения "
        "(LightGBM nuisance + 5-fold cross-fitting). Оценка также отрицательная и статистически "
        "значимая (β ≈ -1.01, p<0.001), но по модулю слабее OLS. Используется как robustness-check: "
        "направление ценового эффекта устойчиво к методу оценки. Основной сценарий строится по OLS.\n\n"
        "#### Рыночные ориентиры\n"
        "- **Средневзвешенная цена рынка** - средняя цена конкурентов, взвешенная по объёму "
        "предложения (м²). Отражает реальный ценовой центр рынка с учётом масштаба проектов.\n"
        "- **Медиана рынка** - срединная цена среди проектов (50-й перцентиль). "
        "Устойчива к выбросам.\n"
        "- **Ценовой перцентиль** - доля объектов на рынке дешевле плановой цены. "
        "Перцентиль 80% означает, что плановая цена выше 80% конкурентов.\n\n"
        "#### Выручка\n"
        "- **Базовая выручка** = P_base × Q_base. Ожидаемая выручка при текущей рыночной цене.\n"
        "- **Сценарная выручка** = Плановая цена × Q_сценарный.\n"
        "- **Δ выручки** - изменение выручки относительно базовой. Спрос может снижаться, "
        "но выручка при этом расти - это ключевой инсайт для ценовой стратегии.\n\n"
        "#### Ограничения модели\n"
        "- Модель работает только на проектах из очищенной базы предложений. "
        "Отсутствие ЖК на карте означает отсутствие в базе за выбранный период.\n"
        "- Малые сегменты (Q_base < 10 м²) дают нестабильные прогнозы - отображается предупреждение.\n"
        "- Сценарии с изменением цены ≥ 20% выходят за пределы типичной краткосрочной динамики.\n"
        "- Оценки эластичности - условные ценовые реакции при контроле FE сегментов "
        "и ненценовых факторов спроса, не строгая причинная идентификация."
    )

st.caption(
    f"OLS β_global = {BETA_OLS:.4f} (p<0.001, multilevel within-FE, n=395k). "
    f"DML β = {BETA_DML:.4f} (p<0.001, 5-fold cross-fit, robustness check). "
    f"Q_base и конкурентная среда - период {sel_period}. "
    "beta_assigned: segment → level → global (fallback). "
    "ML: LightGBM прогнозирует спрос. OLS: интерпретируемая эластичность. DML: robustness-check."
)
