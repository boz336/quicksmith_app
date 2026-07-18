from __future__ import annotations

import html
import json
import math
from copy import deepcopy

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from smith_math import analyze_network, gamma_from_z, match_metrics, z_from_gamma


st.set_page_config(page_title="QuickSmith-Py RF Workspace", page_icon="📐", layout="wide")

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1900px;
        padding-top: 0.55rem;
        padding-bottom: 0.5rem;
        padding-left: 1.0rem;
        padding-right: 1.0rem;
    }
    h1 { margin-bottom: 0.0rem; font-size: 1.75rem; }
    h2, h3, h4 { margin-top: 0.25rem; margin-bottom: 0.35rem; }
    [data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.28);
        border-radius: 0.55rem;
        padding: 0.35rem 0.55rem;
        min-height: 76px;
    }
    [data-testid="stMetricLabel"] { font-size: 0.76rem; }
    [data-testid="stMetricValue"] { font-size: 1.05rem; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: rgba(128,128,128,0.30);
        border-radius: 0.65rem;
    }
    .network-svg-wrap {
        border: 1px solid rgba(128,128,128,0.28);
        border-radius: 0.65rem;
        padding: 0.25rem 0.30rem 0.05rem 0.30rem;
        margin-bottom: 0.35rem;
        background: rgba(128,128,128,0.035);
    }
    .element-heading {
        text-align: center;
        font-weight: 650;
        margin-bottom: -0.35rem;
        white-space: nowrap;
    }
    .element-value {
        text-align: center;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.87rem;
        margin-top: -0.2rem;
        margin-bottom: 0.05rem;
    }
    div[data-testid="stSlider"] { padding-top: 0rem; padding-bottom: 0rem; }
    div[data-testid="stNumberInput"] { margin-bottom: -0.2rem; }
    div[data-testid="stSelectbox"] { margin-bottom: -0.25rem; }
    .small-note { font-size: 0.77rem; opacity: 0.78; }
    </style>
    """,
    unsafe_allow_html=True,
)


ELEMENT_TYPES = [
    "Series L",
    "Series C",
    "Shunt L",
    "Shunt C",
    "Series R",
    "Shunt R",
    "Transmission Line",
    "Shunt Open Stub",
    "Shunt Short Stub",
]

DEFAULT_ELEMENTS = [
    {"type": "Series L", "value": 15.0, "z0": 50.0, "length_deg": 45.0},
    {"type": "Shunt C", "value": 3.0, "z0": 50.0, "length_deg": 45.0},
]

MAX_ELEMENTS = 4

R_VALUES = [round(float(v), 4) for v in np.logspace(-1, 4, 401)]
L_VALUES_NH = [round(float(v), 5) for v in np.logspace(-1, 4, 501)]
C_VALUES_PF = [round(float(v), 5) for v in np.logspace(-1, 5, 601)]
Z0_VALUES = [round(float(v), 2) for v in np.linspace(10.0, 200.0, 381)]
ANGLE_VALUES = [round(float(v), 2) for v in np.linspace(0.25, 179.75, 720)]


# -----------------------------------------------------------------------------
# Session-state helpers
# -----------------------------------------------------------------------------

def init_state() -> None:
    if "elements" not in st.session_state:
        # Stored in normal schematic order: source -> load.
        st.session_state.elements = deepcopy(DEFAULT_ELEMENTS)
    if "ui_version" not in st.session_state:
        st.session_state.ui_version = 0
    if "loaded_settings" not in st.session_state:
        st.session_state.loaded_settings = {}


def bump_ui() -> None:
    st.session_state.ui_version += 1


def default_value_for_type(element_type: str) -> float:
    if element_type.endswith("L"):
        return 10.0
    if element_type.endswith("C"):
        return 10.0
    if element_type.endswith("R"):
        return 50.0
    return 0.0


def options_for_type(element_type: str) -> tuple[list[float], str]:
    if element_type.endswith("L"):
        return L_VALUES_NH, "nH"
    if element_type.endswith("C"):
        return C_VALUES_PF, "pF"
    if element_type.endswith("R"):
        return R_VALUES, "Ω"
    raise ValueError(f"No scalar value options for {element_type}")


def nearest_index(options: list[float], target: float) -> int:
    return int(np.argmin(np.abs(np.asarray(options, dtype=float) - float(target))))


def change_element_type(index: int, key: str) -> None:
    new_type = str(st.session_state[key])
    element = st.session_state.elements[index]
    old_type = element["type"]
    element["type"] = new_type
    if old_type != new_type:
        if new_type in ("Transmission Line", "Shunt Open Stub", "Shunt Short Stub"):
            element["z0"] = float(element.get("z0", 50.0) or 50.0)
            element["length_deg"] = float(element.get("length_deg", 45.0) or 45.0)
        else:
            element["value"] = default_value_for_type(new_type)
        bump_ui()


def scalar_slider_changed(index: int, slider_key: str, number_key: str, options: list[float]) -> None:
    option_index = int(st.session_state[slider_key])
    value = float(options[option_index])
    st.session_state.elements[index]["value"] = value
    st.session_state[number_key] = value


def scalar_number_changed(index: int, slider_key: str, number_key: str, options: list[float]) -> None:
    value = max(float(st.session_state[number_key]), 1e-12)
    st.session_state.elements[index]["value"] = value
    st.session_state[slider_key] = nearest_index(options, value)


def step_scalar(index: int, slider_key: str, number_key: str, options: list[float], direction: int) -> None:
    current = int(st.session_state.get(slider_key, nearest_index(options, st.session_state.elements[index]["value"])))
    next_index = int(np.clip(current + direction, 0, len(options) - 1))
    value = float(options[next_index])
    st.session_state[slider_key] = next_index
    st.session_state[number_key] = value
    st.session_state.elements[index]["value"] = value


def line_slider_changed(index: int, field: str, slider_key: str, number_key: str, options: list[float]) -> None:
    option_index = int(st.session_state[slider_key])
    value = float(options[option_index])
    st.session_state.elements[index][field] = value
    st.session_state[number_key] = value


def line_number_changed(index: int, field: str, slider_key: str, number_key: str, options: list[float]) -> None:
    value = float(st.session_state[number_key])
    st.session_state.elements[index][field] = value
    st.session_state[slider_key] = nearest_index(options, value)


def add_element(element_type: str) -> None:
    if len(st.session_state.elements) >= MAX_ELEMENTS:
        return
    element = {"type": element_type, "value": default_value_for_type(element_type), "z0": 50.0, "length_deg": 45.0}
    st.session_state.elements.append(element)
    bump_ui()


def delete_element(index: int) -> None:
    del st.session_state.elements[index]
    bump_ui()


def move_element(index: int, direction: int) -> None:
    destination = index + direction
    if 0 <= destination < len(st.session_state.elements):
        elements = st.session_state.elements
        elements[index], elements[destination] = elements[destination], elements[index]
        bump_ui()


# -----------------------------------------------------------------------------
# Formatting and drawing helpers
# -----------------------------------------------------------------------------

def complex_text(value: complex, digits: int = 3) -> str:
    sign = "+" if value.imag >= 0 else "−"
    return f"{value.real:.{digits}f} {sign} j{abs(value.imag):.{digits}f}"


def format_element_value(element: dict) -> str:
    etype = element["type"]
    if etype.endswith("L"):
        return f"{float(element['value']):.5g} nH"
    if etype.endswith("C"):
        return f"{float(element['value']):.5g} pF"
    if etype.endswith("R"):
        return f"{float(element['value']):.5g} Ω"
    return f"{float(element['z0']):.5g} Ω / {float(element['length_deg']):.5g}°"


def svg_series_symbol(element_type: str, x: float, y: float) -> str:
    if element_type == "Series L":
        return (
            f'<line x1="{x-42}" y1="{y}" x2="{x-30}" y2="{y}" class="wire"/>'
            f'<path d="M {x-30} {y} '
            f'C {x-25} {y-18}, {x-15} {y-18}, {x-10} {y} '
            f'C {x-5} {y-18}, {x+5} {y-18}, {x+10} {y} '
            f'C {x+15} {y-18}, {x+25} {y-18}, {x+30} {y}" class="symbol"/>'
            f'<line x1="{x+30}" y1="{y}" x2="{x+42}" y2="{y}" class="wire"/>'
        )
    if element_type == "Series C":
        return (
            f'<line x1="{x-42}" y1="{y}" x2="{x-8}" y2="{y}" class="wire"/>'
            f'<line x1="{x-8}" y1="{y-22}" x2="{x-8}" y2="{y+22}" class="symbol"/>'
            f'<line x1="{x+8}" y1="{y-22}" x2="{x+8}" y2="{y+22}" class="symbol"/>'
            f'<line x1="{x+8}" y1="{y}" x2="{x+42}" y2="{y}" class="wire"/>'
        )
    if element_type == "Series R":
        points = [
            (x-42, y), (x-30, y), (x-24, y-14), (x-12, y+14),
            (x, y-14), (x+12, y+14), (x+24, y-14), (x+30, y), (x+42, y),
        ]
        pts = " ".join(f"{px},{py}" for px, py in points)
        return f'<polyline points="{pts}" class="symbol"/>'
    if element_type == "Transmission Line":
        return (
            f'<line x1="{x-42}" y1="{y}" x2="{x-31}" y2="{y}" class="wire"/>'
            f'<rect x="{x-31}" y="{y-16}" width="62" height="32" rx="3" class="tlbox"/>'
            f'<line x1="{x-24}" y1="{y-6}" x2="{x+24}" y2="{y-6}" class="symbol"/>'
            f'<line x1="{x-24}" y1="{y+6}" x2="{x+24}" y2="{y+6}" class="symbol"/>'
            f'<line x1="{x+31}" y1="{y}" x2="{x+42}" y2="{y}" class="wire"/>'
        )
    return f'<line x1="{x-42}" y1="{y}" x2="{x+42}" y2="{y}" class="wire"/>'


def svg_ground(x: float, y: float) -> str:
    return (
        f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y+8}" class="wire"/>'
        f'<line x1="{x-15}" y1="{y+8}" x2="{x+15}" y2="{y+8}" class="symbol"/>'
        f'<line x1="{x-10}" y1="{y+14}" x2="{x+10}" y2="{y+14}" class="symbol"/>'
        f'<line x1="{x-5}" y1="{y+20}" x2="{x+5}" y2="{y+20}" class="symbol"/>'
    )


def svg_shunt_symbol(element_type: str, x: float, y: float) -> str:
    parts = [f'<line x1="{x-52}" y1="{y}" x2="{x+52}" y2="{y}" class="wire"/>']
    branch_top = y

    if element_type == "Shunt L":
        parts.append(f'<line x1="{x}" y1="{branch_top}" x2="{x}" y2="{branch_top+12}" class="wire"/>')
        parts.append(
            f'<path d="M {x} {branch_top+12} '
            f'C {x-18} {branch_top+17}, {x-18} {branch_top+27}, {x} {branch_top+32} '
            f'C {x-18} {branch_top+37}, {x-18} {branch_top+47}, {x} {branch_top+52} '
            f'C {x-18} {branch_top+57}, {x-18} {branch_top+67}, {x} {branch_top+72}" class="symbol"/>'
        )
        parts.append(svg_ground(x, branch_top+72))

    elif element_type == "Shunt C":
        parts.append(f'<line x1="{x}" y1="{branch_top}" x2="{x}" y2="{branch_top+25}" class="wire"/>')
        parts.append(f'<line x1="{x-20}" y1="{branch_top+25}" x2="{x+20}" y2="{branch_top+25}" class="symbol"/>')
        parts.append(f'<line x1="{x-20}" y1="{branch_top+39}" x2="{x+20}" y2="{branch_top+39}" class="symbol"/>')
        parts.append(f'<line x1="{x}" y1="{branch_top+39}" x2="{x}" y2="{branch_top+55}" class="wire"/>')
        parts.append(svg_ground(x, branch_top+55))

    elif element_type == "Shunt R":
        pts = [
            (x, branch_top), (x, branch_top+14), (x-13, branch_top+20),
            (x+13, branch_top+30), (x-13, branch_top+40),
            (x+13, branch_top+50), (x, branch_top+56),
        ]
        parts.append(f'<polyline points="{" ".join(f"{px},{py}" for px, py in pts)}" class="symbol"/>')
        parts.append(svg_ground(x, branch_top+56))

    elif element_type == "Shunt Open Stub":
        parts.append(f'<line x1="{x}" y1="{branch_top}" x2="{x}" y2="{branch_top+65}" class="symbol"/>')
        parts.append(f'<line x1="{x-13}" y1="{branch_top+65}" x2="{x+13}" y2="{branch_top+65}" class="openend"/>')

    elif element_type == "Shunt Short Stub":
        parts.append(f'<line x1="{x}" y1="{branch_top}" x2="{x}" y2="{branch_top+60}" class="symbol"/>')
        parts.append(svg_ground(x, branch_top+60))

    return "".join(parts)


def network_svg(elements: list[dict], z_source: float, load_z: complex) -> str:
    count = max(len(elements), 1)
    stage_width = 170
    left_margin = 115
    right_margin = 120
    width = left_margin + count * stage_width + right_margin
    height = 205
    y = 72

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="190" role="img" aria-label="Matching network schematic">',
        """
        <style>
        .wire,.symbol { stroke: currentColor; stroke-width: 3; fill: none; stroke-linecap: round; stroke-linejoin: round; }
        .wire { stroke-width: 3.2; }
        .tlbox { stroke: currentColor; stroke-width: 2.4; fill: none; }
        .openend { stroke: currentColor; stroke-width: 3; }
        .node { fill: currentColor; }
        .label { fill: currentColor; font-family: ui-sans-serif, system-ui, sans-serif; font-size: 15px; font-weight: 650; }
        .value { fill: currentColor; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; }
        .terminal { fill: none; stroke: currentColor; stroke-width: 2.4; rx: 7; }
        </style>
        """,
    ]

    # Source block and first wire.
    parts.append(f'<rect x="12" y="39" width="82" height="66" class="terminal"/>')
    parts.append(f'<text x="53" y="63" text-anchor="middle" class="label">SOURCE</text>')
    parts.append(f'<text x="53" y="86" text-anchor="middle" class="value">{z_source:.5g} Ω</text>')
    parts.append(f'<line x1="94" y1="{y}" x2="{left_margin-52}" y2="{y}" class="wire"/>')

    if elements:
        for index, element in enumerate(elements):
            x = left_margin + index * stage_width
            etype = str(element["type"])
            if etype.startswith("Series") or etype == "Transmission Line":
                parts.append(svg_series_symbol(etype, x, y))
            else:
                parts.append(svg_shunt_symbol(etype, x, y))

            parts.append(f'<circle cx="{x}" cy="{y}" r="3.5" class="node"/>')
            parts.append(f'<text x="{x}" y="20" text-anchor="middle" class="label">E{index+1} · {html.escape(etype)}</text>')
            parts.append(f'<text x="{x}" y="42" text-anchor="middle" class="value">{html.escape(format_element_value(element))}</text>')

            if index < len(elements) - 1:
                parts.append(f'<line x1="{x+52}" y1="{y}" x2="{x+stage_width-52}" y2="{y}" class="wire"/>')

        last_x = left_margin + (len(elements)-1) * stage_width
        load_x = last_x + 62
    else:
        load_x = left_margin + 40
        parts.append(f'<line x1="{left_margin-52}" y1="{y}" x2="{load_x}" y2="{y}" class="wire"/>')

    parts.append(f'<line x1="{load_x}" y1="{y}" x2="{load_x+18}" y2="{y}" class="wire"/>')
    parts.append(f'<rect x="{load_x+18}" y="39" width="94" height="66" class="terminal"/>')
    parts.append(f'<text x="{load_x+65}" y="63" text-anchor="middle" class="label">LOAD</text>')
    load_value = complex_text(load_z, 2) + " Ω"
    parts.append(f'<text x="{load_x+65}" y="86" text-anchor="middle" class="value">{html.escape(load_value)}</text>')
    parts.append('</svg>')

    return '<div class="network-svg-wrap">' + "".join(parts) + '</div>'


# -----------------------------------------------------------------------------
# Smith chart
# -----------------------------------------------------------------------------

def smith_grid() -> list[go.Scatter]:
    traces: list[go.Scatter] = []
    reactance = np.linspace(-60.0, 60.0, 2200)

    for resistance in [0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        z = resistance + 1j * reactance
        gamma = (z - 1.0) / (z + 1.0)
        traces.append(go.Scatter(
            x=gamma.real,
            y=gamma.imag,
            mode="lines",
            line={"width": 1},
            opacity=0.38,
            hoverinfo="skip",
            showlegend=False,
        ))

    resistance = np.logspace(-4, 4, 2200)
    for reactance_value in [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        for sign in (1.0, -1.0):
            z = resistance + 1j * sign * reactance_value
            gamma = (z - 1.0) / (z + 1.0)
            traces.append(go.Scatter(
                x=gamma.real,
                y=gamma.imag,
                mode="lines",
                line={"width": 1},
                opacity=0.38,
                hoverinfo="skip",
                showlegend=False,
            ))

    angle = np.linspace(0.0, 2.0 * np.pi, 720)
    traces.append(go.Scatter(
        x=np.cos(angle), y=np.sin(angle), mode="lines",
        line={"width": 2}, hoverinfo="skip", showlegend=False,
    ))
    traces.append(go.Scatter(
        x=[-1.0, 1.0], y=[0.0, 0.0], mode="lines",
        line={"width": 1}, opacity=0.45, hoverinfo="skip", showlegend=False,
    ))
    return traces


def smith_figure(
    path_z: list[complex],
    path_labels: list[str],
    reference_ohm: float,
    sweep_gamma: np.ndarray | None,
    sweep_frequencies_hz: np.ndarray | None,
) -> go.Figure:
    fig = go.Figure()
    for trace in smith_grid():
        fig.add_trace(trace)

    path_gamma = np.asarray([gamma_from_z(z, reference_ohm) for z in path_z], dtype=np.complex128)
    custom = np.asarray([
        [z.real, z.imag, abs(gamma), np.degrees(np.angle(gamma))]
        for z, gamma in zip(path_z, path_gamma)
    ])

    fig.add_trace(go.Scatter(
        x=path_gamma.real,
        y=path_gamma.imag,
        mode="lines+markers+text",
        text=path_labels,
        textposition="top center",
        marker={"size": 9},
        line={"width": 3},
        name="Match path",
        customdata=custom,
        hovertemplate=(
            "%{text}<br>Z = %{customdata[0]:.4f} + j%{customdata[1]:.4f} Ω<br>"
            "|Γ| = %{customdata[2]:.5f}<br>∠Γ = %{customdata[3]:.2f}°<extra></extra>"
        ),
    ))

    if sweep_gamma is not None and sweep_frequencies_hz is not None:
        sweep_custom = np.column_stack((
            sweep_frequencies_hz / 1e6,
            np.abs(sweep_gamma),
            np.degrees(np.angle(sweep_gamma)),
        ))
        fig.add_trace(go.Scatter(
            x=sweep_gamma.real,
            y=sweep_gamma.imag,
            mode="lines",
            line={"width": 2.5},
            name="Frequency sweep",
            customdata=sweep_custom,
            hovertemplate=(
                "f = %{customdata[0]:.6f} MHz<br>|Γ| = %{customdata[1]:.5f}<br>"
                "∠Γ = %{customdata[2]:.2f}°<extra></extra>"
            ),
        ))

    fig.add_trace(go.Scatter(
        x=[0.0], y=[0.0], mode="markers",
        marker={"size": 11, "symbol": "x"}, name="50 Ω match",
        hovertemplate="Γ = 0<extra></extra>",
    ))

    fig.update_layout(
        height=600,
        margin={"l": 15, "r": 15, "t": 12, "b": 12},
        legend={"orientation": "h", "x": 0.02, "y": 1.02},
        hovermode="closest",
        dragmode="pan",
        xaxis={
            "range": [-1.075, 1.075],
            "scaleanchor": "y",
            "scaleratio": 1,
            "showgrid": False,
            "zeroline": False,
            "showticklabels": False,
            "title": None,
        },
        yaxis={
            "range": [-1.075, 1.075],
            "showgrid": False,
            "zeroline": False,
            "showticklabels": False,
            "title": None,
        },
    )
    return fig


def sweep_figure(frequencies_hz: np.ndarray, gamma: np.ndarray) -> go.Figure:
    magnitude = np.abs(gamma)
    return_loss_db = -20.0 * np.log10(np.maximum(magnitude, 1e-15))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frequencies_hz / 1e6,
        y=return_loss_db,
        mode="lines",
        name="Return loss",
    ))
    fig.update_layout(
        height=280,
        margin={"l": 45, "r": 20, "t": 20, "b": 40},
        xaxis={"title": "Frequency (MHz)"},
        yaxis={"title": "Return loss (dB)"},
        showlegend=False,
    )
    return fig


# -----------------------------------------------------------------------------
# Main application
# -----------------------------------------------------------------------------

init_state()
version = int(st.session_state.ui_version)
loaded = st.session_state.loaded_settings

st.markdown("# QuickSmith-Py · RF Workspace")
st.caption("Tune the graphical network and watch the Smith-chart path update beside it.")

# Compact global controls remain above the work area so they never displace the chart.
global_cols = st.columns([1.05, 0.95, 1.0, 1.0, 0.9, 0.9])
with global_cols[0]:
    frequency_mhz = st.number_input(
        "Design frequency (MHz)",
        min_value=0.001,
        max_value=100_000.0,
        value=float(loaded.get("frequency_mhz", 433.0)),
        step=1.0,
        key=f"frequency_{version}",
    )
with global_cols[1]:
    reference_ohm = st.number_input(
        "System Z₀ (Ω)",
        min_value=0.1,
        max_value=1000.0,
        value=float(loaded.get("reference_ohm", 50.0)),
        step=1.0,
        key=f"reference_{version}",
    )
with global_cols[2]:
    load_r = st.number_input(
        "Load R (Ω)",
        min_value=0.0,
        max_value=1e9,
        value=float(loaded.get("load_r", 20.0)),
        step=1.0,
        key=f"load_r_{version}",
    )
with global_cols[3]:
    load_x = st.number_input(
        "Load X (Ω)",
        min_value=-1e9,
        max_value=1e9,
        value=float(loaded.get("load_x", -30.0)),
        step=1.0,
        key=f"load_x_{version}",
    )
with global_cols[4]:
    sweep_enabled = st.toggle("Smith sweep", value=True, key=f"sweep_on_{version}")
with global_cols[5]:
    if st.button("Reset example", use_container_width=True):
        st.session_state.elements = deepcopy(DEFAULT_ELEMENTS)
        st.session_state.loaded_settings = {}
        bump_ui()
        st.rerun()

st.session_state.loaded_settings = {}
load_z = complex(load_r, load_x)
frequency_hz = frequency_mhz * 1e6

# Network is stored source -> load. Calculation walks load -> source, so reverse it.
calculation_elements = list(reversed(st.session_state.elements))
input_z, path_z = analyze_network(
    load_z=load_z,
    elements=calculation_elements,
    frequency_hz=frequency_hz,
    design_frequency_hz=frequency_hz,
)
metrics = match_metrics(input_z, reference_ohm)

# Smith path labels correspond to the elements crossed from load back toward source.
path_labels = ["Load"] + [f"E{i}" for i in range(len(st.session_state.elements), 0, -1)]

# Sweep settings live in the sidebar so the main workspace stays uncluttered.
with st.sidebar:
    st.header("Sweep and file")
    default_span = max(1.0, frequency_mhz * 0.20)
    sweep_start_mhz = st.number_input(
        "Sweep start (MHz)",
        min_value=0.001,
        max_value=100_000.0,
        value=float(loaded.get("sweep_start_mhz", max(0.001, frequency_mhz - default_span / 2.0))),
        step=1.0,
        key=f"sweep_start_{version}",
    )
    sweep_stop_mhz = st.number_input(
        "Sweep stop (MHz)",
        min_value=0.001,
        max_value=100_000.0,
        value=float(loaded.get("sweep_stop_mhz", frequency_mhz + default_span / 2.0)),
        step=1.0,
        key=f"sweep_stop_{version}",
    )
    sweep_points = st.select_slider(
        "Sweep points",
        options=[101, 201, 401, 801, 1601],
        value=int(loaded.get("sweep_points", 401)) if int(loaded.get("sweep_points", 401)) in [101, 201, 401, 801, 1601] else 401,
        key=f"sweep_points_{version}",
    )
    show_sweep_plot = st.checkbox("Show return-loss plot below", value=False, key=f"show_sweep_plot_{version}")

    design_data = {
        "format": "QuickSmith-Py-RF-Workspace",
        "version": 2,
        "design_frequency_mhz": frequency_mhz,
        "reference_impedance_ohm": reference_ohm,
        "load": {"r_ohm": load_r, "x_ohm": load_x},
        "elements_source_to_load": st.session_state.elements,
        "sweep": {"start_mhz": sweep_start_mhz, "stop_mhz": sweep_stop_mhz, "points": sweep_points},
    }
    st.download_button(
        "Download design JSON",
        data=json.dumps(design_data, indent=2),
        file_name="quicksmith_rf_design.json",
        mime="application/json",
        use_container_width=True,
    )

    uploaded = st.file_uploader("Load design JSON", type=["json"], key=f"upload_{version}")
    if uploaded is not None and st.button("Apply uploaded design", use_container_width=True):
        try:
            data = json.load(uploaded)
            elements = data.get("elements_source_to_load", data.get("elements", []))
            if not isinstance(elements, list):
                raise ValueError("Invalid element list")
            st.session_state.elements = elements[:MAX_ELEMENTS]
            load_data = data.get("load", {})
            sweep_data = data.get("sweep", {})
            st.session_state.loaded_settings = {
                "frequency_mhz": float(data.get("design_frequency_mhz", frequency_mhz)),
                "reference_ohm": float(data.get("reference_impedance_ohm", reference_ohm)),
                "load_r": float(load_data.get("r_ohm", load_r)),
                "load_x": float(load_data.get("x_ohm", load_x)),
                "sweep_start_mhz": float(sweep_data.get("start_mhz", sweep_start_mhz)),
                "sweep_stop_mhz": float(sweep_data.get("stop_mhz", sweep_stop_mhz)),
                "sweep_points": int(sweep_data.get("points", sweep_points)),
            }
            bump_ui()
            st.rerun()
        except Exception as exc:
            st.error(f"Unable to load design: {exc}")

    with st.expander("Model notes"):
        st.caption(
            "Ideal elements; frequency-independent load; transmission-line electrical length "
            "scales linearly with frequency. Network is displayed source-to-load and solved load-to-source."
        )

sweep_frequencies_hz: np.ndarray | None = None
sweep_gamma: np.ndarray | None = None
if sweep_enabled and sweep_stop_mhz > sweep_start_mhz:
    sweep_frequencies_hz = np.linspace(sweep_start_mhz * 1e6, sweep_stop_mhz * 1e6, int(sweep_points))
    sweep_z = np.empty(sweep_frequencies_hz.size, dtype=np.complex128)
    for sweep_index, sweep_frequency_hz in enumerate(sweep_frequencies_hz):
        sweep_z[sweep_index], _ = analyze_network(
            load_z=load_z,
            elements=calculation_elements,
            frequency_hz=float(sweep_frequency_hz),
            design_frequency_hz=frequency_hz,
        )
    sweep_gamma = np.asarray([gamma_from_z(z, reference_ohm) for z in sweep_z], dtype=np.complex128)

left_col, right_col = st.columns([1.08, 1.22], gap="medium")

with left_col:
    with st.container(border=True):
        header_cols = st.columns([1.6, 1, 1, 1, 0.7])
        with header_cols[0]:
            st.markdown("#### Matching network")
            st.caption("SOURCE → LOAD · controls align with E1…E4")
        with header_cols[1]:
            st.button("+ Series L", on_click=add_element, args=("Series L",), disabled=len(st.session_state.elements) >= MAX_ELEMENTS, use_container_width=True)
        with header_cols[2]:
            st.button("+ Series C", on_click=add_element, args=("Series C",), disabled=len(st.session_state.elements) >= MAX_ELEMENTS, use_container_width=True)
        with header_cols[3]:
            st.button("+ Shunt C", on_click=add_element, args=("Shunt C",), disabled=len(st.session_state.elements) >= MAX_ELEMENTS, use_container_width=True)
        with header_cols[4]:
            if st.button("Clear", use_container_width=True):
                st.session_state.elements = []
                bump_ui()
                st.rerun()

        st.markdown(network_svg(st.session_state.elements, reference_ohm, load_z), unsafe_allow_html=True)

        if not st.session_state.elements:
            st.info("Add a series or shunt element. The Smith chart remains visible while you build the network.")
        else:
            editor_columns = st.columns(len(st.session_state.elements), gap="small")
            for index, (column, element) in enumerate(zip(editor_columns, st.session_state.elements)):
                with column:
                    with st.container(border=True):
                        type_key = f"etype_{version}_{index}"
                        st.selectbox(
                            f"E{index+1} type",
                            ELEMENT_TYPES,
                            index=ELEMENT_TYPES.index(element["type"]),
                            key=type_key,
                            on_change=change_element_type,
                            args=(index, type_key),
                            label_visibility="collapsed",
                        )

                        etype = str(st.session_state.elements[index]["type"])
                        st.markdown(f'<div class="element-heading">E{index+1}</div>', unsafe_allow_html=True)
                        st.markdown(
                            f'<div class="element-value">{html.escape(format_element_value(st.session_state.elements[index]))}</div>',
                            unsafe_allow_html=True,
                        )

                        if etype in ("Transmission Line", "Shunt Open Stub", "Shunt Short Stub"):
                            z0_slider_key = f"z0_slider_{version}_{index}"
                            z0_number_key = f"z0_number_{version}_{index}"
                            z0_index = nearest_index(Z0_VALUES, float(element.get("z0", 50.0)))
                            if z0_slider_key not in st.session_state:
                                st.session_state[z0_slider_key] = z0_index
                            if z0_number_key not in st.session_state:
                                st.session_state[z0_number_key] = float(element.get("z0", 50.0))

                            st.caption("Line Z₀ (Ω)")
                            st.slider(
                                "Line impedance index",
                                min_value=0,
                                max_value=len(Z0_VALUES)-1,
                                key=z0_slider_key,
                                on_change=line_slider_changed,
                                args=(index, "z0", z0_slider_key, z0_number_key, Z0_VALUES),
                                label_visibility="collapsed",
                            )
                            st.number_input(
                                "Exact line Z0",
                                min_value=0.1,
                                max_value=1000.0,
                                step=1.0,
                                key=z0_number_key,
                                on_change=line_number_changed,
                                args=(index, "z0", z0_slider_key, z0_number_key, Z0_VALUES),
                                label_visibility="collapsed",
                            )

                            angle_slider_key = f"angle_slider_{version}_{index}"
                            angle_number_key = f"angle_number_{version}_{index}"
                            angle_index = nearest_index(ANGLE_VALUES, float(element.get("length_deg", 45.0)))
                            if angle_slider_key not in st.session_state:
                                st.session_state[angle_slider_key] = angle_index
                            if angle_number_key not in st.session_state:
                                st.session_state[angle_number_key] = float(element.get("length_deg", 45.0))

                            st.caption("Electrical length (°)")
                            st.slider(
                                "Electrical length index",
                                min_value=0,
                                max_value=len(ANGLE_VALUES)-1,
                                key=angle_slider_key,
                                on_change=line_slider_changed,
                                args=(index, "length_deg", angle_slider_key, angle_number_key, ANGLE_VALUES),
                                label_visibility="collapsed",
                            )
                            st.number_input(
                                "Exact electrical length",
                                min_value=0.01,
                                max_value=3600.0,
                                step=0.25,
                                key=angle_number_key,
                                on_change=line_number_changed,
                                args=(index, "length_deg", angle_slider_key, angle_number_key, ANGLE_VALUES),
                                label_visibility="collapsed",
                            )
                        else:
                            options, unit = options_for_type(etype)
                            slider_key = f"scalar_slider_{version}_{index}_{etype.replace(' ', '_')}"
                            number_key = f"scalar_number_{version}_{index}_{etype.replace(' ', '_')}"
                            current_value = float(element.get("value", default_value_for_type(etype)))
                            current_index = nearest_index(options, current_value)
                            if slider_key not in st.session_state:
                                st.session_state[slider_key] = current_index
                            if number_key not in st.session_state:
                                st.session_state[number_key] = current_value

                            step_cols = st.columns([0.72, 1.6, 0.72])
                            with step_cols[0]:
                                st.button(
                                    "−",
                                    key=f"minus_{version}_{index}",
                                    on_click=step_scalar,
                                    args=(index, slider_key, number_key, options, -1),
                                    use_container_width=True,
                                )
                            with step_cols[1]:
                                st.number_input(
                                    f"Exact {unit}",
                                    min_value=1e-12,
                                    max_value=1e12,
                                    step=max(current_value * 0.01, 0.001),
                                    key=number_key,
                                    on_change=scalar_number_changed,
                                    args=(index, slider_key, number_key, options),
                                    label_visibility="collapsed",
                                )
                            with step_cols[2]:
                                st.button(
                                    "+",
                                    key=f"plus_{version}_{index}",
                                    on_click=step_scalar,
                                    args=(index, slider_key, number_key, options, 1),
                                    use_container_width=True,
                                )

                            st.slider(
                                f"Tune E{index+1}",
                                min_value=0,
                                max_value=len(options)-1,
                                key=slider_key,
                                on_change=scalar_slider_changed,
                                args=(index, slider_key, number_key, options),
                                label_visibility="collapsed",
                            )
                            st.caption(f"Log tune · {unit}")

                        move_cols = st.columns(3)
                        with move_cols[0]:
                            st.button(
                                "←",
                                key=f"left_{version}_{index}",
                                on_click=move_element,
                                args=(index, -1),
                                disabled=index == 0,
                                use_container_width=True,
                            )
                        with move_cols[1]:
                            st.button(
                                "✕",
                                key=f"delete_{version}_{index}",
                                on_click=delete_element,
                                args=(index,),
                                use_container_width=True,
                            )
                        with move_cols[2]:
                            st.button(
                                "→",
                                key=f"right_{version}_{index}",
                                on_click=move_element,
                                args=(index, 1),
                                disabled=index == len(st.session_state.elements)-1,
                                use_container_width=True,
                            )

with right_col:
    metric_cols = st.columns(4)
    with metric_cols[0]:
        st.metric("Input Z", complex_text(input_z, 2) + " Ω")
    with metric_cols[1]:
        vswr = float(metrics["vswr"])
        st.metric("VSWR", f"{vswr:.3f}" if math.isfinite(vswr) else "∞")
    with metric_cols[2]:
        st.metric("Return loss", f"{float(metrics['return_loss_db']):.2f} dB")
    with metric_cols[3]:
        st.metric("|Γ|", f"{float(metrics['gamma_magnitude']):.5f}")

    with st.container(border=True):
        st.plotly_chart(
            smith_figure(path_z, path_labels, reference_ohm, sweep_gamma, sweep_frequencies_hz),
            use_container_width=True,
            config={"scrollZoom": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
            key=f"smith_{version}",
        )

if show_sweep_plot and sweep_gamma is not None and sweep_frequencies_hz is not None:
    st.plotly_chart(
        sweep_figure(sweep_frequencies_hz, sweep_gamma),
        use_container_width=True,
        config={"displaylogo": False},
        key=f"sweep_plot_{version}",
    )
