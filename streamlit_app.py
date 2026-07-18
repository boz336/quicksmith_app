from __future__ import annotations

import json
import math
from copy import deepcopy

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from smith_math import analyze_network, gamma_from_z, match_metrics, z_from_gamma


st.set_page_config(page_title="QuickSmith-Py", page_icon="📐", layout="wide")

ELEMENT_TYPES = [
    "Series R", "Series L", "Series C",
    "Shunt R", "Shunt L", "Shunt C",
    "Transmission Line", "Shunt Open Stub", "Shunt Short Stub",
]

DEFAULT_ELEMENTS = [
    {"type": "Series L", "value": 15.0, "z0": 50.0, "length_deg": 45.0},
    {"type": "Shunt C", "value": 3.0, "z0": 50.0, "length_deg": 45.0},
]

R_VALUES = [round(float(v), 3) for v in np.unique(np.concatenate((
    np.arange(0.0, 10.0, 0.1),
    np.arange(10.0, 100.0, 1.0),
    np.arange(100.0, 1001.0, 10.0),
)))]
L_VALUES_NH = [round(float(v), 4) for v in np.logspace(-1, 4, 401)]
C_VALUES_PF = [round(float(v), 4) for v in np.logspace(-1, 5, 481)]
Z0_VALUES = [float(v) for v in np.arange(10.0, 201.0, 1.0)]
ANGLE_VALUES = [round(float(v), 1) for v in np.arange(0.1, 180.1, 0.5)]


def init_state() -> None:
    if "elements" not in st.session_state:
        st.session_state.elements = deepcopy(DEFAULT_ELEMENTS)
    if "widget_version" not in st.session_state:
        st.session_state.widget_version = 0
    if "loaded_settings" not in st.session_state:
        st.session_state.loaded_settings = {}


def closest(options: list[float], target: float) -> float:
    return min(options, key=lambda value: abs(value - target))


def complex_text(value: complex, digits: int = 3) -> str:
    sign = "+" if value.imag >= 0 else "−"
    return f"{value.real:.{digits}f} {sign} j{abs(value.imag):.{digits}f}"


def element_description(element: dict) -> str:
    etype = element["type"]
    if etype.endswith("R"):
        return f"{etype}: {element['value']:.5g} Ω"
    if etype.endswith("L"):
        return f"{etype}: {element['value']:.5g} nH"
    if etype.endswith("C"):
        return f"{etype}: {element['value']:.5g} pF"
    return f"{etype}: Z₀={element['z0']:.5g} Ω, θ={element['length_deg']:.5g}°"


def smith_grid() -> list[go.Scatter]:
    traces: list[go.Scatter] = []
    reactance = np.linspace(-60.0, 60.0, 2200)
    for resistance in [0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        z = resistance + 1j * reactance
        gamma = (z - 1.0) / (z + 1.0)
        traces.append(go.Scatter(
            x=gamma.real, y=gamma.imag, mode="lines",
            line={"width": 1}, opacity=0.4,
            hoverinfo="skip", showlegend=False,
        ))

    resistance = np.logspace(-4, 4, 2200)
    for reactance_value in [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        for sign in (1.0, -1.0):
            z = resistance + 1j * sign * reactance_value
            gamma = (z - 1.0) / (z + 1.0)
            traces.append(go.Scatter(
                x=gamma.real, y=gamma.imag, mode="lines",
                line={"width": 1}, opacity=0.4,
                hoverinfo="skip", showlegend=False,
            ))

    angle = np.linspace(0.0, 2.0 * np.pi, 720)
    traces.append(go.Scatter(
        x=np.cos(angle), y=np.sin(angle), mode="lines",
        line={"width": 2}, hoverinfo="skip", showlegend=False,
    ))
    traces.append(go.Scatter(
        x=[-1.0, 1.0], y=[0.0, 0.0], mode="lines",
        line={"width": 1}, opacity=0.5,
        hoverinfo="skip", showlegend=False,
    ))
    return traces


def smith_figure(
    path_z: list[complex],
    reference_ohm: float,
    sweep_gamma: np.ndarray | None,
    sweep_frequencies_hz: np.ndarray | None,
) -> go.Figure:
    fig = go.Figure()
    for trace in smith_grid():
        fig.add_trace(trace)

    path_gamma = np.array([gamma_from_z(z, reference_ohm) for z in path_z])
    labels = ["Load"] + [f"After E{i}" for i in range(1, len(path_z))]
    custom = np.array([
        [z.real, z.imag, abs(gamma), np.degrees(np.angle(gamma))]
        for z, gamma in zip(path_z, path_gamma)
    ])
    fig.add_trace(go.Scatter(
        x=path_gamma.real, y=path_gamma.imag,
        mode="lines+markers+text", text=labels, textposition="top center",
        marker={"size": 9}, line={"width": 3}, name="Matching path",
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
            x=sweep_gamma.real, y=sweep_gamma.imag, mode="lines",
            line={"width": 3}, name="Frequency sweep",
            customdata=sweep_custom,
            hovertemplate=(
                "f = %{customdata[0]:.6f} MHz<br>|Γ| = %{customdata[1]:.5f}<br>"
                "∠Γ = %{customdata[2]:.2f}°<extra></extra>"
            ),
        ))

    fig.add_trace(go.Scatter(
        x=[0.0], y=[0.0], mode="markers",
        marker={"size": 12, "symbol": "x"}, name="Perfect match",
        hovertemplate="Γ = 0<extra></extra>",
    ))
    fig.update_layout(
        title="Smith chart",
        height=720,
        margin={"l": 25, "r": 25, "t": 55, "b": 25},
        legend={"orientation": "h"}, hovermode="closest", dragmode="pan",
        xaxis={
            "title": "Re{Γ}", "range": [-1.08, 1.08],
            "scaleanchor": "y", "scaleratio": 1,
            "showgrid": False, "zeroline": False,
        },
        yaxis={
            "title": "Im{Γ}", "range": [-1.08, 1.08],
            "showgrid": False, "zeroline": False,
        },
    )
    return fig


def sweep_figure(frequencies_hz: np.ndarray, gamma: np.ndarray) -> go.Figure:
    magnitude = np.abs(gamma)
    return_loss_db = -20.0 * np.log10(np.maximum(magnitude, 1e-15))
    vswr = np.where(
        magnitude < 1.0,
        (1.0 + magnitude) / np.maximum(1.0 - magnitude, 1e-15),
        np.inf,
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frequencies_hz / 1e6, y=return_loss_db,
        mode="lines", name="Return loss", yaxis="y",
    ))
    fig.add_trace(go.Scatter(
        x=frequencies_hz / 1e6, y=np.minimum(vswr, 25.0),
        mode="lines", name="VSWR (clipped at 25)", yaxis="y2",
    ))
    fig.update_layout(
        title="Match versus frequency", height=430,
        margin={"l": 45, "r": 55, "t": 55, "b": 40},
        legend={"orientation": "h"},
        xaxis={"title": "Frequency (MHz)"},
        yaxis={"title": "Return loss (dB)"},
        yaxis2={"title": "VSWR", "overlaying": "y", "side": "right", "range": [1, 25]},
    )
    return fig


def config_json(
    load_mode: str,
    load_r: float,
    load_x: float,
    gamma_magnitude: float,
    gamma_angle_deg: float,
    frequency_mhz: float,
    reference_ohm: float,
    elements: list[dict],
    sweep_start_mhz: float,
    sweep_stop_mhz: float,
    sweep_points: int,
) -> str:
    data = {
        "format": "QuickSmith-Py",
        "version": 1,
        "design_frequency_mhz": frequency_mhz,
        "reference_impedance_ohm": reference_ohm,
        "load": {
            "mode": load_mode,
            "r_ohm": load_r,
            "x_ohm": load_x,
            "gamma_magnitude": gamma_magnitude,
            "gamma_angle_deg": gamma_angle_deg,
        },
        "elements": elements,
        "sweep": {
            "start_mhz": sweep_start_mhz,
            "stop_mhz": sweep_stop_mhz,
            "points": sweep_points,
        },
    }
    return json.dumps(data, indent=2)


init_state()
version = st.session_state.widget_version
loaded = st.session_state.loaded_settings

st.title("QuickSmith-Py")
st.caption("Interactive RF matching-network exploration with a live Smith chart.")

with st.sidebar:
    st.header("Design conditions")
    frequency_mhz = st.number_input(
        "Design frequency (MHz)", 0.001, 100_000.0,
        float(loaded.get("frequency_mhz", 433.0)), step=1.0,
        key=f"frequency_{version}",
    )
    reference_ohm = st.number_input(
        "Reference impedance Z₀ (Ω)", 0.1, 1000.0,
        float(loaded.get("reference_ohm", 50.0)), step=1.0,
        key=f"reference_{version}",
    )

    st.header("Load")
    load_mode_options = ["R + jX", "Reflection coefficient"]
    loaded_mode = loaded.get("load_mode", "R + jX")
    load_mode = st.radio(
        "Load entry mode", load_mode_options,
        index=load_mode_options.index(loaded_mode) if loaded_mode in load_mode_options else 0,
        key=f"load_mode_{version}",
    )

    if load_mode == "R + jX":
        load_r = st.number_input(
            "Load resistance R (Ω)", 0.0, 1e9,
            float(loaded.get("load_r", 20.0)), step=1.0,
            key=f"load_r_{version}",
        )
        load_x = st.number_input(
            "Load reactance X (Ω)", -1e9, 1e9,
            float(loaded.get("load_x", -30.0)), step=1.0,
            key=f"load_x_{version}",
        )
        load_z = complex(load_r, load_x)
        load_gamma = gamma_from_z(load_z, reference_ohm)
        gamma_magnitude = float(abs(load_gamma))
        gamma_angle_deg = float(np.degrees(np.angle(load_gamma)))
    else:
        gamma_magnitude = st.slider(
            "|Γ|", 0.0, 0.9999,
            float(loaded.get("gamma_magnitude", 0.5)), step=0.0001,
            key=f"gamma_mag_{version}",
        )
        gamma_angle_deg = st.slider(
            "Γ angle (degrees)", -180.0, 180.0,
            float(loaded.get("gamma_angle_deg", -90.0)), step=0.5,
            key=f"gamma_angle_{version}",
        )
        load_gamma = gamma_magnitude * np.exp(1j * np.deg2rad(gamma_angle_deg))
        load_z = z_from_gamma(load_gamma, reference_ohm)
        load_r, load_x = float(load_z.real), float(load_z.imag)

    st.header("Frequency sweep")
    sweep_enabled = st.checkbox("Show frequency sweep", True, key=f"sweep_on_{version}")
    default_span = max(1.0, 0.2 * frequency_mhz)
    sweep_start_mhz = st.number_input(
        "Sweep start (MHz)", 0.001, 100_000.0,
        float(loaded.get("sweep_start_mhz", max(0.001, frequency_mhz - default_span / 2.0))),
        step=1.0, key=f"sweep_start_{version}",
    )
    sweep_stop_mhz = st.number_input(
        "Sweep stop (MHz)", 0.001, 100_000.0,
        float(loaded.get("sweep_stop_mhz", frequency_mhz + default_span / 2.0)),
        step=1.0, key=f"sweep_stop_{version}",
    )
    point_options = [101, 201, 401, 801, 1601]
    loaded_points = int(loaded.get("sweep_points", 401))
    sweep_points = st.select_slider(
        "Sweep points", point_options,
        value=loaded_points if loaded_points in point_options else 401,
        key=f"sweep_points_{version}",
    )

st.session_state.loaded_settings = {}

st.subheader("Matching network")
st.write("Elements are applied **from the load toward the source**.")

control_cols = st.columns([1, 1, 1, 4])
with control_cols[0]:
    if st.button("Add element", type="primary", use_container_width=True):
        st.session_state.elements.append({
            "type": "Series L", "value": 10.0, "z0": 50.0, "length_deg": 45.0,
        })
        st.rerun()
with control_cols[1]:
    if st.button("Load example", use_container_width=True):
        st.session_state.elements = deepcopy(DEFAULT_ELEMENTS)
        st.session_state.widget_version += 1
        st.rerun()
with control_cols[2]:
    if st.button("Clear network", use_container_width=True):
        st.session_state.elements = []
        st.session_state.widget_version += 1
        st.rerun()

updated_elements: list[dict] = []
action: tuple[str, int] | None = None

for index, element in enumerate(st.session_state.elements):
    with st.expander(f"E{index + 1}: {element_description(element)}", expanded=True):
        columns = st.columns([1.55, 2.55, 0.55, 0.55, 0.55])
        with columns[0]:
            selected_type = st.selectbox(
                "Element type", ELEMENT_TYPES,
                index=ELEMENT_TYPES.index(element["type"]),
                key=f"type_{version}_{index}",
            )

        updated = deepcopy(element)
        updated["type"] = selected_type
        with columns[1]:
            if selected_type.endswith("R"):
                updated["value"] = st.select_slider(
                    "Resistance (Ω)", R_VALUES,
                    value=closest(R_VALUES, float(element.get("value", 50.0))),
                    key=f"r_{version}_{index}",
                )
            elif selected_type.endswith("L"):
                updated["value"] = st.select_slider(
                    "Inductance (nH)", L_VALUES_NH,
                    value=closest(L_VALUES_NH, float(element.get("value", 10.0))),
                    key=f"l_{version}_{index}",
                )
            elif selected_type.endswith("C"):
                updated["value"] = st.select_slider(
                    "Capacitance (pF)", C_VALUES_PF,
                    value=closest(C_VALUES_PF, float(element.get("value", 10.0))),
                    key=f"c_{version}_{index}",
                )
            else:
                line_columns = st.columns(2)
                with line_columns[0]:
                    updated["z0"] = st.select_slider(
                        "Line Z₀ (Ω)", Z0_VALUES,
                        value=closest(Z0_VALUES, float(element.get("z0", 50.0))),
                        key=f"line_z0_{version}_{index}",
                    )
                with line_columns[1]:
                    updated["length_deg"] = st.select_slider(
                        "Electrical length at f₀ (°)", ANGLE_VALUES,
                        value=closest(ANGLE_VALUES, float(element.get("length_deg", 45.0))),
                        key=f"angle_{version}_{index}",
                    )

        with columns[2]:
            if st.button("↑", key=f"up_{version}_{index}", disabled=index == 0):
                action = ("up", index)
        with columns[3]:
            if st.button(
                "↓", key=f"down_{version}_{index}",
                disabled=index == len(st.session_state.elements) - 1,
            ):
                action = ("down", index)
        with columns[4]:
            if st.button("✕", key=f"delete_{version}_{index}"):
                action = ("delete", index)

        updated_elements.append(updated)

st.session_state.elements = updated_elements
if action is not None:
    kind, index = action
    if kind == "up":
        st.session_state.elements[index - 1], st.session_state.elements[index] = (
            st.session_state.elements[index], st.session_state.elements[index - 1]
        )
    elif kind == "down":
        st.session_state.elements[index + 1], st.session_state.elements[index] = (
            st.session_state.elements[index], st.session_state.elements[index + 1]
        )
    else:
        del st.session_state.elements[index]
    st.session_state.widget_version += 1
    st.rerun()

frequency_hz = frequency_mhz * 1e6
try:
    input_z, path_z = analyze_network(
        load_z, st.session_state.elements, frequency_hz, frequency_hz
    )
except Exception as exc:
    st.error(f"Network calculation failed: {exc}")
    st.stop()

metrics = match_metrics(input_z, reference_ohm)

sweep_frequencies_hz: np.ndarray | None = None
sweep_gamma: np.ndarray | None = None
if sweep_enabled and sweep_stop_mhz > sweep_start_mhz:
    sweep_frequencies_hz = np.linspace(
        sweep_start_mhz * 1e6, sweep_stop_mhz * 1e6, int(sweep_points)
    )
    sweep_z = np.array([
        analyze_network(
            load_z, st.session_state.elements, float(freq), frequency_hz
        )[0]
        for freq in sweep_frequencies_hz
    ])
    sweep_gamma = np.array([gamma_from_z(z, reference_ohm) for z in sweep_z])

metric_columns = st.columns(5)
metric_columns[0].metric("Input impedance", complex_text(input_z) + " Ω")
metric_columns[1].metric("|Γ|", f"{metrics['gamma_magnitude']:.5f}")
metric_columns[2].metric(
    "VSWR", f"{metrics['vswr']:.3f}" if math.isfinite(metrics["vswr"]) else "∞"
)
metric_columns[3].metric("Return loss", f"{metrics['return_loss_db']:.2f} dB")
metric_columns[4].metric("Mismatch loss", f"{metrics['mismatch_loss_db']:.3f} dB")

chart_column, detail_column = st.columns([2.2, 1.0])
with chart_column:
    st.plotly_chart(
        smith_figure(path_z, reference_ohm, sweep_gamma, sweep_frequencies_hz),
        use_container_width=True,
        config={"scrollZoom": True, "displaylogo": False},
    )
with detail_column:
    st.markdown("### Current solution")
    st.write(f"**Load:** {complex_text(load_z)} Ω")
    st.write(f"**Input:** {complex_text(input_z)} Ω")
    st.write(
        f"**Γ:** {metrics['gamma_magnitude']:.6f} ∠ "
        f"{metrics['gamma_angle_deg']:.2f}°"
    )
    st.markdown("### Ladder order")
    st.write("Load")
    for index, element in enumerate(st.session_state.elements, start=1):
        st.write(f"↓ E{index}: {element_description(element)}")
    st.write("↓ Source")

    magnitude = metrics["gamma_magnitude"]
    if magnitude <= 0.1:
        st.success("Good match: |Γ| ≤ 0.10")
    elif magnitude <= 0.316:
        st.warning("Moderate match: return loss is at least about 10 dB.")
    else:
        st.error("Poor match at the design frequency.")

if sweep_gamma is not None and sweep_frequencies_hz is not None:
    st.plotly_chart(
        sweep_figure(sweep_frequencies_hz, sweep_gamma),
        use_container_width=True,
        config={"displaylogo": False},
    )

st.subheader("Node table")
node_rows = []
for index, z_node in enumerate(path_z):
    node_metrics = match_metrics(z_node, reference_ohm)
    node_rows.append({
        "Node": "Load" if index == 0 else f"After E{index}",
        "Resistance (Ω)": z_node.real,
        "Reactance (Ω)": z_node.imag,
        "|Γ|": node_metrics["gamma_magnitude"],
        "Γ angle (deg)": node_metrics["gamma_angle_deg"],
        "Return loss (dB)": node_metrics["return_loss_db"],
    })
st.dataframe(node_rows, use_container_width=True, hide_index=True)

st.subheader("Save or load a design")
design_json = config_json(
    load_mode, load_r, load_x, gamma_magnitude, gamma_angle_deg,
    frequency_mhz, reference_ohm, st.session_state.elements,
    sweep_start_mhz, sweep_stop_mhz, int(sweep_points),
)
left, right = st.columns(2)
with left:
    st.download_button(
        "Download design JSON", design_json,
        file_name="quicksmith_py_design.json", mime="application/json",
        use_container_width=True,
    )
with right:
    uploaded = st.file_uploader("Load design JSON", type=["json"], key=f"upload_{version}")
    if uploaded is not None and st.button(
        "Apply uploaded design", key=f"apply_{version}", use_container_width=True
    ):
        try:
            data = json.load(uploaded)
            if data.get("format") != "QuickSmith-Py":
                raise ValueError("This is not a QuickSmith-Py design file.")
            elements = data.get("elements")
            if not isinstance(elements, list):
                raise ValueError("The design does not contain a valid element list.")
            load_data = data.get("load", {})
            sweep_data = data.get("sweep", {})
            st.session_state.elements = elements
            st.session_state.loaded_settings = {
                "frequency_mhz": data.get("design_frequency_mhz", 433.0),
                "reference_ohm": data.get("reference_impedance_ohm", 50.0),
                "load_mode": load_data.get("mode", "R + jX"),
                "load_r": load_data.get("r_ohm", 20.0),
                "load_x": load_data.get("x_ohm", -30.0),
                "gamma_magnitude": load_data.get("gamma_magnitude", 0.5),
                "gamma_angle_deg": load_data.get("gamma_angle_deg", -90.0),
                "sweep_start_mhz": sweep_data.get("start_mhz", 390.0),
                "sweep_stop_mhz": sweep_data.get("stop_mhz", 476.0),
                "sweep_points": sweep_data.get("points", 401),
            }
            st.session_state.widget_version += 1
            st.rerun()
        except Exception as exc:
            st.error(f"Unable to load design: {exc}")

with st.expander("Model assumptions and current limitations"):
    st.markdown("""
- Components are ideal and lossless in this first release.
- The load impedance is held constant during a frequency sweep.
- Transmission-line electrical length scales linearly with frequency.
- Network elements are evaluated from the load toward the source.
- This is an exploratory matching tool, not a substitute for measured
  S-parameters, nonlinear PA analysis, or electromagnetic simulation.
""")
