from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def gamma_from_z(z_ohm: complex, reference_ohm: float) -> complex:
    denominator = z_ohm + reference_ohm
    if abs(denominator) < 1e-15:
        return complex(np.nan, np.nan)
    return (z_ohm - reference_ohm) / denominator


def z_from_gamma(gamma: complex, reference_ohm: float) -> complex:
    denominator = 1.0 - gamma
    if abs(denominator) < 1e-15:
        return complex(np.inf, 0.0)
    return reference_ohm * (1.0 + gamma) / denominator


def _parallel_from_admittance(y_total: complex) -> complex:
    if np.isinf(abs(y_total)):
        return 0.0 + 0.0j
    if abs(y_total) < 1e-18:
        return complex(np.inf, 0.0)
    return 1.0 / y_total


def transform_one(
    z_load: complex,
    element: dict,
    frequency_hz: float,
    design_frequency_hz: float,
) -> complex:
    """Transform a load through one element, moving from load to source."""
    if frequency_hz <= 0 or design_frequency_hz <= 0:
        raise ValueError("Frequencies must be greater than zero.")

    etype = str(element["type"])
    value = float(element.get("value", 0.0))
    omega = 2.0 * np.pi * frequency_hz

    if etype == "Series R":
        return z_load + value
    if etype == "Series L":
        return z_load + 1j * omega * value * 1e-9
    if etype == "Series C":
        c_f = value * 1e-12
        if c_f <= 0:
            return complex(np.inf, 0.0)
        return z_load + 1.0 / (1j * omega * c_f)

    if np.isinf(abs(z_load)):
        y_load = 0.0 + 0.0j
    elif abs(z_load) < 1e-18:
        y_load = complex(np.inf, 0.0)
    else:
        y_load = 1.0 / z_load

    if etype == "Shunt R":
        y_element = complex(np.inf, 0.0) if value <= 0 else 1.0 / value
        return _parallel_from_admittance(y_load + y_element)
    if etype == "Shunt L":
        l_h = value * 1e-9
        y_element = complex(np.inf, 0.0) if l_h <= 0 else 1.0 / (1j * omega * l_h)
        return _parallel_from_admittance(y_load + y_element)
    if etype == "Shunt C":
        y_element = 1j * omega * value * 1e-12
        return _parallel_from_admittance(y_load + y_element)

    zc = float(element.get("z0", 50.0))
    if zc <= 0:
        raise ValueError("Transmission-line impedance must be positive.")

    theta_0 = np.deg2rad(float(element.get("length_deg", 45.0)))
    theta = theta_0 * frequency_hz / design_frequency_hz
    tangent = np.tan(theta)

    if etype == "Transmission Line":
        denominator = zc + 1j * z_load * tangent
        if abs(denominator) < 1e-18:
            return complex(np.inf, 0.0)
        return zc * (z_load + 1j * zc * tangent) / denominator

    if etype == "Shunt Short Stub":
        z_stub = 1j * zc * tangent
        y_stub = complex(np.inf, 0.0) if abs(z_stub) < 1e-18 else 1.0 / z_stub
        return _parallel_from_admittance(y_load + y_stub)

    if etype == "Shunt Open Stub":
        if abs(tangent) < 1e-18:
            y_stub = 0.0 + 0.0j
        else:
            z_stub = -1j * zc / tangent
            y_stub = 1.0 / z_stub
        return _parallel_from_admittance(y_load + y_stub)

    raise ValueError(f"Unsupported element type: {etype}")


def analyze_network(
    load_z: complex,
    elements: Iterable[dict],
    frequency_hz: float,
    design_frequency_hz: float,
) -> tuple[complex, list[complex]]:
    z = load_z
    path = [z]
    for element in elements:
        z = transform_one(z, element, frequency_hz, design_frequency_hz)
        path.append(z)
    return z, path


def match_metrics(z_in: complex, reference_ohm: float) -> dict[str, float | complex]:
    gamma = gamma_from_z(z_in, reference_ohm)
    magnitude = float(abs(gamma))
    return_loss_db = -20.0 * math.log10(max(magnitude, 1e-15))
    vswr = math.inf if magnitude >= 1.0 else (1.0 + magnitude) / max(1.0 - magnitude, 1e-15)
    accepted_fraction = max(1.0 - min(magnitude, 1.0) ** 2, 1e-15)
    mismatch_loss_db = -10.0 * math.log10(accepted_fraction)
    return {
        "gamma": gamma,
        "gamma_magnitude": magnitude,
        "gamma_angle_deg": float(np.degrees(np.angle(gamma))),
        "return_loss_db": return_loss_db,
        "vswr": vswr,
        "mismatch_loss_db": mismatch_loss_db,
    }
