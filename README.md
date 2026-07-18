# QuickSmith-Py

A browser-hosted Python matching-network tool inspired by the interaction style
of Nathan Iyer's QuickSmith. This is an independent implementation.

## First-release features

- Live Smith chart with the load, intermediate nodes, and final input impedance
- Load entry as `R + jX` or reflection coefficient
- Adjustable design frequency and reference impedance
- Interactive, reorderable ladder network
- Series R, L, and C
- Shunt R, L, and C
- Transmission-line sections
- Shunt open and shorted stubs
- Frequency-sweep locus on the Smith chart
- Return loss, VSWR, mismatch loss, and input impedance
- Per-node impedance table
- Complete design save/load using JSON

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `streamlit_app.py`, `smith_math.py`, `requirements.txt`, and `README.md`.
3. In Streamlit Community Cloud, select the repository and branch.
4. Set the main file path to `streamlit_app.py`.
5. Deploy.

## Calculation convention

The matching network is evaluated from the load toward the source.

For a lossless transmission line:

```text
Zin = Zc × (ZL + j Zc tan θ) / (Zc + j ZL tan θ)
```

During a sweep:

```text
θ(f) = θ(f0) × f/f0
```

## Current limitations

- Ideal components only
- Frequency-independent load impedance
- No Touchstone import yet
- No automatic matching synthesis yet
- No component Q, ESR, self-resonance, or package parasitics yet

## Logical next additions

- Component Q and parasitic models
- `.s1p` load import
- Automatic L-match synthesis
- Constant-Q and admittance overlays
- Undo/redo
- SPICE and Qucs-S export
