# QuickSmith-Py RF Workspace

A compact Streamlit Smith-chart matching tool arranged like an RF design workspace rather than a long web form.

## Main layout

- Graphical source-to-load matching schematic on the left
- Compact tuning controls directly under each element
- Smith chart permanently visible beside the network
- Input impedance, VSWR, return loss, and reflection coefficient above the chart
- No need to scroll between an element control and the Smith chart during normal tuning

## Supported elements

- Series L, C, and R
- Shunt L, C, and R
- Transmission line
- Shunt open stub
- Shunt shorted stub

The compact workspace supports up to four elements, which covers common L, Pi, T, and short cascaded matching networks without making the editor unreadable.

## Network convention

The schematic is displayed in the normal RF-design direction:

```text
SOURCE -> E1 -> E2 -> ... -> LOAD
```

The Smith-chart transformation is calculated from the load back toward the source, so chart markers appear in this order:

```text
Load -> En -> ... -> E2 -> E1
```

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud

Upload these files to a GitHub repository:

- `streamlit_app.py`
- `smith_math.py`
- `requirements.txt`
- `README.md`

Set the Streamlit main file to `streamlit_app.py`.

## Current model limitations

- Ideal lumped elements
- Frequency-independent load impedance
- Lossless transmission lines and stubs
- No component Q, SRF, or parasitic model yet
- No Touchstone import yet
- No automatic matching synthesis yet
