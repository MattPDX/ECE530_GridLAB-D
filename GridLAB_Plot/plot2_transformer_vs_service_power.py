"""PLOT 2 - Transformer-input real power vs. the sum of the three service-meter real powers.

PURPOSE
    Validates the power balance of the model. The gap between the two curves is the loss between
    the transformer input (Node4) and the service meters: splitpole + meter_pole + tline_house_1/2/3.

GLM OUTPUT NEEDED   (file <- recorder <- properties)
    Before_Poletop_P.csv <- rec_before_poletran (meter Node4)   : measured_real_power
    house_meter_N.csv    <- rec_house_meter_N, N=1,2,3          : measured_real_power, measured_real_energy
                            (both come from the HOUSE_METER_PROPERTY macro)
    meter_pole.csv       <- rec_meter_pole (optional, splits the loss into transformer vs service drop)
                                                                : measured_real_power, measured_real_energy

RUN
    python plot2_transformer_vs_service_power.py --data <folder with the CSVs> --out figures

OUTPUT
    figures/plot2_transformer_vs_service_power.png, plus an energy-balance table printed to the console.
"""

import argparse
import re
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# GridLAB-D recorder CSV reader (identical in every plot script)
# ----------------------------------------------------------------------------
_N = r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_CPLX = re.compile(rf"^\s*([+-]?{_N})\s*([+-]{_N})\s*([ijdr])(?![A-Za-z])")
_REAL = re.compile(rf"^\s*[+-]?{_N}")
_TZ = re.compile(r"\s+[A-Za-z]{2,5}\d*$")


def _num(tok):
    """Recorder cell -> float, or complex for values like +239.8-0.12j."""
    s = str(tok).strip()
    m = _CPLX.match(s)
    if m:
        a, b, kind = float(m.group(1)), float(m.group(2)), m.group(3)
        if kind in "ij":
            return complex(a, b)
        return a * np.exp(1j * (np.deg2rad(b) if kind == "d" else b))
    m = _REAL.match(s)
    return float(m.group(0)) if m else np.nan


def read_recorder(path):
    """Read one GridLAB-D recorder CSV into a DataFrame indexed by timestamp."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Missing file: {path}\n  Run GridLAB-D in that folder, or point --data at it.")
    names, rows = None, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                body = line.lstrip("#").strip()
                if body.lower().startswith("timestamp"):
                    names = [c.strip() for c in body.split(",")]
                continue
            rows.append(line.split(","))
    if not rows:
        raise SystemExit(f"{path}: no data rows found")
    if names is None:
        raise SystemExit(f"{path}: could not find the '# timestamp,<properties>' header line")
    ncol = min(len(names), min(len(r) for r in rows))
    ts = pd.to_datetime([_TZ.sub("", r[0].strip()) for r in rows], errors="coerce")
    data = {names[j]: np.array([_num(r[j]) for r in rows]) for j in range(1, ncol)}
    df = pd.DataFrame(data, index=ts)
    df = df[~df.index.isna()]
    return df[~df.index.duplicated(keep="last")].sort_index()


def need(df, col, fname, rec):
    if col not in df.columns:
        raise SystemExit(f"{fname}: column '{col}' not found (columns: {list(df.columns)}).\n"
                         f"  Add '{col}' to the properties of recorder {rec} in the GLM and re-run.")
    return df[col]


def real(s):
    return pd.Series(np.real(s.to_numpy()), index=s.index, dtype=float)


def mag(s):
    return pd.Series(np.abs(s.to_numpy()), index=s.index, dtype=float)


def step_hours(idx):
    secs = np.diff(idx.values).astype("timedelta64[s]").astype(float)
    return float(np.median(secs)) / 3600.0


def time_axis(ax):
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.grid(True, alpha=0.3)


def parse_args(desc, default_data="."):
    ap = argparse.ArgumentParser(description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=default_data, help="folder holding the GridLAB-D recorder CSVs")
    ap.add_argument("--out", default="figures", help="folder for the PNG / CSV results")
    ap.add_argument("--profile-dir", default=None, help="folder with house_profile_N.csv (scripts that use it)")
    ap.add_argument("--show", action="store_true", help="also open the figure window")
    return ap.parse_args()


def save(fig, out, name, show):
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    fig.savefig(p, dpi=200, bbox_inches="tight")
    print("saved", p)
    if not show:
        plt.close(fig)


HOUSES = (1, 2, 3)


def meter_energy_kwh(df, fname, rec):
    e = real(need(df, "measured_real_energy", fname, rec))
    return (e.iloc[-1] - e.iloc[0]) / 1000.0            # Wh -> kWh


def main():
    a = parse_args(__doc__)
    d, out = Path(a.data), Path(a.out)

    n4 = read_recorder(d / "Before_Poletop_P.csv")
    p_in = real(need(n4, "measured_real_power", "Before_Poletop_P.csv", "rec_before_poletran"))

    hm = {n: read_recorder(d / f"house_meter_{n}.csv") for n in HOUSES}
    p_h = pd.concat({n: real(need(hm[n], "measured_real_power", f"house_meter_{n}.csv",
                                  f"rec_house_meter_{n}")) for n in HOUSES}, axis=1)

    pole_file = d / "meter_pole.csv"
    pole = read_recorder(pole_file) if pole_file.exists() else None
    p_pole = real(need(pole, "measured_real_power", "meter_pole.csv", "rec_meter_pole")) if pole is not None else None

    idx = p_in.index.intersection(p_h.dropna().index)
    if p_pole is not None:
        idx = idx.intersection(p_pole.index)
    p_in, p_h = p_in.loc[idx], p_h.loc[idx]
    p_srv = p_h.sum(axis=1)
    loss = p_in - p_srv
    dt_h = step_hours(idx)

    # ---- sanity checks on the measurement boundary -------------------------
    if p_in.abs().max() < 1.0:
        print("WARNING: Before_Poletop_P.csv is ~0 W all day. A node meter may only report its own local load;\n"
              "         add recorders on splitpole (power_in, power_out, power_losses) and use those instead.")
    n_neg = int((loss < -1.0).sum())
    if n_neg:
        print(f"WARNING: input power is below the sum of services in {n_neg} samples (negative loss). "
              "Check the meter boundary and time alignment.")

    # ---- energy balance -----------------------------------------------------
    rows = [("Transformer input (Node4)", p_in.sum() * dt_h / 1000.0, np.nan)]
    if p_pole is not None:
        e_pole = (meter_energy_kwh(pole, "meter_pole.csv", "rec_meter_pole")
                  if "measured_real_energy" in pole.columns else np.nan)
        rows.append(("meter_pole", p_pole.loc[idx].sum() * dt_h / 1000.0, e_pole))
    e_meters = 0.0
    for n in HOUSES:
        e_m = meter_energy_kwh(hm[n], f"house_meter_{n}.csv", f"rec_house_meter_{n}")
        e_meters += e_m
        rows.append((f"house_meter_{n}", p_h[n].sum() * dt_h / 1000.0, e_m))
    e_srv = p_srv.sum() * dt_h / 1000.0
    e_in = p_in.sum() * dt_h / 1000.0
    rows.append(("Sum of the 3 services", e_srv, e_meters))
    rows.append(("Loss (input - services)", e_in - e_srv, np.nan))
    tab = pd.DataFrame(rows, columns=["boundary", "integral of P [kWh]", "measured_real_energy [kWh]"])
    print(f"\nSample step: {dt_h * 60:.1f} min (each sample is taken to cover the minute that starts at its timestamp)")
    print(tab.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    if e_in > 0:
        print(f"Loss = {100 * (e_in - e_srv) / e_in:.3f} % of transformer-input energy")
    print(f"Peak transformer-input P = {p_in.max():,.0f} W at {p_in.idxmax()}")
    print(f"Peak sum of services  P = {p_srv.max():,.0f} W at {p_srv.idxmax()}")
    print(f"Peak loss                = {loss.max():,.1f} W at {loss.idxmax()}")

    # ---- figure ---------------------------------------------------------------
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1.3, 1.1]})
    ax[0].plot(idx, p_in / 1e3, color="tab:blue", label="Transformer input (Node4, rec_before_poletran)")
    ax[0].plot(idx, p_srv / 1e3, "--", color="tab:red", label="Sum of 3 service meters (house_meter_1..3)")
    ax[0].set_ylabel("Real power [kW]")
    ax[0].set_title("Transformer-input vs. service real power (1-min samples)")
    ax[0].legend(loc="upper right")

    ax[1].plot(idx, loss, color="k", label="Total loss: Node4 - sum of services")
    if p_pole is not None:
        ax[1].plot(idx, p_in - p_pole.loc[idx], color="tab:green", lw=1, label="splitpole: Node4 - meter_pole")
        ax[1].plot(idx, p_pole.loc[idx] - p_srv, color="tab:orange", lw=1, label="service drops: meter_pole - services")
    ax[1].axhline(0, color="gray", lw=0.6)
    ax[1].set_ylabel("Loss [W]")
    ax[1].legend(loc="upper right")

    pct = 100.0 * loss / p_in.where(p_in > 500.0)
    ax[2].plot(idx, pct, color="tab:purple")
    ax[2].set_ylabel("Loss [% of input]\n(input > 500 W)")
    ax[2].set_xlabel("Time (recorder timestamps)")
    for x in ax:
        time_axis(x)
    plt.setp(ax[-1].get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save(fig, out, "plot2_transformer_vs_service_power.png", a.show)
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
