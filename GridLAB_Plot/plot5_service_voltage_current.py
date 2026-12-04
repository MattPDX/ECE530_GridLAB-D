"""PLOT 5 - Service voltage (against the 0.95-1.05 pu limits) and service current.

PURPOSE
    Gives the evidence for the voltage criterion and the minimum service voltage. Voltage is
    voltage_12, the LINE-TO-LINE voltage across both 120 V legs of the triplex service, so the per-unit
    base is 240 V. State that in the figure caption (the project requires naming L-L or L-N).

GLM OUTPUT NEEDED   (file <- recorder <- properties)
    house_meter_N.csv     <- rec_house_meter_N, N=1,2,3 : voltage_12, measured_current_2
                             (optional measured_current_1 if you add it to HOUSE_METER_PROPERTY)
    Poletop_V_I_P.csv     <- rec_poletran (meter_pole)  : voltage_12, measured_current_2
    Before_Poletop_P.csv  <- rec_before_poletran        : measured_current_C   (OPTIONAL: add it to the
                             Node4 recorder to also plot the transformer primary current)

RUN
    python plot5_service_voltage_current.py --data <CSV folder> --out figures

OUTPUT
    figures/plot5_service_voltage_current.png, figures/plot5_voltage_summary.csv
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
V_BASE = 240.0                     # voltage_12 nominal [V], line-to-line across both legs
V_LO, V_HI = 0.95, 1.05


def vi(df, fname, rec):
    v = mag(need(df, "voltage_12", fname, rec)) / V_BASE
    bad = v < 0.5                                   # e.g. an uninitialised first sample
    v = v.where(~bad)
    i2 = mag(need(df, "measured_current_2", fname, rec))
    i1 = mag(df["measured_current_1"]) if "measured_current_1" in df.columns else None
    return v, int(bad.sum()), i1, i2


def main():
    a = parse_args(__doc__)
    d, out = Path(a.data), Path(a.out)

    loc = {}
    for n in HOUSES:
        f = f"house_meter_{n}.csv"
        loc[f"House {n} (house_meter_{n})"] = vi(read_recorder(d / f), f, f"rec_house_meter_{n}")
    loc["Pole-top secondary (meter_pole)"] = vi(read_recorder(d / "Poletop_V_I_P.csv"),
                                                "Poletop_V_I_P.csv", "rec_poletran")
    n4 = read_recorder(d / "Before_Poletop_P.csv")
    i_prim = mag(n4["measured_current_C"]) if "measured_current_C" in n4.columns else None

    rows = []
    for name, (v, nbad, i1, i2) in loc.items():
        rows.append({"location": name, "V_min_pu": v.min(), "time_of_min": v.idxmin(),
                     "V_max_pu": v.max(), "time_of_max": v.idxmax(),
                     "within_0.95_1.05": bool(v.min() >= V_LO and v.max() <= V_HI),
                     "samples_excluded": nbad})
    tab = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "plot5_voltage_summary.csv", index=False)
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if (tab["samples_excluded"] > 0).any():
        print("NOTE: samples with |voltage_12| < 0.5 pu were excluded; check the run for a non-converged step.")

    svc = tab[tab["location"].str.startswith("House")]
    g = svc.loc[svc["V_min_pu"].idxmin()]
    print(f"\nMinimum SERVICE voltage: {g['V_min_pu']:.4f} pu ({g['V_min_pu'] * V_BASE:.1f} V, line-to-line) "
          f"at {g['location']}, {g['time_of_min']}")

    nrows = 4 if i_prim is not None else 3
    fig, ax = plt.subplots(nrows, 1, figsize=(10, 3.2 * nrows + 1), sharex=True)
    for name, (v, _, _, _) in loc.items():
        ax[0].plot(v.index, v, lw=1.1, label=name)
        ax[1].plot(v.index, v, lw=1.1, label=name)
    ax[0].axhline(V_LO, color="red", ls="--", lw=1, label=f"Limits {V_LO}-{V_HI} pu")
    ax[0].axhline(V_HI, color="red", ls="--", lw=1)
    ax[0].set_ylim(0.94, 1.06)
    ax[0].set_ylabel("|voltage_12| [pu of 240 V, L-L]")
    ax[0].set_title("Service voltage vs. limits")
    ax[0].legend(loc="lower right", fontsize=8)
    ax[1].plot(g["time_of_min"], g["V_min_pu"], "kv", ms=8)
    ax[1].annotate(f"min {g['V_min_pu']:.4f} pu\n{g['location']}", (g["time_of_min"], g["V_min_pu"]),
                   textcoords="offset points", xytext=(10, 12), fontsize=8,
                   arrowprops={"arrowstyle": "->", "lw": 0.6})
    ax[1].set_ylabel("Zoom [pu]")
    for name, (_, _, i1, i2) in loc.items():
        ax[2].plot(i2.index, i2, lw=1.0, label=f"{name} |I2|")
        if i1 is not None:
            ax[2].plot(i1.index, i1, lw=0.8, ls=":", label=f"{name} |I1|")
    ax[2].set_ylabel("Current [A]")
    ax[2].legend(loc="upper right", fontsize=7, ncol=2)
    if i_prim is not None:
        ax[3].plot(i_prim.index, i_prim, color="tab:purple")
        ax[3].set_ylabel("Primary |I_C| at Node4 [A]")
    ax[-1].set_xlabel("Time (recorder timestamps)")
    for x in ax:
        time_axis(x)
    plt.setp(ax[-1].get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save(fig, out, "plot5_service_voltage_current.png", a.show)
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
