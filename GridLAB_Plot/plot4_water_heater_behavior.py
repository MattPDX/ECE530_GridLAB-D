"""PLOT 4 - Water-heater behaviour per house: draw (gpm), tank temperature and electrical demand.

PURPOSE
    Supports the required explanation of how a hot-water draw pulls in 60 F inlet water, drops the tank
    below the lower deadband limit (setpoint - deadband/2), switches the 4.5 kW element on, and ends when
    the tank recovers to the upper limit. The overlay figure shows whether the three heaters run together.

GLM OUTPUT NEEDED   (file <- recorder <- properties; all from the wh_Properties macro)
    wh_N_diagnostic.csv <- rec_wh_N, N=1,2,3 : actual_load [kW], temperature [degF], water_demand [gpm]

RUN
    python plot4_water_heater_behavior.py --data <CSV folder> --out figures

OUTPUT
    figures/plot4_wh_house1.png, _house2.png, _house3.png, figures/plot4_wh_overlay.png,
    figures/plot4_wh_summary.csv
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
SETPOINT_F, DEADBAND_F, ELEMENT_KW = 120.0, 2.0, 4.5     # as set on the waterheater objects in the GLM
ON_THRESHOLD_KW = 0.5                                     # element counted as ON above this load


def main():
    a = parse_args(__doc__)
    d, out = Path(a.data), Path(a.out)
    lo, hi = SETPOINT_F - DEADBAND_F / 2, SETPOINT_F + DEADBAND_F / 2

    loads, rows = {}, []
    for n in HOUSES:
        f = f"wh_{n}_diagnostic.csv"
        df = read_recorder(d / f)
        load = real(need(df, "actual_load", f, f"rec_wh_{n}"))
        temp = real(need(df, "temperature", f, f"rec_wh_{n}"))
        draw = real(need(df, "water_demand", f, f"rec_wh_{n}"))
        loads[n] = load
        on = load > ON_THRESHOLD_KW
        dt_h = step_hours(df.index)

        fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        ax[0].plot(draw.index, draw, drawstyle="steps-post", color="tab:blue")
        ax[0].set_ylabel("Water draw [gpm]")
        ax[0].set_title(f"House {n} water heater (wh_{n})")
        ax[1].plot(temp.index, temp, color="tab:red", label="Tank temperature")
        ax[1].axhline(SETPOINT_F, color="k", lw=0.8, ls="--", label=f"Setpoint {SETPOINT_F:.0f} F")
        ax[1].axhline(lo, color="gray", lw=0.8, ls=":", label=f"Deadband {lo:.0f}-{hi:.0f} F")
        ax[1].axhline(hi, color="gray", lw=0.8, ls=":")
        ax[1].fill_between(temp.index, 0, 1, where=on.to_numpy(), step="post", alpha=0.15, color="tab:orange",
                           transform=ax[1].get_xaxis_transform(), label="Element ON")
        ax[1].set_ylabel("Temperature [F]")
        ax[1].legend(loc="lower right", fontsize=8)
        ax[2].plot(load.index, load, drawstyle="steps-post", color="tab:orange")
        ax[2].axhline(ELEMENT_KW, color="gray", lw=0.8, ls=":", label=f"{ELEMENT_KW} kW element")
        ax[2].set_ylabel("Electrical demand [kW]")
        ax[2].set_xlabel("Time (recorder timestamps)")
        ax[2].legend(loc="upper right", fontsize=8)
        for x in ax:
            time_axis(x)
        plt.setp(ax[-1].get_xticklabels(), rotation=30, ha="right")
        fig.tight_layout()
        save(fig, out, f"plot4_wh_house{n}.png", a.show)

        rows.append({
            "house": n,
            "daily_energy_kWh": load.sum() * dt_h,
            "element_on_minutes": float(on.sum()) * dt_h * 60.0,
            "first_on": load.index[on.to_numpy()][0] if on.any() else pd.NaT,
            "peak_load_kW": load.max(),
            "temp_min_F": temp.min(),
            "temp_max_F": temp.max(),
            "water_drawn_gal": draw.sum() * dt_h * 60.0,
        })

    idx = loads[HOUSES[0]].index
    for n in HOUSES:
        idx = idx.intersection(loads[n].index)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    tot = 0
    for n in HOUSES:
        ax.plot(idx, loads[n].loc[idx], drawstyle="steps-post", lw=1.0, label=f"wh_{n}")
        tot = tot + loads[n].loc[idx]
    ax.plot(idx, tot, drawstyle="steps-post", color="k", lw=1.2, ls="--", label="Sum of 3 heaters")
    ax.set_ylabel("Electrical demand [kW]")
    ax.set_xlabel("Time (recorder timestamps)")
    ax.set_title("Water-heater demand overlay (do the three elements run together?)")
    ax.legend(loc="upper right")
    time_axis(ax)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save(fig, out, "plot4_wh_overlay.png", a.show)

    tab = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "plot4_wh_summary.csv", index=False)
    print("\n" + tab.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print(f"Peak of the sum of the three heaters = {tot.max():.2f} kW at {tot.idxmax()}")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
