"""PLOT 3 - Daily demand: household load, water heater, combined service and transformer, per house.

PURPOSE
    Shows how the components stack (household + water heater = service meter), how the three services
    add up at the transformer, and compares each house's peak with the coincident transformer peak.
    Also prints the diversity factor (sum of individual peaks / coincident peak, Kersting eq. 2.5).

GLM OUTPUT NEEDED   (file <- recorder <- properties)
    Before_Poletop_P.csv   <- rec_before_poletran (Node4) : measured_real_power, measured_reactive_power
    house_meter_N.csv      <- rec_house_meter_N           : measured_real_power
    wh_N_diagnostic.csv    <- rec_wh_N (wh_Properties)    : actual_load   [kW]
    house_profiles_datasets/house_profile_<HOUSEn_PROFILE_NUM>.csv  (optional input file, for the check)

RUN
    python plot3_daily_demand.py --data <CSV folder> --out figures

OUTPUT
    figures/plot3_daily_demand.png, figures/plot3_peak_table.csv, diversity factor and check printed.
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


# ----------------------------------------------------------------------------
# Expected household demand from the input profile (house_profile_N.csv)
#   expected real watts = profile kW x GLM_SCALE x LOAD_PF
#   ZIP build  : base_power_12 = kW x 1052.631579 (VA), pf 0.95  -> 1000 W per kW
#   old build  : constant_power_12_real = kW x 1000, no pf       -> set GLM_SCALE=1000, LOAD_PF=1.0
#   ZIP @ 1000 : base_power_12 = kW x 1000 (VA), pf 0.95         -> set GLM_SCALE=1000 (950 W per kW)
# The scale only affects this reference curve / ratio, never the measured data.
# ----------------------------------------------------------------------------
GLM_SCALE = 1052.631579      # POWER_SCALE macro in the GLM
LOAD_PF = 0.95               # LOAD_PF macro in the GLM
W_PER_PROFILE_KW = GLM_SCALE * LOAD_PF
PROFILE_NUMS = {1: 50, 2: 103, 3: 120}     # HOUSEn_PROFILE_NUM macros in the GLM


def find_profile_dir(arg, data):
    cands = ([Path(arg)] if arg else []) + [Path(data) / "house_profiles_datasets", Path("house_profiles_datasets")]
    return next((c for c in cands if c.is_dir()), None)


def read_profile(pdir, n):
    """Expected real watts at nominal voltage for house n, indexed by timestamp (None if missing)."""
    if pdir is None:
        return None
    path = pdir / f"house_profile_{PROFILE_NUMS[n]}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    pcol = next((c for c in df.columns[1:] if "power" in c.lower()), df.columns[1])
    t = pd.to_datetime(df[df.columns[0]])
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_localize(None)
    return pd.Series(df[pcol].to_numpy(float) * W_PER_PROFILE_KW, index=pd.DatetimeIndex(t)).sort_index()


HOUSES = (1, 2, 3)


def main():
    a = parse_args(__doc__)
    d, out = Path(a.data), Path(a.out)
    pdir = find_profile_dir(a.profile_dir, d)

    n4 = read_recorder(d / "Before_Poletop_P.csv")
    p_in = real(need(n4, "measured_real_power", "Before_Poletop_P.csv", "rec_before_poletran"))
    q_in = real(need(n4, "measured_reactive_power", "Before_Poletop_P.csv", "rec_before_poletran"))

    comb, whw = {}, {}
    for n in HOUSES:
        hm = read_recorder(d / f"house_meter_{n}.csv")
        comb[n] = real(need(hm, "measured_real_power", f"house_meter_{n}.csv", f"rec_house_meter_{n}"))
        w = read_recorder(d / f"wh_{n}_diagnostic.csv")
        whw[n] = real(need(w, "actual_load", f"wh_{n}_diagnostic.csv", f"rec_wh_{n}")) * 1000.0   # kW -> W

    idx = p_in.index.intersection(q_in.index)
    for n in HOUSES:
        idx = idx.intersection(comb[n].index).intersection(whw[n].index)
    p_in, q_in = p_in.loc[idx], q_in.loc[idx]
    s_in = np.hypot(p_in, q_in)                                   # VA
    comb = {n: comb[n].loc[idx] for n in HOUSES}
    whw = {n: whw[n].loc[idx] for n in HOUSES}
    hh = {n: comb[n] - whw[n] for n in HOUSES}                    # household = service - water heater
    p_srv = sum(comb[n] for n in HOUSES)
    prof = {n: (read_profile(pdir, n).reindex(idx) if read_profile(pdir, n) is not None else None) for n in HOUSES}

    # ---- figure ------------------------------------------------------------------
    fig, ax = plt.subplots(4, 1, figsize=(11, 13), sharex=True)
    for k, n in enumerate(HOUSES):
        x = ax[k]
        x.plot(idx, hh[n] / 1e3, color="tab:blue", label="Household load (house_load_N) = meter - water heater")
        x.plot(idx, whw[n] / 1e3, color="tab:orange", label="Water heater (wh_N)")
        x.plot(idx, comb[n] / 1e3, color="k", lw=1.0, label="Combined service (house_meter_N)")
        if prof[n] is not None:
            x.plot(idx, prof[n] / 1e3, ":", color="gray", lw=1.4, label="Input profile (expected at nominal V)")
        x.set_ylabel("Real power [kW]")
        x.set_title(f"House {n}", loc="left", fontsize=10)
        x.legend(loc="upper right", fontsize=8)
        time_axis(x)
    x = ax[3]
    x.plot(idx, p_in / 1e3, color="tab:blue", label="Transformer input P (Node4)")
    x.plot(idx, s_in / 1e3, color="tab:red", label="Transformer input |S| = sqrt(P^2 + Q^2)")
    x.plot(idx, p_srv / 1e3, "--", color="k", lw=1.0, label="Sum of the three services (P)")
    x.set_ylabel("Power [kW] / [kVA]")
    x.set_title("Transformer", loc="left", fontsize=10)
    x.legend(loc="upper right", fontsize=8)
    x.set_xlabel("Time (recorder timestamps)")
    time_axis(x)
    plt.setp(x.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save(fig, out, "plot3_daily_demand.png", a.show)

    # ---- peak table (1-minute samples) --------------------------------------------
    rows = []

    def add(label, unit, s):
        rows.append({"quantity": label, "unit": unit, "peak": s.max(), "time": s.idxmax()})

    for n in HOUSES:
        add(f"House {n} household", "W", hh[n])
        add(f"House {n} water heater", "W", whw[n])
        add(f"House {n} combined service", "W", comb[n])
    add("Sum of services (coincident)", "W", p_srv)
    add("Transformer input P", "W", p_in)
    add("Transformer input |S|", "VA", s_in)
    tab = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "plot3_peak_table.csv", index=False)
    print("\n" + tab.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

    sum_peaks = sum(comb[n].max() for n in HOUSES)
    coinc = p_srv.max()
    print(f"\nSum of individual service peaks = {sum_peaks:,.0f} W ; coincident peak = {coinc:,.0f} W")
    print(f"Diversity factor = {sum_peaks / coinc:.3f}   (1.0 means all peaks coincide)")

    # ---- check against the input profile ----------------------------------------------
    print(f"\nProfile check (expected W per profile kW = {W_PER_PROFILE_KW:.1f}):")
    for n in HOUSES:
        if prof[n] is None:
            print(f"  House {n}: profile file not found, skipped (use --profile-dir)")
            continue
        ok = prof[n] > 100.0
        if ok.any():
            r = hh[n][ok] / prof[n][ok]
            print(f"  House {n}: household / profile  median {r.median():.4f}  min {r.min():.4f}  "
                  f"max {r.max():.4f}  ({int(ok.sum())} samples)")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
