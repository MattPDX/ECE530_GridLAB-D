"""PLOT 6 - ZIP case comparison: constant power (cP), constant current (cI), constant impedance (cZ), mix.

PURPOSE
    Shows how voltage dependence changes the three required metrics (peak coincident apparent power,
    minimum service voltage, daily energy) and gives the evidence for the explanation:
      Figure A: S_in(t) minus the cP trace, and the minimum service voltage vs. time, per case.
      Figure B: household power / profile against service voltage, with the theoretical curves
                1 (cP), V (cI), V^2 (cZ) and 0.3 + 0.3 V + 0.4 V^2 (mix).

GLM OUTPUT NEEDED   (in every case folder; file <- recorder <- properties)
    Before_Poletop_P.csv <- rec_before_poletran (Node4)   : measured_real_power, measured_reactive_power
    house_meter_N.csv    <- rec_house_meter_N, N=1,2,3    : measured_real_power, voltage_12, measured_real_energy
    wh_N_diagnostic.csv  <- rec_wh_N                      : actual_load [kW]
    house_profiles_datasets/house_profile_<n>.csv         : input profiles (Figure B only)

RUN
    python plot6_zip_case_comparison.py --data cases --out figures 

OUTPUT
    figures/plot6_zip_timeseries.png, figures/plot6_voltage_dependence.png, figures/plot6_zip_comparison.csv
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
V_BASE = 240.0
CASES = {       # key: (sub-folder, label, (Z, I, P) fractions, colour)
    "cP": ("cP", "Constant power", (0.0, 0.0, 1.0), "tab:blue"),
    "cI": ("cI", "Constant current", (0.0, 1.0, 0.0), "tab:green"),
    "cZ": ("cZ", "Constant impedance", (1.0, 0.0, 0.0), "tab:red"),
    "mix": ("mix", "ZIP 0.4Z / 0.3I / 0.3P", (0.4, 0.3, 0.3), "tab:purple"),
}


def load_case(folder):
    d = Path(folder)
    n4 = read_recorder(d / "Before_Poletop_P.csv")
    p_in = real(need(n4, "measured_real_power", "Before_Poletop_P.csv", "rec_before_poletran"))
    q_in = real(need(n4, "measured_reactive_power", "Before_Poletop_P.csv", "rec_before_poletran"))
    v, comb, whw, e_srv = {}, {}, {}, 0.0
    for n in HOUSES:
        f = f"house_meter_{n}.csv"
        hm = read_recorder(d / f)
        vv = mag(need(hm, "voltage_12", f, f"rec_house_meter_{n}")) / V_BASE
        v[n] = vv.where(vv > 0.5)
        comb[n] = real(need(hm, "measured_real_power", f, f"rec_house_meter_{n}"))
        en = real(need(hm, "measured_real_energy", f, f"rec_house_meter_{n}"))
        e_srv += (en.iloc[-1] - en.iloc[0]) / 1000.0
        w = read_recorder(d / f"wh_{n}_diagnostic.csv")
        whw[n] = real(need(w, "actual_load", f"wh_{n}_diagnostic.csv", f"rec_wh_{n}")) * 1000.0   # kW -> W
    idx = p_in.index.intersection(q_in.index)
    for n in HOUSES:
        idx = idx.intersection(comb[n].index).intersection(whw[n].index).intersection(v[n].index)
    return {
        "idx": idx, "dt_h": step_hours(idx),
        "p_in": p_in.loc[idx], "s_in": np.hypot(p_in.loc[idx], q_in.loc[idx]),
        "v": pd.DataFrame({n: v[n].loc[idx] for n in HOUSES}),
        "hh": {n: (comb[n] - whw[n]).loc[idx] for n in HOUSES},
        "e_srv": e_srv, "e_wh": sum(whw[n].loc[idx].sum() for n in HOUSES) * step_hours(idx) / 1000.0,
    }


def main():
    a = parse_args(__doc__, default_data="cases")
    root, out = Path(a.data), Path(a.out)
    pdir = find_profile_dir(a.profile_dir, root)

    data = {}
    for key, (sub, _, _, _) in CASES.items():
        if (root / sub).is_dir():
            data[key] = load_case(root / sub)
        else:
            print(f"NOTE: case folder {root / sub} not found, skipping {key}")
    if not data:
        raise SystemExit(f"No case folders found under {root}. See the header of this script.")

    # ---- comparison table ----------------------------------------------------------
    rows = []
    for key, c in data.items():
        vmin_t = c["v"].min(axis=1)
        t_v = vmin_t.idxmin()
        rows.append({
            "case": key,
            "peak_S_in_kVA": c["s_in"].max() / 1e3, "time_peak_S": c["s_in"].idxmax(),
            "min_service_V_pu": vmin_t.min(), "time_min_V": t_v, "house_min_V": int(c["v"].loc[t_v].idxmin()),
            "E_transformer_in_kWh": c["p_in"].sum() * c["dt_h"] / 1000.0,
            "E_services_kWh": c["e_srv"], "E_water_heaters_kWh": c["e_wh"],
        })
    tab = pd.DataFrame(rows).set_index("case")
    ref = "cP" if "cP" in tab.index else tab.index[0]
    tab["peak_S_vs_ref_%"] = 100.0 * (tab["peak_S_in_kVA"] / tab.loc[ref, "peak_S_in_kVA"] - 1.0)
    tab["E_in_vs_ref_%"] = 100.0 * (tab["E_transformer_in_kWh"] / tab.loc[ref, "E_transformer_in_kWh"] - 1.0)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "plot6_zip_comparison.csv")
    print(f"Reference case for the % columns: {ref}\n")
    print(tab.to_string(float_format=lambda x: f"{x:,.4f}"))

    # ---- Figure A: time series --------------------------------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    base = data[ref]["s_in"]
    for key, c in data.items():
        lab, col = CASES[key][1], CASES[key][3]
        if key != ref:
            common = c["s_in"].index.intersection(base.index)
            ax[0].plot(common, c["s_in"].loc[common] - base.loc[common], color=col, lw=1.2, label=f"{lab} - {ref}")
        vmin_t = c["v"].min(axis=1)
        ax[1].plot(vmin_t.index, vmin_t, color=col, lw=1.2, label=lab)
    ax[0].axhline(0, color="gray", lw=0.6)
    ax[0].set_ylabel(f"S_in(t) minus S_in of {ref}  [VA]")
    ax[0].set_title("Transformer-input apparent power difference and minimum service voltage")
    ax[0].legend(loc="lower right", fontsize=8)
    ax[1].set_ylabel("Minimum service voltage [pu of 240 V, L-L]")
    ax[1].set_xlabel("Time (recorder timestamps)")
    ax[1].legend(loc="lower right", fontsize=8)
    for x in ax:
        time_axis(x)
    plt.setp(ax[-1].get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save(fig, out, "plot6_zip_timeseries.png", a.show)

    # ---- Figure B: voltage dependence of the household load ----------------------------
    profs = {n: read_profile(pdir, n) for n in HOUSES}
    if any(p is None for p in profs.values()):
        print("\nNOTE: input profile files not found, Figure B skipped (use --profile-dir).")
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        vmin_all, vmax_all = 9.0, 0.0
        for key, c in data.items():
            xs, ys = [], []
            for n in HOUSES:
                pw = profs[n].reindex(c["idx"])
                ok = (pw > 200.0) & c["v"][n].notna()
                xs.append(c["v"][n][ok])
                ys.append((c["hh"][n][ok] / pw[ok]))
            x, y = pd.concat(xs), pd.concat(ys)
            if len(x):
                vmin_all, vmax_all = min(vmin_all, x.min()), max(vmax_all, x.max())
            ax.scatter(x, y, s=6, alpha=0.35, color=CASES[key][3], label=f"{CASES[key][1]} (measured)")
        pad = max(0.002, 0.15 * (vmax_all - vmin_all))
        vg = np.linspace(vmin_all - pad, vmax_all + pad, 100)
        for key in data:
            z, i, p = CASES[key][2]
            ax.plot(vg, p + i * vg + z * vg ** 2, color=CASES[key][3], lw=1.6, label=f"{key} theory")
        ax.set_xlabel("Service voltage [pu of 240 V, L-L]")
        ax.set_ylabel("Household P / profile P")
        ax.set_title("Voltage dependence of the household load")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        save(fig, out, "plot6_voltage_dependence.png", a.show)
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
