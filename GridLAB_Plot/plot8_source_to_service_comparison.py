"""PLOT 8 - Source-to-service power and energy comparison for the four ZIP cases.

PURPOSE
    Covers the project item "a source-to-service power comparison and numerical power and energy checks".
    Source = substation_meter (secondary of substation_transformer). Services = the three house meters,
    summed. Their difference is the loss inside that boundary, which contains ONLY these elements:
        branch, branch1 (feeder lines), splitpole (pole-top transformer), tline_house_1/2/3 (service drops).
    Link12 and substation_transformer are upstream of substation_meter and are NOT in this balance.
    Two PNGs, three panels each (cases cP, cI, cZ, mix overlaid):
        source_to_service_power.png   power at substation_meter / power at the 3 houses / difference
        source_to_service_energy.png  energy at substation_meter / energy at the 3 houses / difference
    Also writes a CSV folder (one time series per case plus a summary of the numerical checks).

FOLDER LAYOUT
    <data>/cP/  cI/  cZ/  mix/      (default <data> = cases) each holding that run's CSVs

GLM OUTPUT NEEDED   (file <- recorder <- properties; in every case folder)
    Sub_Feeder.csv        <- rec_subfeeder (substation_meter) : measured_real_power, measured_real_energy
    house_meter_N.csv     <- rec_house_meter_N, N=1,2,3        : measured_real_power, measured_real_energy
    Optional, for the loss split by element (printed and saved in the summary):
    Before_Poletop_P.csv  <- rec_before_poletran (Node4)       : measured_real_power, measured_real_energy
    meter_pole.csv        <- rec_meter_pole                    : measured_real_power, measured_real_energy

RUN
    python plot8_source_to_service_comparison.py --data cases --out figures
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

CASES = {            # key: (label, colour, linestyle)  (different line styles so overlapping curves stay visible)
    "cP": ("Constant power", "tab:blue", "-"),
    "cI": ("Constant current", "tab:green", "--"),
    "cZ": ("Constant impedance", "tab:red", ":"),
    "mix": ("ZIP 40Z / 30I / 30P", "tab:purple", "-."),
}
HOUSES = (1, 2, 3)


def acc_kwh(df, name):
    """measured_real_energy accumulator in kWh, zeroed at the first sample (None if the column is absent)."""
    if name not in df.columns:
        return None
    e = real(df[name])
    return (e - e.iloc[0]) / 1000.0


def load_case(folder):
    d = Path(folder)
    sub = read_recorder(d / "Sub_Feeder.csv")
    p_sub = real(need(sub, "measured_real_power", "Sub_Feeder.csv", "rec_subfeeder"))
    e_sub = acc_kwh(sub, "measured_real_energy")
    p_h, e_h = {}, {}
    for n in HOUSES:
        f = f"house_meter_{n}.csv"
        hm = read_recorder(d / f)
        p_h[n] = real(need(hm, "measured_real_power", f, f"rec_house_meter_{n}"))
        e_h[n] = acc_kwh(hm, "measured_real_energy")
    opt = {}
    for tag, fname in (("node4", "Before_Poletop_P.csv"), ("pole", "meter_pole.csv")):
        if (d / fname).exists():
            df = read_recorder(d / fname)
            if "measured_real_power" in df.columns:
                opt[tag] = (real(df["measured_real_power"]), acc_kwh(df, "measured_real_energy"))

    idx = p_sub.index
    for n in HOUSES:
        idx = idx.intersection(p_h[n].index)
    for tag in opt:
        idx = idx.intersection(opt[tag][0].index)
    c = {"idx": idx, "dt_h": step_hours(idx), "p_sub": p_sub.loc[idx]}
    c["p_srv"] = sum(p_h[n].loc[idx] for n in HOUSES)
    c["loss"] = c["p_sub"] - c["p_srv"]
    have_e = e_sub is not None and all(e_h[n] is not None for n in HOUSES)
    if have_e:
        c["e_sub"] = e_sub.loc[idx] - e_sub.loc[idx].iloc[0]
        c["e_srv"] = sum(e_h[n].loc[idx] - e_h[n].loc[idx].iloc[0] for n in HOUSES)
        c["e_loss_wh"] = (c["e_sub"] - c["e_srv"]) * 1000.0
    c["opt"] = {t: (v[0].loc[idx], None if v[1] is None else v[1].loc[idx] - v[1].loc[idx].iloc[0]) for t, v in opt.items()}
    return c


def summarize(key, c):
    idx, dt_h, loss = c["idx"], c["dt_h"], c["loss"]
    r = {"case": key, "samples": len(idx),
         "peak_P_substation_kW": c["p_sub"].max() / 1e3, "time_peak_P_substation": c["p_sub"].idxmax(),
         "peak_P_services_kW": c["p_srv"].max() / 1e3, "time_peak_P_services": c["p_srv"].idxmax(),
         "peak_loss_W": loss.max(), "time_peak_loss": loss.idxmax(), "mean_loss_W": loss.mean(),
         "samples_with_negative_loss": int((loss < -1.0).sum()),
         "E_substation_sampled_kWh": c["p_sub"].sum() * dt_h / 1e3,
         "E_services_sampled_kWh": c["p_srv"].sum() * dt_h / 1e3}
    r["E_loss_sampled_kWh"] = r["E_substation_sampled_kWh"] - r["E_services_sampled_kWh"]
    if "e_sub" in c:
        r["E_substation_meter_kWh"] = c["e_sub"].iloc[-1]
        r["E_services_meter_kWh"] = c["e_srv"].iloc[-1]
        r["E_loss_meter_kWh"] = r["E_substation_meter_kWh"] - r["E_services_meter_kWh"]
        r["E_loss_pct_of_substation"] = 100.0 * r["E_loss_meter_kWh"] / r["E_substation_meter_kWh"]
    # loss split by element (needs the optional recorders)
    o = c["opt"]
    if "node4" in o and "pole" in o:
        p4, e4 = o["node4"]
        pp, ep = o["pole"]
        r["peak_loss_feeder_lines_W"] = (c["p_sub"] - p4).max()
        r["peak_loss_splitpole_W"] = (p4 - pp).max()
        r["peak_loss_service_drops_W"] = (pp - c["p_srv"]).max()
        if e4 is not None and ep is not None and "e_sub" in c:
            r["E_loss_feeder_lines_kWh"] = c["e_sub"].iloc[-1] - e4.iloc[-1]
            r["E_loss_splitpole_kWh"] = e4.iloc[-1] - ep.iloc[-1]
            r["E_loss_service_drops_kWh"] = ep.iloc[-1] - c["e_srv"].iloc[-1]
    return r


def draw(data, kind, out, show):
    if kind == "power":
        keys = list(data)
        top = {k: data[k]["p_sub"] / 1e3 for k in keys}
        mid = {k: data[k]["p_srv"] / 1e3 for k in keys}
        dif = {k: data[k]["loss"] for k in keys}
        titles = ["Power at substation_meter (secondary of substation_transformer)",
                  "Combined power at the three house meters (house_meter_1 + 2 + 3)",
                  "Difference: substation_meter minus house meters (branch, branch1, splitpole, tline_house_1/2/3)"]
        ylabels = ["Real power [kW]", "Real power [kW]", "Power loss [W]"]
        name = "source_to_service_power.png"
    else:
        keys = [k for k in data if "e_sub" in data[k]]
        if not keys:
            print("Energy figure skipped: no measured_real_energy in Sub_Feeder.csv / house_meter_N.csv "
                  "(add it to rec_subfeeder and rerun GridLAB-D).")
            return
        top = {k: data[k]["e_sub"] for k in keys}
        mid = {k: data[k]["e_srv"] for k in keys}
        dif = {k: data[k]["e_loss_wh"] for k in keys}
        titles = ["Accumulated energy at substation_meter (measured_real_energy)",
                  "Accumulated energy at the three house meters combined",
                  "Difference: substation_meter minus house meters (energy lost inside the boundary)"]
        ylabels = ["Energy [kWh]", "Energy [kWh]", "Energy loss [Wh]"]
        name = "source_to_service_energy.png"
    fig, ax = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
    for k in keys:
        label, col, ls = CASES[k]
        for x, series in zip(ax, (top, mid, dif)):
            x.plot(series[k].index, series[k], color=col, ls=ls, lw=1.5, label=label)
    for x, t, yl in zip(ax, titles, ylabels):
        x.set_title(t, loc="left", fontsize=10)
        x.set_ylabel(yl)
        time_axis(x)
    ax[2].axhline(0, color="gray", lw=0.7)
    ax[0].legend(loc="upper left", fontsize=8)
    ax[2].set_xlabel("Time (recorder timestamps)")
    plt.setp(ax[2].get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save(fig, out, name, show)


def main():
    a = parse_args(__doc__, default_data="cases")
    root, out = Path(a.data), Path(a.out)
    data = {}
    for key in CASES:
        if (root / key).is_dir():
            data[key] = load_case(root / key)
        else:
            print(f"NOTE: case folder {root / key} not found, skipping {key}")
    if not data:
        raise SystemExit(f"No case folders (cP, cI, cZ, mix) found under {root}.")

    # ---- CSV folder: one time series per case + the summary of numerical checks ----------------
    csv_dir = out / "source_to_service_csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, c in data.items():
        ts = pd.DataFrame({"P_substation_W": c["p_sub"], "P_services_W": c["p_srv"], "P_loss_W": c["loss"]})
        if "e_sub" in c:
            ts["E_substation_kWh"], ts["E_services_kWh"], ts["E_loss_Wh"] = c["e_sub"], c["e_srv"], c["e_loss_wh"]
        ts.index.name = "timestamp"
        ts.to_csv(csv_dir / f"source_to_service_{key}.csv", float_format="%.6f")
        rows.append(summarize(key, c))
    summary = pd.DataFrame(rows).set_index("case")
    summary.to_csv(csv_dir / "source_to_service_summary.csv", float_format="%.6f")
    print(f"CSV files written to {csv_dir}")

    pd.set_option("display.width", 250, "display.max_columns", 40)
    s = summary.copy()
    for c_ in [c for c in s.columns if c.startswith("time_")]:
        s[c_] = pd.to_datetime(s[c_]).dt.strftime("%H:%M")
    print("\nNumerical power and energy checks (boundary: substation_meter -> house meters)\n")
    print(s.T.to_string(float_format=lambda v: f"{v:,.4f}"))
    if (summary["samples_with_negative_loss"] > 0).any():
        print("\nWARNING: the substation power fell below the house power in some samples (negative loss). "
              "Check the meter boundary and the time alignment.")

    draw(data, "power", out, a.show)
    draw(data, "energy", out, a.show)
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
