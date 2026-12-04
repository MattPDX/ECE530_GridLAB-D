"""PLOT 7 - Candidate transformer verification (loading, service voltage, overload duration).

PURPOSE
    Decides whether each candidate pole-top transformer passes the project criteria in ALL four ZIP cases:
      (1) transformer-input apparent power |S| stays at or below 100 % of nameplate for every 1-min sample,
      (2) every service voltage stays within 0.95-1.05 pu (voltage_12, line-to-line, 240 V base).
    It prints the project table (rating, case, peak loading, voltage limits, overload duration, pass/fail),
    the first limiting condition (case and timestamp) of any failing candidate, the smallest passing
    candidate, and whether it also meets your optional 25 % headroom (loading <= 80 %).

FOLDER LAYOUT   (the folder name sets the rating, so name it exactly like  25kVA  or  37.5kVA)
    <data>/15kVA/cP/  cI/  cZ/  mix/
    <data>/25kVA/cP/  cI/  cZ/  mix/
    Each case folder holds that run's CSVs. Put the run log there too (any *.log) so that a failed solve is
    reported as NON-CONVERGENT, separately from a confirmed violation.
        PowerShell:  gridlabd file.glm 2>&1 | Tee-Object run.log
    Optional: --baseline-kva 400 also treats <data>/cP, cI, cZ, mix (your original runs) as a 400 kVA candidate.

GLM OUTPUT NEEDED   (file <- recorder <- properties; in every case folder)
    Before_Poletop_P.csv <- rec_before_poletran (Node4) : measured_real_power, measured_reactive_power
    house_meter_N.csv    <- rec_house_meter_N, N=1,2,3  : voltage_12
    The GLM must set power_rating AND powerC_rating of PoleTop to the candidate rating for that folder.

RUN
    python plot7_candidate_verification.py --data cases --out figures

OUTPUT
    figures/plot7_candidate_verification.png   loading and voltage per candidate and ZIP case
    figures/plot7_load_duration.png            how long |S| sits above each rating (cP)
    figures/plot7_voltage_by_candidate.png     minimum service voltage per candidate (cP), zoomed
    figures/plot7_run_table.csv, figures/plot7_candidate_summary.csv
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

CASES = {            # key: (label, colour)
    "cP": ("Constant power", "tab:blue"),
    "cI": ("Constant current", "tab:green"),
    "cZ": ("Constant impedance", "tab:red"),
    "mix": ("ZIP 40Z / 30I / 30P", "tab:purple"),
}
HOUSES = (1, 2, 3)
V_BASE = 240.0
V_LO, V_HI = 0.95, 1.05
MARGIN_LOADING_PCT = 80.0          # 25 % headroom  <=>  loading <= 80 % of nameplate
RATING_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*kva\s*$", re.I)
LOG_KEYS = ("dgstrf", "FATAL", "ERROR", "did not converge", "failed to converge", "exec halted")


def find_candidates(root, baseline):
    cands = {}
    for d in sorted(root.iterdir()):
        m = RATING_RE.match(d.name) if d.is_dir() else None
        if m:
            cands[float(m.group(1))] = d
    if baseline is not None:
        cands[float(baseline)] = root
    return dict(sorted(cands.items()))


def scan_log(folder):
    """None = no log file, '' = log looks clean, otherwise the first offending line."""
    logs = sorted(Path(folder).glob("*.log"))
    if not logs:
        return None
    for lg in logs:
        with open(lg, encoding="utf-8", errors="replace") as f:
            for line in f:
                if any(k in line for k in LOG_KEYS):
                    return f"{lg.name}: {line.strip()[:110]}"
    return ""


def load_run(folder):
    run = {"folder": folder, "log": scan_log(folder)}
    try:
        n4 = read_recorder(folder / "Before_Poletop_P.csv")
        p = real(need(n4, "measured_real_power", "Before_Poletop_P.csv", "rec_before_poletran"))
        q = real(need(n4, "measured_reactive_power", "Before_Poletop_P.csv", "rec_before_poletran"))
        v = {}
        for n in HOUSES:
            f = f"house_meter_{n}.csv"
            v[n] = mag(need(read_recorder(folder / f), "voltage_12", f, f"rec_house_meter_{n}")) / V_BASE
    except SystemExit as e:
        run["error"] = str(e).splitlines()[0]
        return run
    idx = p.index.intersection(q.index)
    for n in HOUSES:
        idx = idx.intersection(v[n].index)
    vdf = pd.DataFrame({n: v[n].loc[idx] for n in HOUSES})
    bad = vdf < 0.5                                   # e.g. an uninitialised or collapsed sample
    run.update(idx=idx, s=np.hypot(p.loc[idx], q.loc[idx]), v=vdf.where(~bad),
               n_bad_v=int(bad.any(axis=1).sum()), rows=len(idx), dt_min=step_hours(idx) * 60.0)
    return run


def evaluate(rating, case, run, expected_rows):
    row = {"rating_kVA": rating, "case": case}
    if "error" in run:
        row.update(status="MISSING FILES", note=run["error"])
        return row
    if run["log"]:
        row.update(status="NON-CONVERGENT", note=run["log"])
        return row
    if run["rows"] < expected_rows:
        row.update(status="INCOMPLETE", note=f"{run['rows']} of {expected_rows} samples")
        return row
    s, vdf, dt = run["s"], run["v"], run["dt_min"]
    lim = rating * 1000.0
    exceed = s > lim * (1 + 1e-9)
    vmin_t = vdf.min(axis=1)
    t_vmin = vmin_t.idxmin()
    vviol = ((vdf < V_LO) | (vdf > V_HI)).any(axis=1)
    longest = 0
    if exceed.any():
        grp = (exceed != exceed.shift()).cumsum()
        runs_ = exceed.groupby(grp).agg(["first", "size"])
        longest = int(runs_.loc[runs_["first"], "size"].max())
    t_load = s.index[exceed.to_numpy()][0] if exceed.any() else pd.NaT
    t_volt = vdf.index[vviol.to_numpy()][0] if vviol.any() else pd.NaT
    firsts = [(t, why) for t, why in ((t_load, "loading > 100 %"), (t_volt, "voltage outside 0.95-1.05")) if pd.notna(t)]
    first_t, first_why = min(firsts) if firsts else (pd.NaT, "")
    fails = [name for name, f in (("loading", exceed.any()), ("voltage", vviol.any())) if f]
    row.update(
        status="PASS" if not fails else "FAIL (" + " + ".join(fails) + ")",
        peak_S_kVA=s.max() / 1e3, peak_loading_pct=100.0 * s.max() / lim, time_peak=s.idxmax(),
        V_min_pu=vmin_t.min(), time_V_min=t_vmin, house_V_min=int(vdf.loc[t_vmin].idxmin()),
        V_max_pu=vdf.max(axis=1).max(),
        overload_min=float(exceed.sum()) * dt, overload_events=int((exceed & ~exceed.shift(fill_value=False)).sum()),
        longest_overload_min=longest * dt, first_limit_time=first_t, first_limit_reason=first_why,
        note=("%d samples with |V| < 0.5 pu excluded" % run["n_bad_v"]) if run["n_bad_v"] else "")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="cases", help="folder containing the <N>kVA candidate folders")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--baseline-kva", type=float, default=None, help="also test <data>/cP,cI,cZ,mix as this rating")
    ap.add_argument("--expected-rows", type=int, default=None, help="samples a complete run has (default: longest run)")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    root, out = Path(a.data), Path(a.out)
    if not root.is_dir():
        raise SystemExit(f"Folder not found: {root}")
    cands = find_candidates(root, a.baseline_kva)
    if not cands:
        raise SystemExit(f"No candidate folders such as 25kVA found in {root}. See the header of this script.")
    print("Candidates found:", ", ".join(f"{r:g} kVA" for r in cands))

    runs = {}
    for rating, folder in cands.items():
        for key in CASES:
            runs[(rating, key)] = (load_run(folder / key) if (folder / key).is_dir()
                                   else {"error": f"case folder missing: {folder / key}", "log": None})
    ok_rows = [r["rows"] for r in runs.values() if "error" not in r]
    expected = a.expected_rows or (max(ok_rows) if ok_rows else 0)

    table = pd.DataFrame([evaluate(r, k, runs[(r, k)], expected) for (r, k) in runs])
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "plot7_run_table.csv", index=False)
    show = table.copy()
    for c in ("time_peak", "time_V_min", "first_limit_time"):
        if c in show:
            show[c] = pd.to_datetime(show[c]).dt.strftime("%m-%d %H:%M")
    cols = [c for c in ("rating_kVA", "case", "status", "peak_S_kVA", "peak_loading_pct", "time_peak", "V_min_pu",
                        "V_max_pu", "overload_min", "first_limit_time", "note") if c in show.columns]
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(f"\nExpected samples per run: {expected}.  Overload minutes = samples above rating x step.\n")
    print(show[cols].to_string(index=False, na_rep="", float_format=lambda x: f"{x:,.3f}"))

    # ---- one verdict per candidate -------------------------------------------------------
    summ = []
    for rating in cands:
        t = table[table["rating_kVA"] == rating]
        st = t["status"]
        confirmed = st.str.startswith("FAIL")
        if confirmed.any():
            verdict = "FAIL"
        elif st.isin(["NON-CONVERGENT"]).any():
            verdict = "NON-CONVERGENT (reported separately)"
        elif st.isin(["INCOMPLETE", "MISSING FILES"]).any():
            verdict = "INCOMPLETE"
        else:
            verdict = "PASS"
        done = t[t["status"].isin(["PASS"]) | confirmed]
        first = done.dropna(subset=["first_limit_time"]).sort_values("first_limit_time").head(1)
        peak = done["peak_loading_pct"].max() if len(done) else np.nan
        summ.append({
            "rating_kVA": rating, "verdict": verdict, "cases_ok": f"{int((st == 'PASS').sum())}/{len(CASES)}",
            "worst_case": done.loc[done["peak_loading_pct"].idxmax(), "case"] if len(done) else "",
            "max_loading_pct": peak, "operating_margin_pct": 100.0 - peak if peak == peak else np.nan,
            "V_min_pu": done["V_min_pu"].min() if len(done) else np.nan,
            "V_max_pu": done["V_max_pu"].max() if len(done) else np.nan,
            "max_overload_min": done["overload_min"].max() if len(done) else np.nan,
            "first_limit_case": first["case"].iloc[0] if len(first) else "",
            "first_limit_time": first["first_limit_time"].iloc[0] if len(first) else pd.NaT,
            "first_limit_reason": first["first_limit_reason"].iloc[0] if len(first) else "",
            "not_evaluated": ", ".join(f"{c}={s_}" for c, s_ in zip(t["case"], st)
                                       if s_ in ("NON-CONVERGENT", "INCOMPLETE", "MISSING FILES")),
            "meets_25pct_margin": bool(verdict == "PASS" and peak <= MARGIN_LOADING_PCT),
        })
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "plot7_candidate_summary.csv", index=False)
    s2 = summary.copy()
    s2["first_limit_time"] = pd.to_datetime(s2["first_limit_time"]).dt.strftime("%m-%d %H:%M")
    print("\nCandidate summary\n")
    print(s2.to_string(index=False, na_rep="", float_format=lambda x: f"{x:,.2f}"))

    passing = summary[summary["verdict"] == "PASS"]["rating_kVA"].tolist()
    print()
    if passing:
        best = min(passing)
        r = summary[summary["rating_kVA"] == best].iloc[0]
        print(f"SMALLEST PASSING CANDIDATE: {best:g} kVA  (peak loading {r['max_loading_pct']:.1f} % in {r['worst_case']}, "
              f"operating margin {r['operating_margin_pct']:.1f} %)")
        smaller = summary[summary["rating_kVA"] < best]
        if len(smaller):
            n = smaller.iloc[-1]
            print(f"NEXT SMALLER TESTED: {n['rating_kVA']:g} kVA -> {n['verdict']}; first limiting condition: "
                  f"{n['first_limit_reason']} in case {n['first_limit_case']} at {n['first_limit_time']}")
        else:
            print("No smaller candidate has been tested yet; test the next smaller size to confirm this is the smallest.")
        m = summary[(summary["meets_25pct_margin"])]["rating_kVA"].tolist()
        print(f"Smallest tested candidate meeting 25 % headroom (loading <= {MARGIN_LOADING_PCT:.0f} %): "
              + (f"{min(m):g} kVA" if m else "none of the tested candidates"))
    elif (summary["verdict"] == "FAIL").all():
        print("NO TESTED CANDIDATE PASSES. Report the evidence above and the limiting condition; do not change the criteria.")
    else:
        pend = summary[~summary["verdict"].isin(["PASS", "FAIL"])]
        print("NO CANDIDATE IS CONFIRMED PASSING YET. Runs that are incomplete or non-convergent are not counted as pass or fail: "
              + "; ".join(f"{r['rating_kVA']:g} kVA ({r['not_evaluated']})" for _, r in pend.iterrows()))

    # identical outputs across ratings usually mean the GLM rating did not change between runs
    cp = [(r, runs[(r, "cP")]) for r in cands if "error" not in runs[(r, "cP")]]
    for (r1, a1), (r2, a2) in zip(cp, cp[1:]):
        common = a1["v"].index.intersection(a2["v"].index)
        if len(common) and np.allclose(a1["v"].loc[common].to_numpy(), a2["v"].loc[common].to_numpy(), atol=1e-9, equal_nan=True):
            print(f"WARNING: cP voltages are identical for {r1:g} and {r2:g} kVA. Check that XFMR_KVA (power_rating and "
                  "powerC_rating) really changed between those runs.")

    # ---- Figure 1: loading and voltage per candidate -----------------------------------------
    n = len(cands)
    fig, ax = plt.subplots(n, 2, figsize=(14, 3.7 * n + 0.8), sharex=True, squeeze=False)
    for r, rating in enumerate(cands):
        top = 110.0
        for key, (label, col) in CASES.items():
            run = runs[(rating, key)]
            stat = table[(table["rating_kVA"] == rating) & (table["case"] == key)]["status"].iloc[0]
            if stat in ("MISSING FILES", "NON-CONVERGENT", "INCOMPLETE"):
                ax[r, 0].text(0.01, 0.92 - 0.1 * list(CASES).index(key), f"{key}: {stat}", transform=ax[r, 0].transAxes,
                              color=col, fontsize=8, va="top")
                continue
            pct = 100.0 * run["s"] / (rating * 1000.0)
            top = max(top, 1.35 * float(pct.max()))
            ax[r, 0].plot(pct.index, pct, color=col, lw=1.1, label=label)
            over = pct[pct > 100.0 + 1e-7]
            if len(over):
                ax[r, 0].plot(over.index[0], over.iloc[0], "kv", ms=7)
            ax[r, 1].plot(run["v"].index, run["v"].min(axis=1), color=col, lw=1.1, label=f"{label} (min)")
            ax[r, 1].plot(run["v"].index, run["v"].max(axis=1), color=col, lw=0.8, ls=":")
        ax[r, 0].axhline(100, color="red", ls="--", lw=1.2, label="100 % nameplate")
        ax[r, 0].axhline(MARGIN_LOADING_PCT, color="gray", ls=":", lw=1, label="80 % (25 % headroom)")
        ax[r, 0].set_ylabel(f"{rating:g} kVA\n|S| / rating [%]")
        ax[r, 0].set_ylim(0, top)
        ax[r, 0].legend(loc="upper center", fontsize=7, ncol=3)
        ax[r, 1].axhline(V_LO, color="red", ls="--", lw=1.2, label="0.95 / 1.05 pu limits")
        ax[r, 1].axhline(V_HI, color="red", ls="--", lw=1.2)
        ax[r, 1].set_ylim(0.94, 1.06)
        ax[r, 1].set_ylabel("Service voltage [pu of 240 V, L-L]")
        ax[r, 1].legend(loc="lower right", fontsize=7)
        for x in (ax[r, 0], ax[r, 1]):
            time_axis(x)
    ax[0, 0].set_title("Transformer-input loading (triangle = first sample above 100 %)")
    ax[0, 1].set_title("Service voltage, min (solid) and max (dotted) over the 3 houses")
    for x in ax[-1]:
        x.set_xlabel("Time (recorder timestamps)")
        plt.setp(x.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save(fig, out, "plot7_candidate_verification.png", a.show)

    # ---- Figure 2: load-duration curve of |S| with each rating ----------------------------------
    ref = next((runs[(r, "cP")] for r in cands if "error" not in runs[(r, "cP")]), None)
    if ref is not None:
        srt = np.sort(ref["s"].to_numpy())[::-1] / 1e3
        pct_t = np.linspace(0, 100, len(srt))
        fig, x = plt.subplots(figsize=(9, 5))
        x.plot(pct_t, srt, color="tab:blue", label="|S| at transformer input (cP)")
        for rating in cands:
            if rating * 1000.0 < ref["s"].max() * 1.6:
                above = 100.0 * float((ref["s"] > rating * 1000.0).mean())
                x.axhline(rating, ls="--", lw=1, label=f"{rating:g} kVA  ({above:.1f} % of samples above)")
        x.set_xlabel("Percentage of the day at or above this |S| [%]")
        x.set_ylabel("Apparent power [kVA]")
        x.set_title("Load-duration curve of transformer-input |S| vs. candidate ratings")
        x.grid(True, alpha=0.3)
        x.legend(fontsize=8)
        fig.tight_layout()
        save(fig, out, "plot7_load_duration.png", a.show)

    # ---- Figure 3: minimum service voltage by candidate (cP), zoomed -------------------------------
    fig, x = plt.subplots(figsize=(10, 4.5))
    for rating in cands:
        run = runs[(rating, "cP")]
        if "error" in run or run.get("log"):
            continue
        x.plot(run["v"].index, run["v"].min(axis=1), lw=1.1, label=f"{rating:g} kVA")
    x.set_ylabel("Minimum service voltage [pu of 240 V, L-L]")
    x.set_xlabel("Time (recorder timestamps)")
    x.set_title("A smaller candidate lowers the service voltage (cP case, zoomed)")
    x.legend(fontsize=8)
    time_axis(x)
    plt.setp(x.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save(fig, out, "plot7_voltage_by_candidate.png", a.show)
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
