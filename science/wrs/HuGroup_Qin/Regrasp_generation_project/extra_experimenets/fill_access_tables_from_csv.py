#!/usr/bin/env python3
"""Fill ACCESS2026_qin/access.tex Table I / Res / data-efficiency placeholders from CSVs.

Usage
-----
    python fill_access_tables_from_csv.py \\
        --tableI_summary results/extended_8object_tables_ranking_sh/table_I_8objects_summary.csv \\
        --data_eff_summary results/data_efficiency_multistep/summary.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEX_PATH = os.path.join(
    os.path.dirname(_SCRIPT_DIR), "ACCESS2026_qin", "access.tex"
)

OBJ_ABBR = {
    "bottle": "Bt",
    "bunny_lowpoly": "Bn",
    "mug": "M",
    "big_screwer": "P",
    "cracker_box": "Cb",
    "pitcher": "Pi",
    "chips_can": "Cc",
    "power_drill": "Pd",
}
METHOD_MAP = {
    "Jseq": "Jseq",
    "Jseq_plus": "Jseq_plus",
    "Jseq_h": "Jseq_h",
    "Usn": "Usn",
}


def _load_csv(path):
    if not path or not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _fmt(v, bold=False):
    try:
        fv = float(v)
        if fv != fv:  # NaN
            return "--"
        s = f"{fv:.1f}"
    except (TypeError, ValueError):
        return "--"
    return r"\limebox{" + s + "}" if bold else s


def build_tableI_block(summary_rows, methods=("Jseq", "Jseq_plus", "Jseq_h"),
                       ktops=(100, 50, 10)):
    lookup = {}
    for r in summary_rows:
        lookup[(r["object"], r["method"], int(float(r["ktop"])))] = float(r["sv_mean"])

    left = ["bottle", "mug", "cracker_box", "chips_can"]
    right = ["bunny_lowpoly", "big_screwer", "pitcher", "power_drill"]
    lines = []
    for lo, ro in zip(left, right):
        for i, k in enumerate(ktops):
            lvals = [lookup.get((lo, m, k), float("nan")) for m in methods]
            rvals = [lookup.get((ro, m, k), float("nan")) for m in methods]
            lbest = max([v for v in lvals if v == v], default=float("nan"))
            rbest = max([v for v in rvals if v == v], default=float("nan"))
            lcells = [_fmt(v, bold=(v == v and abs(v - lbest) < 1e-9)) for v in lvals]
            rcells = [_fmt(v, bold=(v == v and abs(v - rbest) < 1e-9)) for v in rvals]
            if i == 0:
                lines.append(
                    rf"\multirow{{3}}{{*}}{{{OBJ_ABBR[lo]}}} & {k} & "
                    + " & ".join(lcells)
                    + rf" & \multirow{{3}}{{*}}{{{OBJ_ABBR[ro]}}} & {k} & "
                    + " & ".join(rcells) + r" \\"
                )
            else:
                lines.append(
                    f"& {k} & " + " & ".join(lcells)
                    + f" & & {k} & " + " & ".join(rcells) + r" \\"
                )
        lines.append(r"\midrule")
    # Caller already has a trailing \bottomrule in the tex template; do not emit one.
    if lines and lines[-1] == r"\midrule":
        lines.pop()
    return "\n".join(lines)


def build_res_block(summary_rows, ktops=(100, 50, 10)):
    lookup = {}
    for r in summary_rows:
        if r["method"] != "Usn":
            continue
        lookup[(r["object"], int(float(r["ktop"])))] = float(r["sv_mean"])
    left = ["bottle", "mug", "cracker_box", "chips_can"]
    right = ["bunny_lowpoly", "big_screwer", "pitcher", "power_drill"]
    lines = []
    for lo, ro in zip(left, right):
        for i, k in enumerate(ktops):
            lv = lookup.get((lo, k), float("nan"))
            rv = lookup.get((ro, k), float("nan"))
            if i == 0:
                lines.append(
                    rf"\multirow{{3}}{{*}}{{{OBJ_ABBR[lo]}}} & {k} & {_fmt(lv)}"
                    rf" & \multirow{{3}}{{*}}{{{OBJ_ABBR[ro]}}} & {k} & {_fmt(rv)} \\"
                )
            else:
                lines.append(f"& {k} & {_fmt(lv)} & & {k} & {_fmt(rv)} \\\\")
        lines.append(r"\midrule")
    # Caller already has a trailing \bottomrule in the tex template; do not emit one.
    if lines and lines[-1] == r"\midrule":
        lines.pop()
    return "\n".join(lines)


def build_data_eff_block(summary_rows):
    """Aggregate summary.csv across objects into the paper table body."""
    from collections import defaultdict

    def _mean(vals):
        vals = [float(v) for v in vals if v not in ("", None)]
        vals = [v for v in vals if v == v]
        return sum(vals) / len(vals) if vals else float("nan")

    g50, g10 = defaultdict(list), defaultdict(list)
    for r in summary_rows:
        key = (r["method"], int(float(r["budget"])))
        if int(float(r["ktop"])) == 50:
            g50[key].append(r)
        elif int(float(r["ktop"])) == 10:
            g10[key].append(r)

    order = [
        ("graph", 1000, "Discrete graph", "1k grid poses"),
        ("graph", 5000, "Discrete graph", "5k grid poses"),
        ("graph", 10000, "Discrete graph", "10k grid poses"),
        ("graph", 20000, "Discrete graph", "20k grid poses"),
        ("ebm", 1000, "EBM", "1k training samples"),
        ("ebm", 5000, "EBM", "5k training samples"),
        ("ebm", 10000, "EBM", "10k training samples"),
        ("ebm", 20000, "EBM", "20k training samples"),
    ]
    lines = []
    for i, (method, budget, mlab, blab) in enumerate(order):
        rows50 = g50.get((method, budget), [])
        rows10 = g10.get((method, budget), [])
        if not rows50:
            lines.append(f"{mlab} & {blab} & -- & -- & -- & -- \\\\")
        else:
            n_ver = _mean([r["n_ver_mean"] for r in rows50])
            s50 = _mean([r["s_mp_mean"] for r in rows50])
            el = _mean([r["el_mean"] for r in rows50 if r.get("el_mean") not in ("", None)])
            s10 = _mean([r["s_mp_mean"] for r in rows10]) if rows10 else float("nan")
            el_s = f"{el:.2f}" if el == el else "--"
            s10_s = f"{s10:.1f}" if s10 == s10 else "--"
            lines.append(
                f"{mlab} & {blab} & {n_ver:.2f} & {s10_s} & {s50:.1f} & {el_s} \\\\"
            )
        if method == "graph" and budget == 20000:
            lines.append(r"\midrule")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default=TEX_PATH)
    ap.add_argument("--tableI_summary", default="")
    ap.add_argument("--data_eff_summary", default="")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    tex = open(args.tex).read()
    changed = False

    if args.tableI_summary:
        rows = _load_csv(args.tableI_summary)
        block = build_tableI_block(rows)
        # Replace body between first \midrule after tab_one_step_exp and \bottomrule
        pat = (
            r"(\\label\{tab_one_step_exp\}.*?\\midrule\n)"
            r"(.*?)"
            r"(\\bottomrule)"
        )
        m = re.search(pat, tex, flags=re.S)
        if m:
            tex = tex[: m.start(2)] + block + "\n" + tex[m.start(3) :]
            changed = True
            print("[OK] filled tab_one_step_exp")
        else:
            print("[WARN] could not locate tab_one_step_exp body")

        res_block = build_res_block(rows)
        pat2 = (
            r"(\\label\{tab_resampled_grasps\}.*?\\midrule\n)"
            r"(.*?)"
            r"(\\bottomrule)"
        )
        m2 = re.search(pat2, tex, flags=re.S)
        if m2:
            tex = tex[: m2.start(2)] + res_block + "\n" + tex[m2.start(3) :]
            changed = True
            print("[OK] filled tab_resampled_grasps")

    if args.data_eff_summary:
        snippet = os.path.join(
            os.path.dirname(args.data_eff_summary), "table_data_efficiency.tex"
        )
        body = None
        if os.path.isfile(snippet):
            snip = open(snippet).read()
            # Extract rows between first \midrule and \bottomrule
            m = re.search(r"\\midrule\n(.*?)\\bottomrule", snip, flags=re.S)
            if m:
                body = m.group(1).rstrip() + "\n"
                print(f"[INFO] using snippet body from {snippet}")
        if body is None:
            rows = _load_csv(args.data_eff_summary)
            body = build_data_eff_block(rows)
        pat3 = (
            r"(\\label\{tab_extended_multi_step_response\}.*?\\midrule\n)"
            r"(.*?)"
            r"(\\bottomrule)"
        )
        m3 = re.search(pat3, tex, flags=re.S)
        if m3 and body:
            tex = tex[: m3.start(2)] + body + tex[m3.start(3) :]
            changed = True
            print("[OK] filled tab_extended_multi_step_response")
        else:
            print("[WARN] could not locate tab_extended_multi_step_response body")

    if changed and not args.dry_run:
        with open(args.tex, "w") as f:
            f.write(tex)
        print(f"[DONE] updated {args.tex}")
    elif args.dry_run:
        print("[DRY] no write")


if __name__ == "__main__":
    main()
