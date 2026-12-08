#!/usr/bin/env python3
"""Assemble paper-ready tables/plots into results/paper_tables_draft/.

Does NOT modify ACCESS2026_qin/access.tex. Manual paste later if needed.

Usage
-----
    python write_paper_tables_draft.py
"""

from __future__ import annotations

import os
import shutil

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DRAFT = os.path.join(_SCRIPT_DIR, "results", "paper_tables_draft")
TABLE_I_DIR = os.path.join(_SCRIPT_DIR, "results", "extended_8object_tables_ranking_sh")
DATA_EFF_DIR = os.path.join(_SCRIPT_DIR, "results", "data_efficiency_multistep")


def _copy_if(src: str, dst_name: str) -> bool:
    if not os.path.isfile(src):
        print(f"[MISS] {src}")
        return False
    shutil.copy2(src, os.path.join(DRAFT, dst_name))
    print(f"[OK] {dst_name}")
    return True


def main():
    os.makedirs(DRAFT, exist_ok=True)
    readme = os.path.join(DRAFT, "README.md")
    with open(readme, "w") as f:
        f.write(
            "# Paper tables draft (do not auto-edit access.tex)\n\n"
            "Artifacts for the ranking-EBM / generator-view rework.\n\n"
            "## Protocol (joint multistep)\n"
            "- 50 multi-step pose pairs per object (all available on disk; "
            "paper text said 100).\n"
            "- N_max=5, K_top in {10,50} (primary report @50), K_opt/iterations=10.\n"
            "- Grasp candidates=200. Hard check only (no energy threshold h).\n"
            "- Matched offline budgets {1k,5k,10k,20k}; FS stable counts aligned "
            "with EBM training pickles.\n\n"
            "## Contents\n"
            "- `table_I_sh.tex` / `table_I_resampled.tex` / `table_I_summary.csv`: "
            "one-step hard-check S.H.\n"
            "- `summary.csv` / `table_data_efficiency.tex`: data-efficiency curve "
            "(N_ver / S_mp@K / E.L. / time).\n"
            "- `table_multistep_paper.tex` / `multistep_paper_summary.csv`: "
            "paper Multi-Step Search table at budget=10k "
            "(E.L. / S.H. / E.T. / D.H. / D.T.).\n"
            "- `storage_10k.csv`: EBM checkpoint vs graph pickle sizes.\n"
            "- `seed_quality_vs_data.pdf` / `seed_success_vs_budget.pdf`: "
            "EBM vs graph curves.\n\n"
            "## Notes\n"
            "- Paste into `ACCESS2026_qin/access.tex` manually when ready.\n"
            "- Do not use pre-align / 10-pair backup CSVs for final numbers.\n"
        )
    print(f"[OK] README.md → {readme}")

    _copy_if(
        os.path.join(TABLE_I_DIR, "table_I_8objects.tex"),
        "table_I_sh.tex",
    )
    _copy_if(
        os.path.join(TABLE_I_DIR, "table_I_resampled.tex"),
        "table_I_resampled.tex",
    )
    _copy_if(
        os.path.join(TABLE_I_DIR, "table_I_8objects_summary.csv"),
        "table_I_summary.csv",
    )
    for name in (
        "summary.csv",
        "table_data_efficiency.tex",
        "table_multistep_paper.tex",
        "multistep_paper_summary.csv",
        "storage_10k.csv",
        "seed_quality_vs_data.pdf",
        "seed_success_vs_budget.pdf",
    ):
        _copy_if(os.path.join(DATA_EFF_DIR, name), name)
    print(f"[DONE] draft dir: {DRAFT}")


if __name__ == "__main__":
    main()
