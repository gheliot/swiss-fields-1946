"""Table of all runs in output/: best epoch, train-probe / val metrics at that epoch, test and 1946 metrics.

  python compare_runs.py [--md]

test = eval_test_hist_fixed.json (own masks), test_fields = eval_test_hist_fixed_fields.json (same field-only target
for every class scheme), 1946 = eval_1946.json (hand-corrected masks), each written by eval_split.py / eval_1946.py.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
KEYS = ["f1", "precision", "recall", "matched_iou", "field_iou"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true", help="markdown output")
    args = ap.parse_args()
    rows = []
    for run in sorted((HERE / "output").iterdir()):
        mf = run / "metrics.jsonl"
        if not mf.exists():
            continue
        recs = [json.loads(line) for line in mf.read_text().splitlines()]
        best = max(recs, key=lambda r: r.get("val_f1", -1))
        cfg = json.loads((run / "config.json").read_text())
        row = dict(run=run.name, scheme=cfg.get("class_scheme", "field_hedge"), curriculum=cfg.get("curriculum", "none"),
                   epochs=len(recs), best_epoch=best["epoch"])
        for pre in ["train", "val"]:
            for k in KEYS:
                row[f"{pre}_{k}"] = best.get(f"{pre}_{k}")
        for name, f in [("test", "eval_test_hist_fixed.json"), ("test_fields", "eval_test_hist_fixed_fields.json"),
                        ("1946", "eval_1946.json")]:
            if (run / f).exists():
                r = json.loads((run / f).read_text())
                for k in KEYS:
                    row[f"{name}_{k}"] = r[k]
        if "train_f1" not in best and (run / "eval_train_hist_fixed.json").exists():
            r = json.loads((run / "eval_train_hist_fixed.json").read_text())   # back-filled (whole train_3000)
            for k in KEYS:
                row[f"train_{k}"] = r[k]
        rows.append(row)
    df = pd.DataFrame(rows).set_index("run").T
    pd.set_option("display.float_format", "{:.4f}".format)
    print(df.to_markdown(floatfmt=".4f") if args.md else df.to_string())


if __name__ == "__main__":
    main()
