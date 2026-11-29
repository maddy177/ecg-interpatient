"""Run the experiment from a clean session.

    python -m src.run_experiment --stage cv                 # patient-wise cross-validation on the 22 development patients
    python -m src.run_experiment --stage final              # the final test: run ONCE
    python -m src.run_experiment --stage cv --quick         # tiny run, only to check that the pipeline works
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from src.config import load_config
from src.data import DS1, DS2, build_pool_rr, download_mitdb, make_relative
from src.engine import predict, train_model
from src.metrics import report


def make_normaliser(F_train):
    """Scale timing features using the TRAINING patients only."""
    mu, sd = F_train.mean(0), F_train.std(0) + 1e-6
    return lambda A: np.clip((A - mu) / sd, -5, 5).astype(np.float32)


def f1_nsv(y, pred):
    """F1 for classes N, S, V (F and Q have too few beats to judge fairly)."""
    return f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)


def timing_only_predict(F_train, y_train, F_test):
    clf = HistGradientBoostingClassifier(class_weight="balanced", max_iter=150, random_state=0)
    clf.fit(F_train, y_train)
    return clf.predict(F_test)


def summarise(y, preds):
    """preds: {method name: predicted labels} -> {method name: numbers}."""
    out = {}
    for name, p in preds.items():
        f1 = f1_nsv(y, p)
        out[name] = {"accuracy": round(float((p == y).mean()), 4),
                     "f1_N": round(float(f1[0]), 4), "f1_S": round(float(f1[1]), 4),
                     "f1_V": round(float(f1[2]), 4), "mean_f1_nsv": round(float(f1.mean()), 4)}
    return out


def print_table(title, summary):
    print(f"\n=== {title} ===")
    print(f"{'method':<24}{'accuracy':>9}{'F1 N':>8}{'F1 S':>8}{'F1 V':>8}{'mean':>8}")
    for name, r in summary.items():
        print(f"{name:<24}{r['accuracy']:>9.3f}{r['f1_N']:>8.3f}{r['f1_S']:>8.3f}{r['f1_V']:>8.3f}{r['mean_f1_nsv']:>8.3f}")


def run_cv(cfg, dev_records, out_dir):
    X, y, ids, F = build_pool_rr(dev_records, cfg["data"]["data_dir"])
    X_rel = make_relative(X, ids)                      # each patient's own typical beat removed; no labels used
    print(f"development pool: {X.shape[0]} beats, {len(set(ids.tolist()))} patients")

    gkf = GroupKFold(n_splits=cfg["cv"]["n_splits"])
    preds = {"always N": np.zeros_like(y),
             "timing only": np.zeros_like(y),
             "CNN+timing+relative": np.zeros_like(y)}
    fold_accuracy = []

    for k, (tr, te) in enumerate(gkf.split(X, y, groups=ids), start=1):
        t0 = time.time()
        norm = make_normaliser(F[tr])
        model = train_model(X_rel[tr], norm(F[tr]), y[tr], cfg, seed=cfg["seed"])
        preds["CNN+timing+relative"][te] = predict(model, X_rel[te], norm(F[te])).argmax(1).numpy()
        preds["timing only"][te] = timing_only_predict(F[tr], y[tr], F[te])
        acc = float((preds["CNN+timing+relative"][te] == y[te]).mean())
        fold_accuracy.append(round(acc, 4))
        held = sorted(set(ids[te].tolist()))
        print(f"fold {k}: held-out patients {held}   accuracy {acc:.3f}   [{time.time() - t0:.0f}s]")

    summary = summarise(y, preds)
    print_table("patient-wise cross-validation (development patients only)", summary)
    result = {"summary": summary, "fold_accuracy_of_final_method": fold_accuracy}
    (out_dir / "cv_results.json").write_text(json.dumps(result, indent=2))
    print(f"\nsaved {out_dir / 'cv_results.json'}")


def run_final(cfg, dev_records, test_records, out_dir, force, quick):
    marker = out_dir / "final_test.json"
    if marker.exists() and not force:
        raise SystemExit(f"{marker} already exists: the test set has been evaluated. Evaluating it again and "
                         "then choosing what to keep would ruin it as a test. Use --force only for a documented re-run.")

    data_dir = cfg["data"]["data_dir"]
    X, y, ids, F = build_pool_rr(dev_records, data_dir)
    X_rel = make_relative(X, ids)
    Xt, yt, idt, Ft = build_pool_rr(test_records, data_dir)
    Xt_rel = make_relative(Xt, idt)                    # each TEST patient's own typical beat, no labels used
    print(f"train: {len(y)} beats / {len(set(ids.tolist()))} patients    "
          f"test: {len(yt)} beats / {len(set(idt.tolist()))} patients")

    norm = make_normaliser(F)
    seeds = cfg["train"]["seeds"]
    test_preds = []
    for s in seeds:
        t0 = time.time()
        model = train_model(X_rel, norm(F), y, cfg, seed=s)
        test_preds.append(predict(model, Xt_rel, norm(Ft)).argmax(1).numpy())
        print(f"seed {s} done [{time.time() - t0:.0f}s]")

    per_seed = np.array([f1_nsv(yt, p) for p in test_preds])
    summary = summarise(yt, {"always N": np.zeros_like(yt),
                             "timing only": timing_only_predict(F, y, Ft),
                             f"CNN+timing+relative (seed {seeds[0]})": test_preds[0]})
    # for the final method, report the average F1 over seeds
    final_key = f"CNN+timing+relative (seed {seeds[0]})"
    summary[final_key]["f1_N"], summary[final_key]["f1_S"], summary[final_key]["f1_V"] = [round(float(v), 4) for v in per_seed.mean(0)]
    summary[final_key]["mean_f1_nsv"] = round(float(per_seed.mean()), 4)

    print_table(f"FINAL TEST ({len(set(idt.tolist()))} unseen patients; CNN row F1 values are averaged over seeds)", summary)
    report(yt, test_preds[0], f"FINAL TEST, seed {seeds[0]}")

    per_patient = {int(p): round(float((test_preds[0][idt == p] == yt[idt == p]).mean()), 3)
                   for p in sorted(set(idt.tolist()))}
    print("\naccuracy per test patient:", per_patient)

    result = {"summary": summary, "f1_nsv_per_seed": per_seed.round(4).tolist(),
              "accuracy_per_test_patient": per_patient}
    if not quick:
        marker.write_text(json.dumps(result, indent=2))
        print(f"\nsaved {marker}  (this file now blocks accidental re-runs)")
    else:
        (out_dir / "final_test_quick.json").write_text(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.yaml")
    ap.add_argument("--stage", choices=["cv", "final"], required=True)
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline; results are meaningless")
    ap.add_argument("--force", action="store_true", help="re-run the final test (document why!)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dev, test, out_dir = DS1, DS2, Path("results")
    if args.quick:
        dev, test, out_dir = DS1[:6], DS2[:3], Path("results/quick")
        cfg["train"]["epochs"], cfg["train"]["seeds"], cfg["cv"]["n_splits"] = 1, [0], 3
        print("QUICK MODE: tiny run, results are meaningless.")
    out_dir.mkdir(parents=True, exist_ok=True)

    download_mitdb(cfg["data"]["data_dir"])
    if args.stage == "cv":
        run_cv(cfg, dev, out_dir)
    else:
        run_final(cfg, dev, test, out_dir, args.force, args.quick)


if __name__ == "__main__":
    main()