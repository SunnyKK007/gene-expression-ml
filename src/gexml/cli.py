"""Command line.

    gexml download | prepare          fetch CuMiDa CSVs, build parquet + GEO-checked labels
    gexml benchmark                   repeated grouped nested CV for all models and datasets
    gexml leakage | audit | signature | external
    gexml report                      results/RESULTS.md and figures
    gexml all                         everything above, in order
    gexml train --datasets X --model logreg      save a final model to models/
    gexml predict MODEL.joblib SAMPLES.csv       score new samples
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
import sklearn

from . import __version__, data
from .config import PATHS, ROOT, Config, load_config
from .stats import corrected_ttest, holm

log = logging.getLogger("gexml")
PRIMARY = "logreg"  # pre-specified reference model for significance tests


def _save(name: str, obj) -> None:
    PATHS.results.mkdir(exist_ok=True)
    (PATHS.results / name).write_text(json.dumps(obj, indent=1) + "\n")


def _git() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    # Tracked source/config changes only; generated results and cached annotations do not count.
    status = run("status", "--porcelain", "--untracked-files=no", "--", ".", ":!results", ":!data/probe_symbols.json")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status)}


def provenance(cfg: Config, config_path: Path, commands: list[str], seconds: float) -> dict:
    manifest = json.loads(PATHS.manifest.read_text()) if PATHS.manifest.exists() else {}
    cfg_path = config_path.resolve()
    return {
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commands": commands,
        "seconds": round(seconds, 1),
        "gexml": __version__,
        "git": _git(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
        "config_file": str(cfg_path.relative_to(ROOT)) if cfg_path.is_relative_to(ROOT) else str(cfg_path),
        "config": cfg.__dict__,
        "data_sha256": {k: v.get("processed_sha256") for k, v in manifest.items()},
    }


def compare(fold_scores: dict[str, list[float]], test_frac: float) -> dict:
    """Pre-specified PRIMARY model vs every other model: corrected t-test, Holm-adjusted."""
    if PRIMARY not in fold_scores:
        return {}
    raw, diffs = {}, {}
    for m, s in fold_scores.items():
        if m != PRIMARY:
            diffs[m], raw[m] = corrected_ttest(fold_scores[PRIMARY], s, test_frac)
    adj = holm(raw)
    return {m: {"mean_diff": diffs[m], "p": raw[m], "p_holm": adj[m]} for m in raw}


def benchmark(cfg: Config) -> None:
    from .evaluate import nested_cv

    bench, preds, sel = {}, {}, {}
    for name in cfg.datasets:
        d = data.load(name)
        bench[name], preds[name], sel[name] = {}, {"y": list(d.y), "samples": list(d.X.index)}, {}
        for m in cfg.models:
            t = time.time()
            r = nested_cv(d, m, cfg)
            bench[name][m] = {
                "summary": r.summary, "repeats": r.repeats, "fold_balanced_accuracy": r.fold_balanced_accuracy,
                "ci95_balanced_accuracy_repeat0": r.ci95_balanced_accuracy_repeat0,
                "best_params": r.best_params, "classes": r.classes, "seconds": round(time.time() - t, 1),
            }
            preds[name][m] = {"pred": r.oof_pred, "proba": r.oof_proba, "classes": r.classes}
            sel[name][m] = r.selected
            s = r.summary["balanced_accuracy"]
            log.info("%-18s %-14s bal_acc=%.3f +/- %.3f auc=%.3f (%.0fs)", name, m, s["mean"], s["sd"],
                     r.summary["auc_ovr"]["mean"], time.time() - t)
        bench[name]["_comparisons"] = compare(
            {m: v["fold_balanced_accuracy"] for m, v in bench[name].items()}, 1 / cfg.outer_folds)
    _save("benchmark.json", bench)
    _save("oof_predictions.json", preds)
    _save("selected_genes_per_fold.json", sel)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="gexml", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["download", "prepare", "benchmark", "leakage", "audit", "signature",
                                        "external", "report", "all", "train", "predict"])
    ap.add_argument("paths", nargs="*", help="predict: MODEL.joblib SAMPLES.csv")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "default.toml")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--model", default="logreg", help="train: which model to fit")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("-o", "--output", type=Path, help="predict: write CSV here instead of stdout")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(a.config)
    over = {k: v for k, v in {"datasets": a.datasets, "models": a.models, "repeats": a.repeats,
                              "seed": a.seed}.items() if v is not None}
    cfg = Config(**{**cfg.__dict__, **over})
    all_data = list(dict.fromkeys(cfg.datasets + list(cfg.external.values())))

    t0 = time.time()
    steps = ["download", "prepare", "benchmark", "leakage", "audit", "signature", "external", "report"]
    for c in (steps if a.command == "all" else [a.command]):
        log.info("== %s", c)
        if c == "download":
            for n in all_data:
                data.download(n)
        elif c == "prepare":
            for n in sorted(all_data, key=lambda n: data.DATASETS[n].probes_from is not None):
                data.prepare(n)
        elif c == "benchmark":
            benchmark(cfg)
        elif c == "leakage":
            from .leakage import experiment
            _save("leakage.json", {n: experiment(data.load(n), cfg) for n in cfg.datasets})
        elif c == "audit":
            from .audit import audit
            _save("label_audit.json", {n: audit(n, cfg) for n in ("Renal_GSE53757", "Leukemia_GSE28497")
                                       if n in cfg.datasets})
        elif c == "signature":
            from .signature import stability
            _save("signatures.json", {n: stability(data.load(n), cfg) for n in cfg.datasets})
        elif c == "external":
            from .external import run
            _save("external_validation.json", run(cfg))
        elif c == "report":
            if a.command == "all":  # the report reads run.json, so write provenance first
                _save("run.json", provenance(cfg, a.config, [a.command], time.time() - t0))
            from .report import write_report
            log.info("wrote %s", write_report())
        elif c == "train":
            from .model_io import train
            for n in cfg.datasets:
                log.info("saved %s", train(n, cfg, a.model))
        elif c == "predict":
            from .model_io import predict
            if len(a.paths) != 2:
                ap.error("predict needs MODEL.joblib and SAMPLES.csv")
            out = predict(Path(a.paths[0]), Path(a.paths[1]))
            if a.output:
                out.to_csv(a.output)
            else:
                print(out.to_csv())
    if a.command == "benchmark":
        _save("run.json", provenance(cfg, a.config, [a.command], time.time() - t0))


if __name__ == "__main__":
    main()
