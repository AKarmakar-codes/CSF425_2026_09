"""Plot ONLY real measured records from training histories and evaluation JSONs.

Never fabricates points, sweeps, or ablation rows. Reports unavailable inputs explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import pickle
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf")


def resolve_path(value: str | Path) -> Path:
    p = Path(value).expanduser()
    if p.is_absolute():
        return p
    if (Path.cwd() / p).exists():
        return (Path.cwd() / p).resolve()
    if (REPO_ROOT / p).exists():
        return (REPO_ROOT / p).resolve()
    return (Path.cwd() / p).resolve()


def number(val: Any) -> float | None:
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


class MetadataUnpickler(pickle.Unpickler):
    def persistent_load(self, _pid: Any) -> None:
        return None

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict
            return OrderedDict
        if module == "torch._utils" and name in {"_rebuild_tensor_v2", "_rebuild_tensor"}:
            return lambda *args, **kwargs: None
        if module == "torch" and name.endswith("Storage"):
            return type(name, (), {})
        raise pickle.UnpicklingError(f"Unsupported global {module}.{name}")


def load_ckpt_meta(path: Path) -> dict[str, Any]:
    try:
        import torch
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        with zipfile.ZipFile(path) as zf:
            members = [n for n in zf.namelist() if n.endswith("data.pkl")]
            with zf.open(members[0]) as st:
                return MetadataUnpickler(st).load()


def add_row(runs: dict[str, dict[str, Any]], name: str, row: dict[str, Any]) -> None:
    ep = number(row.get("epoch"))
    if ep is None:
        return
    r = runs.setdefault(name, {"records": {}, "params_inference": None, "sources": set()})
    rec = r["records"].setdefault(int(ep), {})
    for k, v in row.items():
        if k == "epoch" or v is None:
            continue
        if (nv := number(v)) is not None:
            rec[k] = nv
        elif isinstance(v, dict):
            for mk, mv in v.items():
                if (mnv := number(mv)) is not None:
                    rec[f"val_{mk}"] = mnv


def load_sources(paths: list[Path]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    runs: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for p in paths:
        try:
            if p.is_dir():
                for child in sorted(p.glob("*_history.json")) + sorted(p.glob("best_run*.ckpt")) + sorted(p.glob("run*_stats.json")):
                    sub, err = load_sources([child])
                    errors.extend(err)
                    for k, v in sub.items():
                        dst = runs.setdefault(k, {"records": {}, "params_inference": None, "sources": set()})
                        dst["params_inference"] = v["params_inference"] or dst["params_inference"]
                        dst["sources"] |= v["sources"]
                        for ep, row in v["records"].items():
                            dst["records"].setdefault(ep, {}).update(row)
                continue
            if p.suffix == ".json":
                data = json.loads(p.read_text())
                name = p.stem.replace("_history", "").replace("_stats", "")
                if isinstance(data, list):
                    for row in data:
                        if isinstance(row, dict):
                            add_row(runs, name, row)
                elif isinstance(data, dict):
                    name = str(data.get("run_name") or name)
                    if (pi := number(data.get("params_inference"))) is not None:
                        runs.setdefault(name, {"records": {}, "params_inference": None, "sources": set()})["params_inference"] = pi
                    for row in data.get("history", []):
                        if isinstance(row, dict):
                            add_row(runs, name, row)
                    if isinstance(data.get("val_metrics"), dict):
                        ep = int(number(data.get("best_epoch")) or number(data.get("epoch")) or 1)
                        add_row(runs, name, {"epoch": ep, "val_metrics": data["val_metrics"]})
                    else:
                        merged = {}
                        for sub_k in ("semantic_metrics", "instance_metrics"):
                            if isinstance(data.get(sub_k), dict):
                                merged.update(data[sub_k])
                        if merged:
                            ep = int(number(data.get("best_epoch")) or number(data.get("epoch")) or 1)
                            add_row(runs, name, {"epoch": ep, "val_metrics": merged})
                runs.setdefault(name, {"records": {}, "params_inference": None, "sources": set()})["sources"].add(str(p))
            elif p.suffix in {".ckpt", ".pt", ".pth"}:
                data = load_ckpt_meta(p)
                name = str(data.get("run_name") or p.stem.replace("best_", ""))
                if (pi := number(data.get("params_inference"))) is not None:
                    runs.setdefault(name, {"records": {}, "params_inference": None, "sources": set()})["params_inference"] = pi
                for row in data.get("history", []):
                    if isinstance(row, dict):
                        add_row(runs, name, row)
                if isinstance(data.get("val_metrics"), dict) and data.get("epoch") is not None:
                    add_row(runs, name, {"epoch": int(data["epoch"]), "val_metrics": data["val_metrics"]})
                runs.setdefault(name, {"records": {}, "params_inference": None, "sources": set()})["sources"].add(str(p))
        except Exception as exc:
            errors.append(f"Failed {p}: {exc}")
    return runs, errors


def save_svg_png(out_dir: Path, filename: str, svg: str) -> None:
    svg_path = out_dir / Path(filename).with_suffix(".svg")
    png_path = out_dir / filename
    svg_path.write_text(svg)
    conv = shutil.which("magick") or shutil.which("convert")
    if conv:
        subprocess.run([conv, str(svg_path), str(png_path)], check=True, capture_output=True)


def render_chart(
    out_dir: Path, filename: str, title: str, xlabel: str, ylabel: str,
    series: list[dict[str, Any]], x_ticks: list[tuple[float, str]] | None = None,
) -> bool:
    pts = [p for s in series for seg in s["segments"] for p in seg]
    if not pts:
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="680">'
            f'<rect width="100%" height="100%" fill="white"/>'
            f'<text x="600" y="140" text-anchor="middle" font-size="22" font-weight="bold">{html.escape(title)}</text>'
            f'<text x="600" y="340" text-anchor="middle" font-size="18">No measured records supplied</text></svg>'
        )
        save_svg_png(out_dir, filename, svg)
        return False

    legend_rows = max(1, (len(series) + 2) // 3)
    W, B, T, L, R = 1200, 520, 80, 110, 1150
    H = max(720, B + 115 + legend_rows * 24)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax == xmin:
        xmin, xmax = xmin - 1.0, xmax + 1.0
    if ymax == ymin:
        ymin, ymax = max(0.0, ymin - 0.1), ymax + 0.1
    px = lambda x: L + (x - xmin) * (R - L) / (xmax - xmin)
    py = lambda y: B - (y - ymin) * (B - T) / (ymax - ymin)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{W/2}" y="40" text-anchor="middle" font-family="sans-serif" font-size="22" font-weight="bold">{html.escape(title)}</text>',
        f'<line x1="{L}" y1="{B}" x2="{R}" y2="{B}" stroke="#333"/><line x1="{L}" y1="{T}" x2="{L}" y2="{B}" stroke="#333"/>',
        f'<text x="{(L+R)/2}" y="{B+55}" text-anchor="middle" font-family="sans-serif" font-size="15">{html.escape(xlabel)}</text>',
        f'<text x="28" y="{(T+B)/2}" text-anchor="middle" transform="rotate(-90 28 {(T+B)/2})" font-family="sans-serif" font-size="15">{html.escape(ylabel)}</text>',
    ]
    ticks_x = x_ticks or [(xmin + (xmax - xmin) * i / 4, f"{xmin + (xmax - xmin) * i / 4:.3g}") for i in range(5)]
    for xv, lbl in ticks_x:
        parts.append(f'<line x1="{px(xv):.1f}" y1="{T}" x2="{px(xv):.1f}" y2="{B}" stroke="#eee"/>')
        parts.append(f'<text x="{px(xv):.1f}" y="{B+22}" text-anchor="middle" font-family="sans-serif" font-size="12">{html.escape(lbl)}</text>')
    for i in range(5):
        yv = ymin + (ymax - ymin) * i / 4
        parts.append(f'<line x1="{L}" y1="{py(yv):.1f}" x2="{R}" y2="{py(yv):.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{L-10}" y="{py(yv)+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{yv:.3g}</text>')

    for idx, s in enumerate(series):
        col = PALETTE[idx % len(PALETTE)]
        for seg in s["segments"]:
            if not seg:
                continue
            d = " ".join(("M" if i == 0 else "L") + f" {px(x):.1f} {py(y):.1f}" for i, (x, y) in enumerate(seg))
            parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.5"/>')
            for x, y in seg:
                parts.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3.5" fill="{col}"/>')
        row, c_i = divmod(idx, 3)
        lx, ly = L + c_i * 340, B + 95 + row * 24
        parts.append(f'<line x1="{lx}" y1="{ly-5}" x2="{lx+24}" y2="{ly-5}" stroke="{col}" stroke-width="3"/>')
        parts.append(f'<text x="{lx+30}" y="{ly}" font-family="sans-serif" font-size="13">{html.escape(s["label"])}</text>')
    parts.append("</svg>")
    save_svg_png(out_dir, filename, "\n".join(parts))
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/plots")
    p.add_argument("--runs", nargs="*", default=None)
    p.add_argument("--threshold-data", nargs="*", default=["semantic_stats.json", "instance_stats.json"])
    p.add_argument("--class-data", nargs="*", default=["semantic_stats.json", "instance_stats.json"])
    args = p.parse_args()

    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_paths = (
        sorted((REPO_ROOT / "checkpoints").glob("*_history.json"))
        + sorted((REPO_ROOT / "checkpoints").glob("best_run*.ckpt"))
        + sorted((REPO_ROOT / "checkpoints").glob("run*_stats.json"))
    ) if args.runs is None else [resolve_path(x) for x in args.runs]

    runs, errs = load_sources(run_paths)
    loss_s, val_s, trade_s = [], [], []
    for name, r in sorted(runs.items()):
        recs = r["records"]
        lpts = [(e, v) for e, row in sorted(recs.items()) if (v := number(row.get("train_loss_total"))) is not None]
        if lpts:
            loss_s.append({"label": f"{name} (train)", "segments": [lpts]})
        vlpts = [(e, v) for e, row in sorted(recs.items()) if (v := number(row.get("val_loss_total"))) is not None]
        if vlpts:
            loss_s.append({"label": f"{name} (val)", "segments": [vlpts]})
        for key, lbl in (("val_macro_f1", "Sem F1"), ("val_mIoU", "mIoU"), ("val_AP50", "AP50"), ("val_f1_iou50", "Inst F1")):
            vpts = [(e, v) for e, row in sorted(recs.items()) if (v := number(row.get(key))) is not None]
            if vpts:
                val_s.append({"label": f"{name}: {lbl}", "segments": [vpts]})
        if r["params_inference"] is not None:
            best_c1 = max((number(row.get("val_utility_C1")) or 0.0 for row in recs.values()), default=0.0)
            best_c2 = max((number(row.get("val_utility_C2")) or 0.0 for row in recs.values()), default=0.0)
            if best_c1 > 0:
                trade_s.append({"label": f"{name} C1", "segments": [[(r["params_inference"], best_c1)]]})
            if best_c2 > 0:
                trade_s.append({"label": f"{name} C2", "segments": [[(r["params_inference"], best_c2)]]})

    thr_s, per_cls_thr_s = [], []
    for tp in [resolve_path(x) for x in args.threshold_data]:
        if not tp.is_file():
            continue
        vm = json.loads(tp.read_text()).get("val_metrics", {})
        rows = sorted(vm.get("threshold_sweep", []), key=lambda r: float(r.get("threshold", 0)))
        for k, lbl in (
            ("macro_precision", "Sem Precision"),
            ("macro_recall", "Sem Recall"),
            ("macro_f1", "Sem F1"),
            ("mIoU", "mIoU"),
            ("precision", "Inst Precision"),
            ("recall", "Inst Recall"),
            ("f1_iou50", "Inst F1"),
            ("AP50", "AP50"),
            ("matched_mean_dice", "Matched Dice"),
        ):
            pts = [(float(r["threshold"]), float(r[k])) for r in rows if k in r]
            if pts:
                thr_s.append({"label": f"{tp.stem}: {lbl}", "segments": [pts]})

        # Per-class P/R/F1 vs threshold [0, 1] for highest-support and lowest-support active classes
        cls_rows = vm.get("per_class", [])
        if cls_rows:
            def _sup(r: dict[str, Any]) -> int:
                return int(r.get("gt_pixels") or (int(r.get("tp", 0)) + int(r.get("fn", 0))))
            ranked_cls = sorted([r for r in cls_rows if _sup(r) > 0], key=_sup, reverse=True)
            chosen_names: list[str] = []
            for r in ranked_cls[:2] + ranked_cls[-2:]:
                cname = str(r.get("class_code", ""))
                if cname and cname not in chosen_names:
                    chosen_names.append(cname)
            for cname in chosen_names:
                for metric_k, m_lbl in (("precision", "P"), ("recall", "R"), ("f1", "F1")):
                    cpts = [
                        (float(r["threshold"]), float(r["per_class_prf"][cname][metric_k]))
                        for r in rows
                        if isinstance(r.get("per_class_prf"), dict) and cname in r["per_class_prf"]
                    ]
                    if cpts:
                        per_cls_thr_s.append({"label": f"{tp.stem.replace('_stats', '')} {cname} {m_lbl}", "segments": [cpts]})

    cls_s, cls_ticks = [], None
    for cp in [resolve_path(x) for x in args.class_data]:
        if not cp.is_file():
            continue
        rows = json.loads(cp.read_text()).get("val_metrics", {}).get("per_class", [])
        if not rows:
            continue
        cls_ticks = [(i, str(r.get("class_code", i))) for i, r in enumerate(rows)]
        for k, lbl in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")):
            pts = [(i, float(r[k])) for i, r in enumerate(rows) if number(r.get(k)) is not None]
            if pts:
                cls_s.append({"label": f"{cp.stem}: {lbl}", "segments": [pts]})

    gen = {
        "loss_curves.png": render_chart(out_dir, "loss_curves.png", "Training Loss", "Epoch", "Loss", loss_s),
        "validation_metrics.png": render_chart(out_dir, "validation_metrics.png", "Source Validation Metrics", "Epoch", "Score", val_s),
        "threshold_sweeps.png": render_chart(out_dir, "threshold_sweeps.png", "P/R/F1 & Metric Threshold Sweep (Source Val)", "Confidence Threshold", "Score", thr_s),
        "per_class_threshold_sweeps.png": render_chart(
            out_dir, "per_class_threshold_sweeps.png", "Per-Class P/R/F1 vs Threshold", "Confidence Threshold", "Score", per_cls_thr_s
        ),
        "class_metrics.png": render_chart(out_dir, "class_metrics.png", "Per-Class Precision / Recall / F1", "Class", "Score", cls_s, x_ticks=cls_ticks),
        "ablation_tradeoff.png": render_chart(out_dir, "ablation_tradeoff.png", "Ablation Tradeoff (C1 & C2)", "Inference Params", "Utility (C1 / C2)", trade_s),
    }
    manifest = {
        "runs": {k: {"epochs": sorted(v["records"]), "params_inference": v["params_inference"]} for k, v in runs.items()},
        "generated_from_measurements": gen,
        "errors": errs,
    }
    (out_dir / "plot_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Plots written to {out_dir}: {gen}")


if __name__ == "__main__":
    main()
