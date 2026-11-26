"""Export & Verify Step 4 Winning Checkpoints."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference_instance import build_standalone_model as build_inst
from inference_semantic import build_standalone_model as build_sem
from src.constants import P_BONUS_CAP, P_MAX_CEILING, compute_efficiency_multiplier


def main() -> None:
    p = argparse.ArgumentParser(description="Export stripped checkpoints & verify standalone loading")
    p.add_argument("--ckpt", default="checkpoints/best_run3_full.ckpt")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--verify-only", action="store_true",
                   help="Verify existing best_semantic.ckpt & best_instance.ckpt without overwriting")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if args.verify_only:
        sem_ckpt = torch.load(out_dir / "best_semantic.ckpt", map_location="cpu", weights_only=False)
        inst_ckpt = torch.load(out_dir / "best_instance.ckpt", map_location="cpu", weights_only=False)
        for key in ("run_id", "run_name", "epoch", "model_config", "source_tiles_fingerprint", "code_revision"):
            if sem_ckpt.get(key) != inst_ckpt.get(key):
                raise RuntimeError(f"Standalone checkpoints disagree on {key!r}; rerun winner calibration.")
        sem_sd, inst_sd = sem_ckpt["state_dict"], inst_ckpt["state_dict"]
        if sem_sd.keys() != inst_sd.keys() or any(not torch.equal(sem_sd[k], inst_sd[k]) for k in sem_sd):
            raise RuntimeError("Semantic and instance checkpoints contain different model weights.")
        for name, c, builder in (
            ("best_semantic.ckpt", sem_ckpt, build_sem),
            ("best_instance.ckpt", inst_ckpt, build_inst),
        ):
            cfg = c["model_config"]
            sd = c["state_dict"]
            p_inf = sum(t.numel() for t in sd.values() if isinstance(t, torch.Tensor) and t.is_floating_point())
            e_i = compute_efficiency_multiplier(p_inf)
            assert p_inf <= P_MAX_CEILING, f"{name} exceeded P_max: {p_inf} > {P_MAX_CEILING}"
            m = builder(cfg)
            m.load_state_dict(sd, strict=True)
            print(f"[PASS] Verified {name} | P_inf={p_inf:,} <= {P_BONUS_CAP:,} | E_i={e_i:.4f}")
        return

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    sd = ckpt["state_dict"]
    p_inf = sum(t.numel() for t in sd.values() if isinstance(t, torch.Tensor) and t.is_floating_point())
    e_i = compute_efficiency_multiplier(p_inf)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": ckpt.get("epoch", 0),
        "run_id": ckpt.get("run_id", 3),
        "run_name": ckpt.get("run_name", "run3_full"),
        "model_config": cfg,
        "params_inference": p_inf,
        "efficiency_E_i": e_i,
        "state_dict": sd,
        "val_metrics": ckpt.get("val_metrics", {}),
        "metadata": ckpt.get("metadata", {"threshold": 0.25}),
    }

    for fname in ("best_semantic.ckpt", "best_instance.ckpt"):
        target = out_dir / fname
        tmp = target.with_name(target.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, target)

    assert p_inf <= P_MAX_CEILING, f"Exceeded P_max: {p_inf} > {P_MAX_CEILING}"
    m_s = build_sem(cfg)
    m_s.load_state_dict(sd, strict=True)
    m_i = build_inst(cfg)
    m_i.load_state_dict(sd, strict=True)
    print(f"[PASS] Exported best_semantic.ckpt & best_instance.ckpt | P_inf={p_inf:,} <= {P_BONUS_CAP:,} | E_i={e_i:.4f}")


if __name__ == "__main__":
    main()
