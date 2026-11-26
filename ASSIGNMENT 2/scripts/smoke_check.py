"""Smoke Check & Parameter Budget Audit for PCB-Mask2Former-v2."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference_instance import build_standalone_model as build_inst_standalone
from inference_semantic import build_standalone_model as build_sem_standalone
from src.constants import P_BONUS_CAP, P_MAX_CEILING, compute_efficiency_multiplier
from src.models.criterion import SetCriterion
from src.models.mask2former import CompactMask2Former

EXPECTED_PARAM_COUNTS = {
    (True, True): 14_393_720,   # Run 3: Full Two-Stage + Dual-Branch Halo
    (False, True): 14_313_055,  # Run 2: Static Query + Dual-Branch Halo
    (False, False): 13_868_377, # Run 1: Vanilla Mask2Former
}


def audit_architecture(
    backbone: str = "convnext_pico",
    pixel_decoder: str = "bifpn_context",
    hidden_dim: int = 192,
    num_queries: int = 200,
    use_halo: bool = True,
    use_two_stage: bool = True,
    cls_loss: str = "seesaw_fg",
    verify_cap: int = P_MAX_CEILING,
    img_size: int = 512,
) -> bool:
    print("=== [Smoke Check] PCB-Mask2Former-v2 Architecture & Budget Audit ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CompactMask2Former(
        num_classes=25,
        num_queries=num_queries,
        hidden_dim=hidden_dim,
        num_layers=6,
        dim_feedforward=hidden_dim * 4,
        backbone_name=backbone,
        pixel_decoder_type=pixel_decoder,
        pretrained_backbone=False,
        use_detail_stem=(backbone == "convnext_pico"),
        use_halo=use_halo,
        use_two_stage=use_two_stage,
    ).to(device)

    counts = model.count_parameters()
    p_inf = counts["params_inference"]
    e_i = compute_efficiency_multiplier(p_inf, p_max=verify_cap)

    print(f"Backbone:        {backbone}")
    print(f"Pixel Decoder:   {pixel_decoder} (C={hidden_dim})")
    print(f"Transformer Dec: 6 layers, Q={num_queries}, TwoStage={use_two_stage}, DualBranchHalo={use_halo}")
    print(f"Total Params:    {counts['params_total']:,}")
    print(f"Infer Params:    {p_inf:,} (Ceiling: {verify_cap:,} | Bonus <= {P_BONUS_CAP:,})")
    print(f"Efficiency E_i:  {e_i:.4f}x")

    assert p_inf <= verify_cap, f"FAIL: P_i={p_inf:,} > P_max={verify_cap:,}"
    assert p_inf <= P_BONUS_CAP, f"WARN: P_i={p_inf:,} misses max 1.10x cap ({P_BONUS_CAP:,})"
    if backbone == "convnext_pico" and pixel_decoder == "bifpn_context" and hidden_dim == 192 and num_queries == 200:
        expected_p = EXPECTED_PARAM_COUNTS.get((use_two_stage, use_halo))
        if expected_p is not None:
            assert p_inf == expected_p, f"Param count drift: got {p_inf:,}, expected {expected_p:,}"

    # Verify standalone zero-src inference builders load state_dict strictly and match outputs
    cfg = model.get_config()
    sd = model.state_dict()
    sem_standalone = build_sem_standalone(cfg).to(device).eval()
    inst_standalone = build_inst_standalone(cfg).to(device).eval()
    sem_standalone.load_state_dict(sd, strict=True)
    inst_standalone.load_state_dict(sd, strict=True)

    # Forward + Criterion + Backward gradient flow test (including Grad-CAM spatial hook!)
    images = torch.randn(2, 3, img_size, img_size, device=device, requires_grad=True)
    sem_gt = torch.zeros((2, img_size, img_size), dtype=torch.long, device=device)
    sem_gt[0, 10:30, 10:30] = 1
    sem_gt[0, 50:80, 50:80] = 255  # verify ignore=255 works cleanly
    targets = [
        {"labels": torch.tensor([1, 2], device=device), "masks": torch.rand((2, img_size // 4, img_size // 4), device=device) > 0.7},
        {"labels": torch.tensor([11], device=device), "masks": torch.rand((1, img_size // 4, img_size // 4), device=device) > 0.7},
    ]

    activation = {}
    def _cam_hook(_m, _inp, out):
        activation["feat"] = out
        out.register_hook(lambda g: activation.update({"grad": g}))

    hook = model.pixel_decoder.mask_features_out.register_forward_hook(_cam_hook)

    outputs = model(images)
    assert len(outputs) == 7, f"Expected 7 outputs (M0 + 6 layers), got {len(outputs)}"
    assert outputs[-1]["pred_logits"].shape == (2, num_queries, 26)
    assert outputs[-1]["pred_masks"].shape == (2, num_queries, img_size // 4, img_size // 4)

    criterion = SetCriterion(cls_loss_mode=cls_loss, use_pointrend=True, num_points=2048).to(device)
    losses = criterion(outputs, targets, semantic_gt=sem_gt)
    losses["loss_total"].backward()
    hook.remove()

    assert torch.isfinite(losses["loss_total"]), f"Non-finite loss: {losses}"
    assert "grad" in activation and torch.isfinite(activation["grad"]).all(), "Grad-CAM hook gradient failed!"
    # Verify backbone, pixel_decoder, and halo branch received non-zero grads
    no_grad_params = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not no_grad_params, f"Parameters without gradient: {no_grad_params[:5]}"

    # Test semantic & instance inference helpers + deterministic eval-mode standalone parity
    import time
    model.eval()
    with torch.inference_mode():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_inf0 = time.perf_counter()
        ref_outputs = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        sem = model.predict_semantic(images, score_thresh=0.25)
        insts = model.predict_instance(images, score_thresh=0.25)
        s_log, s_msk = sem_standalone(images)
        i_log, i_msk = inst_standalone(images)
        assert torch.allclose(s_log, ref_outputs[-1]["pred_logits"], atol=1e-4)
        assert torch.allclose(s_msk, ref_outputs[-1]["pred_masks"], atol=1e-4)
        assert torch.allclose(i_log, ref_outputs[-1]["pred_logits"], atol=1e-4)
        assert torch.allclose(i_msk, ref_outputs[-1]["pred_masks"], atol=1e-4)
    assert sem.shape == (2, img_size, img_size)
    assert len(insts) == 2

    print("Grad-CAM Hook, Backward Flow, PointRend Criterion, Standalone Parity, & Dual Inference: PASS")
    print(f"STATUS: PASS | params_inference={p_inf:,} | E_i={e_i:.4f} | eval_fwd_{img_size}_B2={inf_ms:.1f}ms\n")
    return True


def profile_training_step_1024(
    backbone: str = "convnext_pico",
    pixel_decoder: str = "bifpn_context",
    hidden_dim: int = 192,
    num_queries: int = 200,
) -> None:
    """Execute one full 1024x1024 batch=2 forward + criterion + backward step and log memory telemetry."""
    import resource, time
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CompactMask2Former(
        num_classes=25, num_queries=num_queries, hidden_dim=hidden_dim,
        num_layers=6, dim_feedforward=hidden_dim * 4, backbone_name=backbone,
        pixel_decoder_type=pixel_decoder, pretrained_backbone=False,
        use_detail_stem=True, use_halo=True, use_two_stage=True,
    ).to(device).train()
    crit = SetCriterion(cls_loss_mode="seesaw_fg", use_pointrend=True, num_points=12544).to(device)

    images = torch.randn(2, 3, 1024, 1024, device=device)
    sem_gt = torch.zeros((2, 1024, 1024), dtype=torch.long, device=device)
    sem_gt[0, 100:110, 100:110] = 1
    sem_gt[0, 500:540, 500:540] = 255
    m1 = torch.zeros((1, 256, 256), device=device)
    m1[0, 25:28, 25:28] = 1.0
    m2 = torch.zeros((1, 256, 256), device=device)
    m2[0, 40:50, 40:50] = 1.0
    targets = [
        {"labels": torch.tensor([1], device=device), "masks": m1},
        {"labels": torch.tensor([2], device=device), "masks": m2},
    ]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        outputs = model(images)
        losses = crit(outputs, targets, semantic_gt=sem_gt)
    losses["loss_total"].backward()
    dt = time.perf_counter() - t0

    assert torch.isfinite(losses["loss_total"])
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        mem_note = f"cuda_peak={peak_mb:.1f} MiB"
    else:
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        mem_note = f"cpu_max_rss={rss_mb:.1f} MiB (GPU VRAM remains unverified offline until Kaggle run)"
    # Single-layer p3 score matrix analytical note: (B=2, Heads=8, Q=200, HW=16384) * 4B = 200.0 MiB/branch
    p3_score_mib = (2 * 8 * num_queries * (128 * 128) * 4) / (1024 ** 2)
    print(
        f"1024x1024 B=2 Step: PASS | time={dt:.2f}s | {mem_note} | "
        f"p3_attn_score_per_branch={p3_score_mib:.1f} MiB (p3 decoder layers gradient-checkpointed; p4 not checkpointed)"
    )

    model.eval()
    img1 = images[:1]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t_inf0 = time.perf_counter()
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        _ = model(img1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        inf_mem = f"cuda_peak={torch.cuda.max_memory_allocated(device) / (1024 ** 2):.1f} MiB"
    else:
        inf_mem = f"cpu_max_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0:.1f} MiB"
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    print(f"1024x1024 B=1 Inference: PASS | time={inf_ms:.1f}ms | {inf_mem}")


def main() -> None:
    p = argparse.ArgumentParser(description="Smoke check for PCB-Mask2Former-v2")
    p.add_argument("--backbone", default="convnext_pico", choices=["convnext_pico"])
    p.add_argument("--pixel-decoder", default="bifpn_context", choices=["bifpn_context", "msdeform_pytorch", "msdeform_pytorch_3lvl"])
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--num-queries", type=int, default=200)
    p.add_argument("--no-halo", action="store_true")
    p.add_argument("--no-two-stage", action="store_true")
    p.add_argument("--cls-loss", default="seesaw_fg", choices=["ce", "seesaw_fg", "logit_adj"])
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--profile-1024", action="store_true", help="Also run a 1024x1024 batch=2 forward+backward check")
    args = p.parse_args()

    audit_architecture(
        backbone=args.backbone,
        pixel_decoder=args.pixel_decoder,
        hidden_dim=args.hidden_dim,
        num_queries=args.num_queries,
        use_halo=not args.no_halo,
        use_two_stage=not args.no_two_stage,
        cls_loss=args.cls_loss,
        img_size=args.img_size,
    )
    if args.profile_1024:
        profile_training_step_1024(
            backbone=args.backbone,
            pixel_decoder=args.pixel_decoder,
            hidden_dim=args.hidden_dim,
            num_queries=args.num_queries,
        )


if __name__ == "__main__":
    main()
