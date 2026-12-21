"""A/B trainer: stock LoRA (control) vs butterfly cartridge plate on ACE-Step.

Both arms run through this one loop. The flow-matching step is a faithful copy
of the stock FixedLoRAModule.training_step (CFG dropout, logit-normal t with
r = t, x_t = t*noise + (1-t)*data, MSE to noise - data under bf16 autocast).
Optimizer, scheduler, gradient checkpointing, clipping and accumulation are
the stock helpers with the stock defaults.

Fairness controls:
  * data order comes from a seeded generator per epoch, identical across arms
  * the global RNG is reseeded right before every pass, so CFG dropout, noise
    and timesteps are identical across arms even though LoRA dropout draws
    extra random numbers inside the forward
  * a fixed-noise, fixed-t eval loss on the train clips and the holdout clips

Arms:
  lora       stock inject_lora_into_dit, r 64, alpha 128, dropout 0.1,
             q/k/v/o in self and cross attention; params cast to bf16 as stock
  cartridge  butterfly plate (plate.py) on the same linears, theta float32

Cartridge only: --theta-l2 adds lambda * sum(theta^2) over all angles to the loss once per optimizer step, in
float32 outside autocast, so the angles are pulled back toward identity and cannot drift far from the base
model. Its gradient norm is 2 * lambda * ||theta||; [STEP] lines log it next to the flow-loss gradient norm,
and every eval and checkpoint records the angle mean and max.

All paths are arguments. Example (one line):
  python train_ab.py --ace-root <ACE-Step clone> --checkpoint-dir <checkpoints> --dataset-dir <tensors> --eval-dir <holdout tensors> --output-dir <out> --arm cartridge --lr 1e-3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ace-root", required=True, help="ACE-Step clone to import acestep from (not modified)")
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--variant", default="turbo")
    p.add_argument("--dataset-dir", required=True, help="preprocessed training tensors")
    p.add_argument("--eval-dir", default="", help="preprocessed holdout tensors for the eval loss")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--arm", choices=["lora", "cartridge"], required=True)
    p.add_argument("--lr", type=float, default=None, help="default 1e-4 for lora, 1e-3 for cartridge")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (smoke); schedule still uses --epochs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--optimizer", default="adamw")
    p.add_argument("--scheduler", default="cosine")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--alpha", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--strides", default="64,1")
    p.add_argument("--cfg-ratio", type=float, default=0.15)
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--eval-every", type=int, default=25, help="epochs between eval-loss passes (0: start and end only)")
    p.add_argument("--eval-train-n", type=int, default=64, help="train clips used in the eval loss")
    p.add_argument("--eval-ts", default="0.2,0.5,0.8")
    p.add_argument("--theta-l2", type=float, default=0.0, help="cartridge: L2 penalty lambda * sum(theta^2), added once per optimizer step")
    p.add_argument("--save-every", type=int, default=25, help="epochs between adapter checkpoints (0: final only)")
    p.add_argument("--log-every", type=int, default=4)
    return p.parse_args()


def gib(x: int) -> float:
    return x / 1024 ** 3


def batch_to(batch, device, dtype):
    keys = ["target_latents", "attention_mask", "encoder_hidden_states", "encoder_attention_mask", "context_latents"]
    return {k: batch[k].to(device, dtype=dtype, non_blocking=True) for k in keys}


def flow_step(model, batch, device, dtype, null_emb, cfg_ratio, mu, sigma, dprop, force_grads, sample_timesteps, apply_cfg_dropout):
    """Copy of the stock FixedLoRAModule.training_step. Returns (loss fp32, t)."""
    with torch.autocast(device_type="cuda", dtype=dtype):
        b = batch_to(batch, device, dtype)
        ehs = b["encoder_hidden_states"]
        if null_emb is not None and cfg_ratio > 0.0:
            ehs = apply_cfg_dropout(ehs, null_emb, cfg_ratio=cfg_ratio)
        x0 = b["target_latents"]
        x1 = torch.randn_like(x0)
        t, _r = sample_timesteps(batch_size=x0.shape[0], device=device, dtype=dtype, data_proportion=dprop,
                                 timestep_mu=mu, timestep_sigma=sigma, use_meanflow=False)
        t_ = t.unsqueeze(-1).unsqueeze(-1)
        xt = t_ * x1 + (1.0 - t_) * x0
        if force_grads:
            xt = xt.requires_grad_(True)
        out = model.decoder(hidden_states=xt, timestep=t, timestep_r=t, attention_mask=b["attention_mask"],
                            encoder_hidden_states=ehs, encoder_attention_mask=b["encoder_attention_mask"],
                            context_latents=b["context_latents"])
        loss = F.mse_loss(out[0], x1 - x0)
    return loss.float(), t, float(x1.float().sum().item())


@torch.no_grad()
def eval_loss(model, dataset, idxs, collate, device, dtype, ts, seed):
    """Fixed noise and fixed t per clip; no CFG dropout. Mean MSE over clips x ts."""
    model.decoder.eval()
    vals = []
    for i in idxs:
        b = batch_to(collate([dataset[i]]), device, dtype)
        x0 = b["target_latents"]
        for k, tv in enumerate(ts):
            g = torch.Generator(device=device).manual_seed(seed * 100003 + i * 101 + k)
            x1 = torch.randn(x0.shape, generator=g, device=device, dtype=x0.dtype)
            t = torch.full((x0.shape[0],), tv, device=device, dtype=dtype)
            t_ = t.unsqueeze(-1).unsqueeze(-1)
            with torch.autocast(device_type="cuda", dtype=dtype):
                xt = t_ * x1 + (1.0 - t_) * x0
                out = model.decoder(hidden_states=xt, timestep=t, timestep_r=t, attention_mask=b["attention_mask"],
                                    encoder_hidden_states=b["encoder_hidden_states"],
                                    encoder_attention_mask=b["encoder_attention_mask"], context_latents=b["context_latents"])
                vals.append(F.mse_loss(out[0], x1 - x0).float().item())
    model.decoder.train()
    return sum(vals) / max(1, len(vals))


def main() -> int:
    a = parse_args()
    sys.path.insert(0, os.path.abspath(a.ace_root))
    from acestep.training.data_module import PreprocessedTensorDataset, collate_preprocessed_batch
    from acestep.training_v2.configs import LoRAConfigV2
    from acestep.training_v2.model_loader import load_decoder_for_training, read_model_config
    from acestep.training_v2.optim import build_optimizer, build_scheduler
    from acestep.training_v2.timestep_sampling import apply_cfg_dropout, sample_timesteps
    from acestep.training_v2.trainer_helpers import configure_memory_features
    from plate import Cartridge, find_targets

    if not torch.cuda.is_available():
        print("[FAIL] CUDA is required")
        return 1
    torch.set_float32_matmul_precision("medium")
    device = torch.device("cuda")
    dtype = torch.bfloat16
    lr = a.lr if a.lr is not None else (1e-4 if a.arm == "lora" else 1e-3)
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    strides = tuple(int(s) for s in a.strides.split(","))
    ts = [float(s) for s in a.eval_ts.split(",")]

    mcfg = read_model_config(a.checkpoint_dir, a.variant)
    mu = mcfg.get("timestep_mu", -0.4)
    sigma = mcfg.get("timestep_sigma", 1.0)
    dprop = mcfg.get("data_proportion", 0.5)

    t_load = time.time()
    model = load_decoder_for_training(checkpoint_dir=a.checkpoint_dir, variant=a.variant, device="cuda", precision="bf16")
    print(f"[INFO] model loaded in {time.time() - t_load:.1f}s")

    targets = find_targets(model.decoder)
    widths = sorted({m.in_features for _, m in targets})
    print(f"[INFO] target linears: {len(targets)}, input widths {widths}")

    cart = None
    if a.arm == "lora":
        lcfg = LoRAConfigV2(r=a.rank, alpha=a.alpha, dropout=a.dropout, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        lcfg.attention_type = "both"
        from acestep.training.lora_injection import inject_lora_into_dit

        model, info = inject_lora_into_dit(model, lcfg)
        model = model.to(dtype)  # stock: whole model, adapters included, cast to the compute dtype
        trainable = [p for p in model.parameters() if p.requires_grad]
        wrapped = sum(1 for n, _ in model.decoder.named_modules() if n.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) and hasattr(_, "lora_A"))
        print(f"[INFO] LoRA injected on {wrapped} linears, {info['trainable_params']:,} trainable params")
    else:
        cart = Cartridge.from_root(model.decoder, strides).to(device)
        n = cart.install(model.decoder)
        trainable = list(cart.parameters())
        print(f"[INFO] cartridge plate on {n} linears, strides {strides}, {cart.num_params():,} trainable params (float32)")
    n_trainable = sum(p.numel() for p in trainable)

    null_emb = getattr(model, "null_condition_emb", None)

    train_ds = PreprocessedTensorDataset(a.dataset_dir)
    n_train = len(train_ds)
    eval_ds = PreprocessedTensorDataset(a.eval_dir) if a.eval_dir else None
    eval_train_idx = list(range(min(a.eval_train_n, n_train)))
    print(f"[INFO] train clips {n_train}, eval: {len(eval_train_idx)} train + {len(eval_ds) if eval_ds else 0} holdout, t in {ts}")

    steps_per_epoch = max(1, math.ceil(n_train / a.grad_accum))
    total_steps = steps_per_epoch * a.epochs
    optimizer = build_optimizer(trainable, optimizer_type=a.optimizer, lr=lr, weight_decay=a.weight_decay, device_type="cuda")
    scheduler = build_scheduler(optimizer, scheduler_type=a.scheduler, total_steps=total_steps, warmup_steps=a.warmup,
                                lr=lr, optimizer_type=a.optimizer)

    force_grads = False
    if not a.no_grad_ckpt:
        ckpt_ok, cache_off, grads_ok = configure_memory_features(model.decoder)
        force_grads = ckpt_ok
        print(f"[INFO] gradient checkpointing {ckpt_ok} (use_cache off {cache_off}, input grads {grads_ok})")

    if a.theta_l2 and cart is None:
        print("[FAIL] --theta-l2 applies to the cartridge arm only")
        return 1

    def theta_stats() -> dict:
        if cart is None:
            return {}
        with torch.no_grad():
            ang = torch.cat([p.detach().float().flatten() for p in cart.theta])
            return {"theta_abs_mean": float(ang.abs().mean()), "theta_abs_max": float(ang.abs().max()),
                    "theta_l2_norm": float(ang.norm())}

    def do_eval(tag):
        t0 = time.time()
        tr = eval_loss(model, train_ds, eval_train_idx, collate_preprocessed_batch, device, dtype, ts, a.seed)
        ho = eval_loss(model, eval_ds, list(range(len(eval_ds))), collate_preprocessed_batch, device, dtype, ts, a.seed) if eval_ds else float("nan")
        th = theta_stats()
        extra = f"  theta mean {th['theta_abs_mean']:.4f} max {th['theta_abs_max']:.4f} norm {th['theta_l2_norm']:.2f}" if th else ""
        print(f"[EVAL] {tag}: train {tr:.5f}  holdout {ho:.5f}{extra}  ({time.time() - t0:.0f}s)")
        return {"tag": tag, "train": tr, "holdout": ho, **th}

    def save_adapter(dest: Path) -> int:
        dest.mkdir(parents=True, exist_ok=True)
        if a.arm == "lora":
            model.decoder.save_pretrained(str(dest))
            f = dest / "adapter_model.safetensors"
        else:
            f = dest / "plate.safetensors"
            cart.save(str(f), extra={"lr": lr, "seed": a.seed, "theta_l2": a.theta_l2, **theta_stats()})
        return f.stat().st_size

    snapshot = [p.detach().float().cpu().clone() for p in trainable]
    evals = [do_eval("start")]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    model.decoder.train()
    optimizer.zero_grad(set_to_none=True)
    step_losses, rng_log, grad_log = [], [], []
    global_step, pass_idx, accum, acc_loss = 0, 0, 0, 0.0
    train_time = 0.0
    nonfinite = 0
    done = False
    for epoch in range(a.epochs):
        perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(a.seed * 7919 + epoch)).tolist()
        t_epoch = time.time()
        for i in perm:
            torch.manual_seed((a.seed * 1000003 + pass_idx) % (2 ** 62))
            loss, t, nsum = flow_step(model, collate_preprocessed_batch([train_ds[i]]), device, dtype, null_emb, a.cfg_ratio,
                                      mu, sigma, dprop, force_grads, sample_timesteps, apply_cfg_dropout)
            if len(rng_log) < 12:
                rng_log.append({"pass": pass_idx, "clip": i, "t": round(float(t[0]), 6), "noise_sum": round(nsum, 3)})
            if not torch.isfinite(loss):
                nonfinite += 1
            (loss / a.grad_accum).backward()
            acc_loss += float(loss.item())
            accum += 1
            pass_idx += 1
            if accum >= a.grad_accum:
                pen_val, pen_gn = 0.0, 0.0
                if a.theta_l2 > 0.0:
                    with torch.no_grad():
                        flow_gn = float(torch.sqrt(sum(p.grad.float().pow(2).sum() for p in trainable if p.grad is not None)))
                    pen = a.theta_l2 * sum(p.float().pow(2).sum() for p in trainable)
                    pen.backward()
                    pen_val = float(pen.detach())
                    pen_gn = 2.0 * a.theta_l2 * math.sqrt(sum(float(p.detach().float().pow(2).sum()) for p in trainable))
                total_gn = float(torch.nn.utils.clip_grad_norm_(trainable, a.max_grad_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                step_losses.append(acc_loss / accum)
                acc_loss, accum = 0.0, 0
                if global_step % a.log_every == 0:
                    torch.cuda.empty_cache()
                    l2 = ""
                    if a.theta_l2 > 0.0:
                        grad_log.append({"step": global_step, "flow_grad_norm": flow_gn, "l2_grad_norm": pen_gn, "l2_term": pen_val})
                        l2 = f" | grad flow {flow_gn:.3e} l2 {pen_gn:.3e} total {total_gn:.3e} l2term {pen_val:.4f}"
                    print(f"[STEP] epoch {epoch + 1} step {global_step}/{total_steps} loss {step_losses[-1]:.4f} "
                          f"lr {scheduler.get_last_lr()[0]:.2e} peak {gib(torch.cuda.max_memory_allocated()):.2f} GiB{l2}", flush=True)
                if a.max_steps and global_step >= a.max_steps:
                    done = True
                    break
        torch.cuda.synchronize()
        train_time += time.time() - t_epoch
        if done:
            break
        ep = epoch + 1
        if a.save_every and ep % a.save_every == 0 and ep < a.epochs:
            save_adapter(out_dir / "checkpoints" / f"epoch_{ep}")
        if a.eval_every and ep % a.eval_every == 0 and ep < a.epochs:
            evals.append(do_eval(f"epoch {ep}"))

    peak_alloc = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    evals.append(do_eval("end"))
    size = save_adapter(out_dir / "final")

    deltas = [(p.detach().float().cpu() - s) for p, s in zip(trainable, snapshot)]
    changed = sum(1 for d in deltas if d.abs().max().item() > 0)
    delta_norm = math.sqrt(sum(float(d.pow(2).sum()) for d in deltas))
    extra = {}
    if cart is not None:
        ang = torch.cat([p.detach().abs().flatten().cpu() for p in cart.theta])
        extra = {"theta_abs_mean": float(ang.mean()), "theta_abs_max": float(ang.max()), "hook_calls": cart.calls}

    last_epoch = step_losses[-steps_per_epoch:] if step_losses else []
    res = {
        "arm": a.arm, "lr": lr, "seed": a.seed, "strides": list(strides) if a.arm == "cartridge" else None,
        "rank": a.rank if a.arm == "lora" else None, "trainable_params": n_trainable,
        "adapter_bytes": size, "adapter_mib": size / 1024 ** 2,
        "optimizer_steps": global_step, "passes": pass_idx, "epochs_planned": a.epochs, "total_steps_planned": total_steps,
        "train_time_s": train_time, "s_per_step": train_time / max(1, global_step), "s_per_pass": train_time / max(1, pass_idx),
        "peak_alloc_gib": gib(peak_alloc), "peak_reserved_gib": gib(peak_reserved),
        "nonfinite_losses": nonfinite, "first_step_loss": step_losses[0] if step_losses else None,
        "last_epoch_mean_loss": sum(last_epoch) / len(last_epoch) if last_epoch else None,
        "evals": evals, "params_changed": f"{changed}/{len(deltas)}", "param_delta_l2": delta_norm,
        "step_losses": step_losses, "rng_log": rng_log, "theta_l2": a.theta_l2 if cart is not None else None,
        "grad_log": grad_log, **extra,
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=1))
    print(f"[DONE] arm {a.arm}: steps {global_step}, {res['s_per_step']:.2f} s/step, peak {res['peak_alloc_gib']:.2f} GiB alloc "
          f"({res['peak_reserved_gib']:.2f} reserved), params changed {res['params_changed']}, delta l2 {delta_norm:.4g}, "
          f"adapter {res['adapter_mib']:.2f} MiB, eval train {evals[0]['train']:.5f} -> {evals[-1]['train']:.5f}, "
          f"holdout {evals[0]['holdout']:.5f} -> {evals[-1]['holdout']:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
