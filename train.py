import argparse
import json
import os
import random
import time
from contextlib import nullcontext

import cv2
import deepinv as dinv
import matplotlib
import numpy as np
import scipy.io as sio
import torch
import torch.backends.cudnn as cudnn
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms

from libs.loss import (
    classifier_loss,
    profe_loss,
    self_loss,
    sup_loss,
)
from libs.models import build_clip_denoiser


matplotlib.use("Agg")
cudnn.benchmark = True


def set_seed(seed: int = 0) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified poisson training for deblurring or demosaicing"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="demosaicing",
        choices=["demosaicing", "deblurring"],
        help="Inverse problem type.",
    )
    parser.add_argument("--alpha", type=float, default=None, help="Task loss weight.")
    parser.add_argument(
        "--loss",
        type=str,
        default="gr2r",
        choices=["gr2r", "self", "sup"],
        help="Training loss.",
    )
    parser.add_argument(
        "--reg",
        type=str,
        default="equivariant",
        choices=["equivariant"],
        help="Regularization term.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--noise_sigma", type=float, default=0.01)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument(
        "--clip_ckpt",
        type=str,
        default="trained_models/net_g_latest.pth",
        help="Checkpoint with a 'params' key for clip_denoiser backbone.",
    )
    parser.add_argument(
        "--algo_config",
        type=str,
        default="config.json",
        help="Path to JSON file with algorithm parameters.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def resolve_defaults(args: argparse.Namespace) -> dict:
    task_defaults = {
        "demosaicing": {
            "alpha": 0.0,
            "loss": "sup",
            "reg": "none",
            "learning_rate": 1e-4,
        },
        "deblurring": {
            "alpha": 0.1,
            "loss": "gr2r",
            "reg": "equivariant",
            "learning_rate": 5e-5,
        },
    }
    defaults = task_defaults[args.task]
    cfg = {
        "alpha": defaults["alpha"] if args.alpha is None else args.alpha,
        "loss": defaults["loss"] if args.loss is None else args.loss,
        "reg": defaults["reg"] if args.reg is None else args.reg,
        "learning_rate": (
            defaults["learning_rate"]
            if args.learning_rate is None
            else args.learning_rate
        ),
    }
    # Keep behavior aligned with previous scripts: clip regularization is implemented via EILoss.
    if cfg["reg"] == "clip":
        cfg["reg"] = "equivariant"
    return cfg


def load_algo_config(path: str, task: str, sigma: float) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Algorithm config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    sigma_key = f"{float(sigma):.2f}"
    try:
        cfg = data[task][sigma_key]
    except KeyError as exc:
        raise KeyError(
            f"Missing algorithm config for task='{task}', sigma='{sigma_key}' in {path}"
        ) from exc

    required = ["stepsize", "g_param", "lambda", "max_iter"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(
            f"Missing keys {missing} in algorithm config task='{task}', sigma='{sigma_key}'"
        )

    return {
        "stepsize": float(cfg["stepsize"]),
        "g_param": float(cfg["g_param"]),
        "lambda": float(cfg["lambda"]),
        "max_iter": int(cfg["max_iter"]),
    }


def sanitize_filename(value: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(value))


def build_output_paths(task: str, sigma: float, method_name: str) -> dict:
    base_dir = os.path.join("results", task)
    png_dir = os.path.join(base_dir, "pngs")
    csv_dir = os.path.join(base_dir, "csvs")
    mats_dir = os.path.join(base_dir, "mats")
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(mats_dir, exist_ok=True)

    sigma_tag = f"sigma_{float(sigma):.2f}"
    method_tag = sanitize_filename(method_name)
    prefix = f"{sigma_tag}_{method_tag}"
    return {
        "png_dir": png_dir,
        "csv_dir": csv_dir,
        "mats_dir": mats_dir,
        "prefix": prefix,
    }


def build_backbone(device: torch.device, clip_ckpt: str):
    backbone = build_clip_denoiser(device=device, clip_model_name="RN50", aug_level=0.02)
    if os.path.exists(clip_ckpt):
        ckpt = torch.load(clip_ckpt, map_location=device)
        if "params" in ckpt:
            backbone.load_state_dict(ckpt["params"])
        else:
            print(f"Warning: checkpoint {clip_ckpt} does not contain 'params'.")
    else:
        print(f"Warning: checkpoint not found at {clip_ckpt}. Training from current init.")
    return backbone.float()


def build_physics(
    task: str,
    patch_size: int,
    img_size: int,
    noise_sigma: float,
    device: torch.device,
):
    noise_model = dinv.physics.noise.PoissonNoise(gain=noise_sigma, clip_positive=True).to(device)

    if task == "demosaicing":
        physics = dinv.physics.Demosaicing(
            img_size=(patch_size, patch_size),
            noise_model=noise_model,
            device=device,
        ).to(device)
        physics_val = dinv.physics.Demosaicing(
            img_size=(img_size, img_size),
            noise_model=noise_model,
            device=device,
        ).to(device)
    else:
        psf = dinv.physics.blur.gaussian_blur(sigma=(1, 1), angle=0, device=device)
        print("PSF shape:", psf.shape)
        physics = dinv.physics.Blur(
            filter=psf,
            padding="circular",
            device=device,
            noise_model=noise_model,
        ).to(device)
        physics_val = dinv.physics.Blur(
            filter=psf,
            padding="circular",
            device=device,
            noise_model=noise_model,
        ).to(device)
    return noise_model, physics, physics_val


def main() -> None:
    args = parse_args()
    defaults = resolve_defaults(args)
    set_seed(args.seed)
    algo_cfg = load_algo_config(args.algo_config, task=args.task, sigma=args.noise_sigma)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Usando dispositivo:", device)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize((args.img_size, args.img_size)),
        ]
    )

    train_dataset = dinv.datasets.BSDS500(
        root="./bsds500_data",
        download=True,
        train=True,
        splits=None,
        transform=transform,
        rotate=False,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=(args.task == "deblurring"),
    )

    test_dataset = dinv.datasets.BSDS500(
        root="./bsds500_data",
        download=True,
        train=False,
        splits=None,
        transform=transform,
        rotate=False,
    )
    test_batch_size = 10 if args.task == "deblurring" else args.batch_size
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)

    backbone = build_backbone(device, args.clip_ckpt)

    model = dinv.unfolded.unfolded_builder(
        iteration="ADMM",
        data_fidelity=dinv.optim.data_fidelity.L2(),
        prior=dinv.optim.PnP(backbone),
        params_algo={
            "stepsize": algo_cfg["stepsize"],
            "g_param": algo_cfg["g_param"],
            "lambda": algo_cfg["lambda"],
        },
        trainable_params=[],
        max_iter=algo_cfg["max_iter"],
        device=device,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total number of trainable parameters: {total_params / 1e6:.2f} million")

    noise_model, physics, physics_val = build_physics(
        task=args.task,
        patch_size=args.patch_size,
        img_size=args.img_size,
        noise_sigma=args.noise_sigma,
        device=device,
    )
    print("efficient unrolled?:", physics.implicit_backward_solver)

    optimizer = (
        torch.optim.AdamW(model.parameters(), lr=defaults["learning_rate"], weight_decay=0.01)
        if args.task == "deblurring"
        else torch.optim.Adam(model.parameters(), lr=defaults["learning_rate"])
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(args.epochs * 0.66),
        gamma=0.1,
    )

    loss_name = defaults["loss"]
    alpha = defaults["alpha"]
    reg_name = defaults["reg"]
    method_name = f"Ours_{loss_name}"
    save_paths = build_output_paths(args.task, args.noise_sigma, method_name)

    if loss_name == "self":
        loss_fn_used = self_loss
    elif loss_name == "sup":
        loss_fn_used = sup_loss
    elif loss_name == "gr2r":
        loss_fn_used = dinv.loss.R2RLoss(noise_model=noise_model, alpha=0.2)
        model = loss_fn_used.adapt_model(model)
    else:
        raise ValueError("loss must be one of: self, sup, gr2r")

    if reg_name == "profe":
        reg_fn = profe_loss
    elif reg_name == "equivariant":
        reg_fn = dinv.loss.EILoss(transform=dinv.transform.Scale(), apply_noise=True, no_grad=True)
    elif reg_name == "classifier":
        reg_fn = classifier_loss
    elif reg_name == "none":
        reg_fn = lambda **kwargs: torch.tensor(0.0, device=device)
    else:
        raise ValueError("reg must be one of: profe, equivariant, classifier, none")

    print(f"Entrenando task={args.task}, alpha={alpha}, loss={loss_name}, reg={reg_name}")

    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.task == "deblurring" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    hist = {"trainPSNR": [], "valPSNR": []}
    data_augm = transforms.Compose(
        [
            transforms.RandomCrop(args.patch_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
        ]
    )

    best_psnr = -float("inf")
    y_last, xhat_last, x_last = None, None, None

    for epoch in range(args.epochs):
        running_time = time.perf_counter()
        running_count = 0

        model.train()
        psnr_epoch = torch.tensor(0.0, device=device)

        for batch in train_loader:
            x = batch.to(device, non_blocking=(device.type == "cuda"))
            x = data_augm(x)
            y = physics(x)

            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=amp_dtype)
                if amp_enabled
                else nullcontext()
            )
            with autocast_ctx:
                if loss_name == "gr2r":
                    x_net = model(y, physics=physics, update_parameters=True)
                else:
                    x_net = model(y, physics=physics)

                loss_fid = loss_fn_used(y=y, x=x, x_net=x_net, physics=physics, model=model)
                loss_reg = reg_fn(x=x, x_net=x_net, model=model, physics=physics, encoder=None)
                loss = loss_fid if alpha <= 0 else (1 - alpha) * loss_fid + alpha * loss_reg

            optimizer.zero_grad(set_to_none=True)
            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_count += x.size(0)
            psnr_epoch += dinv.metric.PSNR(max_pixel=1.0)(x_net, x).mean()

            y_last = y.detach()
            xhat_last = x_net.detach()
            x_last = x.detach()

        psnr_epoch /= len(train_loader)
        scheduler.step()
        running_time = time.perf_counter() - running_time

        model.eval()
        with torch.no_grad():
            val_psnr_epoch = torch.tensor(0.0, device=device)
            num_batches = 0
            for batch in test_loader:
                x = batch.to(device)
                y = physics_val(x)
                xhat = model(y, physics=physics_val)
                val_psnr_epoch += dinv.metric.PSNR(max_pixel=1.0)(xhat, x).mean()
                num_batches += 1
            val_psnr_epoch /= num_batches

        if val_psnr_epoch.item() > best_psnr:
            best_psnr = val_psnr_epoch.item()
            os.makedirs("trained_models", exist_ok=True)
            save_name = (
                f"recons_{args.task}_loss_{loss_name}_model_clip_denoiser_"
                f"sigma_{args.noise_sigma}_reg_{reg_name}.pth"
            )
            torch.save(model.state_dict(), os.path.join("trained_models", save_name))

        img_per_sec = running_count / max(running_time, 1e-12)
        print(
            f"Task {args.task} - Alpha {alpha} - Epoch {epoch}: "
            f"Loss {loss.item():.6f} - Reg {loss_reg.item():.6f} - "
            f"PSNR {psnr_epoch.item():.2f} - valPSNR {val_psnr_epoch.item():.2f} dB - "
            f"Images/sec {img_per_sec:.2f}"
        )

        if y_last is not None and xhat_last is not None and x_last is not None:
            y_save = y_last[None, 0, ...].clamp(0, 1)
            outsave = torch.cat([y_save, xhat_last[None, 0, ...], x_last[None, 0, ...]], dim=3)
            outsave = outsave.clamp(0, 1)[0].cpu().permute(1, 2, 0).numpy()
            preview_path = os.path.join(save_paths["png_dir"], f"{save_paths['prefix']}_preview.png")
            cv2.imwrite(preview_path, (outsave * 255).astype(np.uint8)[..., ::-1])


        hist["trainPSNR"].append(psnr_epoch.item())
        hist["valPSNR"].append(val_psnr_epoch.item())

        plt.figure()
        plt.plot(hist["trainPSNR"], label="Train PSNR")
        plt.plot(hist["valPSNR"], label="Val PSNR")
        plt.xlabel("Epoch")
        plt.ylabel("PSNR (dB)")
        plt.legend()
        plt.title(f"Learning Curve (task={args.task}, alpha={alpha}, loss={loss_name})")
        plt.grid()
        history_path = os.path.join(save_paths["png_dir"], f"{save_paths['prefix']}_history.png")
        plt.savefig(history_path)
        plt.close()

    pnsr_fn = dinv.metric.PSNR(max_pixel=1.0)
    ssim_fn = dinv.metric.SSIM()
    total_psnr = 0.0
    total_ssim = 0.0

    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            images = batch.to(device)
            y = physics_val(images)
            xhat = model(y, physics=physics_val)

            total_psnr += pnsr_fn(xhat, images).mean().item()
            total_ssim += ssim_fn(xhat, images).mean().item()

    total_psnr /= len(test_loader)
    total_ssim /= len(test_loader)

    print(f"Resultados finales task={args.task}, alpha={alpha}, loss={loss_name}")
    print(f"PSNR Promedio: {total_psnr:.2f} dB")
    print(f"SSIM Promedio: {total_ssim:.4f}")

    cant = 4
    fig, axs = plt.subplots(cant, 3, figsize=(6, 2 * cant))
    for idx in range(cant):
        if idx == 0:
            axs[idx, 0].set_title("Corrompida", fontsize=14)
            axs[idx, 1].set_title(f"Recons alpha={alpha:.2f}", fontsize=14)
            axs[idx, 2].set_title("Original", fontsize=14)

        corrupt = y[idx].cpu()
        recon = xhat[idx].cpu()
        orig = images[idx].cpu()
        pnsr = pnsr_fn(recon.unsqueeze(0), orig.unsqueeze(0)).item()
        ssim = ssim_fn(recon.unsqueeze(0), orig.unsqueeze(0)).item()

        axs[idx, 0].imshow(corrupt.squeeze().permute(1, 2, 0), cmap="gray")
        axs[idx, 1].imshow(recon.squeeze().permute(1, 2, 0), cmap="gray")
        axs[idx, 1].set_xlabel(f"{pnsr:.1f}dB, {ssim:.2f}")
        axs[idx, 2].imshow(orig.squeeze().permute(1, 2, 0), cmap="gray")
        for j in range(3):
            axs[idx, j].set_xticks([])
            axs[idx, j].set_yticks([])

    plt.tight_layout()
    final_plot_path = os.path.join(save_paths["png_dir"], f"{save_paths['prefix']}.png")
    fig.savefig(final_plot_path)
    plt.close(fig)

    row = [
        args.task,
        method_name,
        args.noise_sigma,
        loss_name,
        reg_name,
        alpha,
        total_psnr,
        total_ssim,
    ]
    results_path = os.path.join(save_paths["csv_dir"], "results.csv")
    if not os.path.exists(results_path):
        with open(results_path, "w", encoding="utf-8") as f:
            f.write("task,method,noise_sigma,loss,reg,alpha,psnr,ssim\n")
            f.write(",".join(map(str, row)) + "\n")
    else:
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(",".join(map(str, row)) + "\n")


if __name__ == "__main__":
    main()
