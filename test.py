import argparse
import json
import os
import random
from typing import Dict, Tuple

import deepinv as dinv
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from libs.models import build_clip_denoiser


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified poisson test for deblurring and demosaicing")
    parser.add_argument("--task", type=str, default="demosaicing", choices=["demosaicing", "deblurring"])
    parser.add_argument("--dataset", type=str, default="bsds500", choices=["bsds500", "div2k"])
    parser.add_argument("--loss", type=str, default=None, choices=["gr2r", "self", "sup"])
    parser.add_argument("--reg", type=str, default=None, choices=["equivariant"])
    parser.add_argument("--noise_sigma", type=float, default=0.01)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_mats", action="store_true")
    parser.add_argument("--mats_root", type=str, default=None)
    parser.add_argument("--ckpt_dir", type=str, default="trained_models")
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--algo_config", type=str, default="config.json")
    return parser.parse_args()


def task_defaults(task: str) -> Dict[str, str]:
    if task == "demosaicing":
        return {"loss": "sup", "reg": "none"}
    return {"loss": "gr2r", "reg": "equivariant"}


def load_algo_config(path: str, task: str, sigma: float) -> Dict[str, float]:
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


def setup_loader(dataset: str, img_size: int, batch_size: int) -> Tuple[DataLoader, str]:
    if dataset == "div2k":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.CenterCrop((img_size, img_size)),
        ])
        eval_dataset = dinv.datasets.DIV2K(
            root="./div2k_data",
            mode="val",
            download=False,
            transform=transform,
        )
        split = "val"
    elif dataset == "bsds500":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((img_size, img_size)),
        ])
        eval_dataset = dinv.datasets.BSDS500(
            root="./bsds500_data",
            download=True,
            train=False,
            splits=None,
            transform=transform,
            rotate=False,
        )
        split = "test"
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    return DataLoader(eval_dataset, batch_size=batch_size, shuffle=False), split


def build_physics(task: str, img_size: int, noise_sigma: float, device: torch.device):
    noise_model = dinv.physics.noise.PoissonNoise(gain=noise_sigma, clip_positive=True).to(device)
    if task == "demosaicing":
        return dinv.physics.Demosaicing(
            img_size=(img_size, img_size),
            noise_model=noise_model,
            device=device,
        ).to(device)

    psf = dinv.physics.blur.gaussian_blur(sigma=(1, 1), angle=0, device=device)
    return dinv.physics.Blur(
        filter=psf,
        padding="circular",
        device=device,
        noise_model=noise_model,
    ).to(device)


def default_ckpt_name(task: str, loss: str, sigma: float, reg: str) -> str:
    return f"recons_{task}_loss_{loss}_model_clip_denoiser_sigma_{sigma}_reg_{reg}.pth"


def find_checkpoint(ckpt_dir: str, ckpt_name: str, task: str, loss: str, sigma: float, reg: str) -> str:
    candidates = [
        os.path.join(ckpt_dir, ckpt_name),
        os.path.join(ckpt_dir, "final_ckpts", ckpt_name),
    ]

    if task == "deblurring":
        legacy = f"recons_deblurring_loss_{loss}_model_clip_denoiser_sigma_{sigma}_reg_{reg}.pth"
    else:
        legacy = f"recons_loss_{loss}_model_clip_denoiser_sigma_{sigma}_reg_{reg}.pth"

    candidates.extend([
        os.path.join(ckpt_dir, legacy),
        os.path.join(ckpt_dir, "final_ckpts", legacy),
    ])

    for path in candidates:
        if os.path.exists(path):
            return path

    joined = "\n".join(candidates)
    raise FileNotFoundError(f"Checkpoint not found. Tried:\n{joined}")


def sanitize_filename(value: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(value))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    defaults = task_defaults(args.task)
    loss_name = defaults["loss"] if args.loss is None else args.loss
    reg_name = defaults["reg"] if args.reg is None else args.reg
    method_name = f"Ours_{loss_name}"
    if reg_name == "clip":
        reg_name = "equivariant"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    loader, split_name = setup_loader(args.dataset, args.img_size, args.batch_size)

    backbone = build_clip_denoiser(
        device=device,
        clip_model_name="RN50",
        aug_level=0.0,
    ).float().to(device)

    cfg = load_algo_config(args.algo_config, task=args.task, sigma=args.noise_sigma)
    model = dinv.unfolded.unfolded_builder(
        iteration="ADMM",
        data_fidelity=dinv.optim.data_fidelity.L2(),
        prior=dinv.optim.PnP(backbone),
        params_algo={
            "stepsize": cfg["stepsize"],
            "g_param": cfg["g_param"],
            "lambda": cfg["lambda"],
        },
        trainable_params=[],
        max_iter=int(cfg["max_iter"]),
        device=device,
    ).to(device)

    if loss_name == "gr2r":
        noise_model = dinv.physics.noise.PoissonNoise(gain=args.noise_sigma, clip_positive=True).to(device)
        model = dinv.loss.R2RLoss(noise_model=noise_model, alpha=0.2).adapt_model(model)

    ckpt_path = args.ckpt_path
    if ckpt_path is None:
        ckpt_name = default_ckpt_name(args.task, loss_name, args.noise_sigma, reg_name)
        ckpt_path = find_checkpoint(args.ckpt_dir, ckpt_name, args.task, loss_name, args.noise_sigma, reg_name)

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded weights from: {ckpt_path}")

    physics = build_physics(args.task, args.img_size, args.noise_sigma, device)

    psnr_fn = dinv.metric.PSNR(max_pixel=1.0)
    ssim_fn = dinv.metric.SSIM()
    total_psnr = 0.0
    total_ssim = 0.0
    num_samples = 0

    mat_dir = None
    print(args.save_mats)
    if args.save_mats:
        mats_root = args.mats_root if args.mats_root is not None else os.path.join("results", args.task, "mats")
        ds = sanitize_filename(args.dataset)
        sg = sanitize_filename(f"{float(args.noise_sigma):.2f}")
        method = sanitize_filename(method_name)
        mat_dir = os.path.join(mats_root, ds, f"sigma_{sg}", method)
        os.makedirs(mat_dir, exist_ok=True)

        print(f"Saving .mat files to: {mat_dir}")

    with torch.no_grad():
        for images in loader:
            images = images.to(device)
            bsz = images.size(0)

            y = physics(images)
            xhat = model(y, physics=physics)

            psnr_batch = psnr_fn(xhat, images)
            ssim_batch = ssim_fn(xhat, images)

            if psnr_batch.ndim == 0:
                psnr_batch = psnr_batch.repeat(bsz)
            if ssim_batch.ndim == 0:
                ssim_batch = ssim_batch.repeat(bsz)

            total_psnr += psnr_batch.sum().item()
            total_ssim += ssim_batch.sum().item()

            if args.save_mats and mat_dir is not None:
                base_idx = num_samples
                x_cpu = images.detach().cpu().float().numpy()
                y_cpu = y.detach().cpu().float().numpy()
                xr_cpu = xhat.detach().cpu().float().numpy()
                ps_cpu = psnr_batch.detach().cpu().float().numpy()
                ss_cpu = ssim_batch.detach().cpu().float().numpy()

                for i in range(bsz):
                    img_idx = base_idx + i
                    out_path = os.path.join(mat_dir, f"img_{img_idx:06d}.mat")
                    sio.savemat(
                        out_path,
                        {
                            "x_recon": xr_cpu[i],
                            "psnr": float(ps_cpu[i]),
                            "ssim": float(ss_cpu[i]),
                            "x_gt": x_cpu[i],
                            "y": y_cpu[i],
                            "sigma": float(args.noise_sigma),
                            "dataset": str(args.dataset),
                            "task": str(args.task),
                            "method": method_name,
                            "img_idx": int(img_idx),
                        },
                    )

            num_samples += bsz

    avg_psnr = total_psnr / max(1, num_samples)
    avg_ssim = total_ssim / max(1, num_samples)

    print("=" * 35)
    print(f"RESULTS {args.task.upper()} - {args.dataset.upper()} ({split_name.upper()})")
    print(f"PSNR: {avg_psnr:.2f} dB")
    print(f"SSIM: {avg_ssim:.4f}")
    if args.save_mats and mat_dir is not None:
        print(f"Saved .mat files to: {mat_dir}")
    print("=" * 35)


if __name__ == "__main__":
    main()
