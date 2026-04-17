import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import Dict, List

import deepinv as dinv
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image

from libs.models import build_clip_denoiser


# =========================
# SCRIPT HYPERPARAMETERS
# =========================
TASK = "demosaicing"  # options: demosaicing, deblurring
DATASET = "BSDS500"     # options: BSDS500, DIV2K
NOISE_SIGMA = 0.01     # options expected by config: 0.01, 0.05
IMG_SIZE = 256
BATCH_SIZE = 8

# methods: single string ("ALL" or one method) or list of methods
METHODS_TO_TEST = ["ALL"]

SAVE_MATS = True
SAVE_EXAMPLE = False
SAVE_CSV = True

MATS_ROOT_BY_TASK = {
    "demosaicing": "results/demosaicing/mats",
    "deblurring": "results/deblurring/mats",
}
EXAMPLE_DIR_BY_TASK = {
    "demosaicing": "results/demosaicing/pngs",
    "deblurring": "results/deblurring/pngs",
}
CSV_DIR_BY_TASK = {
    "demosaicing": "results/demosaicing/csvs",
    "deblurring": "results/deblurring/csvs",
}
TASK_RESULTS_CSV_NAME = "results.csv"

CLIP_PRETRAINED_PATH = "trained_models/net_g_latest.pth"


PHYSICS_BY_TASK = {
    "demosaicing": {
        "clip_positive": False,
    },
    "deblurring": {
        "clip_positive": False,
        "psf_sigma": (1, 1),
        "angle": 0.0,
        "padding": "circular",
    },
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified SOTA evaluation for demosaicing and deblurring")
    parser.add_argument("--config", type=str, default="config_sota.json")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sigma_key(sigma: float) -> str:
    return f"{float(sigma):.2f}"


def sanitize_filename(value: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(value))


def get_sota_cfg(config: dict, task: str, method: str, sigma: float) -> dict:
    key = sigma_key(sigma)
    method_table = config["method_params"][task][method]
    if key not in method_table:
        raise ValueError(
            f"Sigma {sigma} not configured for task={task}, method={method}. "
            f"Allowed: {sorted(method_table.keys())}"
        )
    return method_table[key]


def setup_loader(dataset_name: str, img_size: int, batch_size: int):
    if dataset_name == "BSDS500":
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize((img_size, img_size)),
            ]
        )
        test_dataset = dinv.datasets.BSDS500(
            root="./bsds500_data",
            download=True,
            train=False,
            splits=None,
            transform=transform,
            rotate=False,
        )
        split_name = "test"
    elif dataset_name == "DIV2K":
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.CenterCrop((img_size, img_size)),
            ]
        )
        test_dataset = dinv.datasets.DIV2K(
            root="./div2k_data",
            mode="val",
            download=False,
            transform=transform,
        )
        split_name = "val"
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return test_loader, split_name


def setup_physics(config: dict, task: str, img_size: int, noise_sigma: float, device: torch.device):
    clip_positive = bool(PHYSICS_BY_TASK[task].get("clip_positive", False))
    noise_model = dinv.physics.noise.PoissonNoise(gain=noise_sigma, clip_positive=clip_positive).to(device)

    if task == "demosaicing":
        return dinv.physics.Demosaicing(
            img_size=(img_size, img_size),
            noise_model=noise_model,
            device=device,
        ).to(device)

    blur_cfg = PHYSICS_BY_TASK[task]
    psf = dinv.physics.blur.gaussian_blur(
        sigma=tuple(blur_cfg["psf_sigma"]),
        angle=float(blur_cfg.get("angle", 0.0)),
        device=device,
    )
    return dinv.physics.Blur(
        filter=psf,
        padding=blur_cfg.get("padding", "circular"),
        device=device,
        noise_model=noise_model,
    ).to(device)


def build_method_model(config: dict, task: str, method: str, sigma: float, device: torch.device):
    cfg = get_sota_cfg(config, task, method, sigma)

    if method == "GSPnP":
        denoiser = dinv.models.GSDRUNet(in_channels=3, out_channels=3, pretrained="download", device=device)
        prior = dinv.optim.PnP(denoiser=denoiser)
        return dinv.optim.optim_builder(
            iteration="ADMM",
            g_first=True,
            prior=prior,
            data_fidelity=dinv.optim.L2(),
            max_iter=int(cfg["max_iter"]),
            params_algo={
                "stepsize": float(cfg["stepsize"]),
                "g_param": float(cfg["g_param"]),
                "lambda": float(cfg["lambda"]),
            },
            verbose=False,
        )

    if method == "DPIR":
        denoiser = dinv.models.DRUNet(in_channels=3, out_channels=3, pretrained="download", device=device)
        prior = dinv.optim.PnP(denoiser=denoiser)
        return dinv.optim.optim_builder(
            iteration="ADMM",
            g_first=True,
            prior=prior,
            data_fidelity=dinv.optim.L2(),
            max_iter=int(cfg["max_iter"]),
            params_algo={
                "stepsize": float(cfg["stepsize"]),
                "g_param": float(cfg["g_param"]),
                "lambda": float(cfg["lambda"]),
            },
            verbose=False,
        )

    if method == "RAM":
        return dinv.models.RAM(pretrained=True, device=device)

    if method == "CLIP":
        denoiser = build_clip_denoiser(device=device, clip_model_name="RN50", aug_level=0.02)
        ckpt = torch.load(CLIP_PRETRAINED_PATH, map_location=device)
        denoiser.load_state_dict(ckpt["params"])
        prior = dinv.optim.PnP(denoiser=denoiser)
        return dinv.optim.optim_builder(
            iteration="ADMM",
            g_first=True,
            prior=prior,
            data_fidelity=dinv.optim.L2(),
            max_iter=int(cfg["max_iter"]),
            params_algo={
                "stepsize": float(cfg["stepsize"]),
                "g_param": float(cfg["g_param"]),
                "lambda": float(cfg["lambda"]),
            },
            verbose=False,
        )

    raise ValueError(f"Unsupported method: {method}")


def evaluate_model(
    model,
    data_loader,
    physics,
    device: torch.device,
    method_name: str,
    task: str,
    noise_sigma: float,
    save_example: bool,
    example_dir: str,
    save_mat: bool,
    mat_root: str,
    dataset: str,
):
    psnr_fn = dinv.metric.PSNR(max_pixel=1.0)
    ssim_fn = dinv.metric.SSIM()

    total_psnr = 0.0
    total_ssim = 0.0
    num_samples = 0

    mat_dir = None
    if save_mat:
        ds = sanitize_filename(dataset)
        mk = sanitize_filename(method_name)
        sg = sanitize_filename(sigma_key(noise_sigma))
        mat_dir = os.path.join(mat_root, ds, f"sigma_{sg}", mk)
        os.makedirs(mat_dir, exist_ok=True)

    for batch_idx, x in enumerate(data_loader):
        x = x.to(device)
        bsz = x.size(0)

        with torch.no_grad():
            y = physics(x)
            if isinstance(model, dinv.models.RAM):
                x_recon = model(y, physics)
            else:
                x_recon = model(y, physics=physics)

            x_recon = torch.clamp(x_recon, 0.0, 1.0)

            psnr_batch = psnr_fn(x_recon, x)
            ssim_batch = ssim_fn(x_recon, x)
            if psnr_batch.ndim == 0:
                psnr_batch = psnr_batch.repeat(bsz)
            if ssim_batch.ndim == 0:
                ssim_batch = ssim_batch.repeat(bsz)

            total_psnr += psnr_batch.sum().item()
            total_ssim += ssim_batch.sum().item()

            if save_example and batch_idx == 0:
                os.makedirs(example_dir, exist_ok=True)
                sigma_tag = sigma_key(noise_sigma)
                save_image(x[0], os.path.join(example_dir, f"sigma_{sigma_tag}_{method_name}_original.png"))
                save_image(y[0], os.path.join(example_dir, f"sigma_{sigma_tag}_{method_name}_measurement.png"))
                save_image(x_recon[0], os.path.join(example_dir, f"sigma_{sigma_tag}_{method_name}_recon.png"))

            if save_mat and mat_dir is not None:
                base_idx = num_samples
                x_cpu = x.detach().cpu().float().numpy()
                y_cpu = y.detach().cpu().float().numpy()
                xr_cpu = x_recon.detach().cpu().float().numpy()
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
                            "sigma": float(noise_sigma),
                            "dataset": str(dataset),
                            "task": str(task),
                            "method": str(method_name),
                            "img_idx": int(img_idx),
                        },
                    )

        num_samples += bsz

    avg_psnr = total_psnr / max(1, num_samples)
    avg_ssim = total_ssim / max(1, num_samples)
    return avg_psnr, avg_ssim, mat_dir


def save_results_csv(results: List[List], csv_dir: str, filename: str) -> None:
    os.makedirs(csv_dir, exist_ok=True)
    path = os.path.join(csv_dir, filename)
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["task", "method", "dataset", "noise_sigma", "psnr", "ssim"])
        writer.writerows(results)
    print(f"Results saved to: {path}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(args.seed)

    task = TASK
    dataset = DATASET
    noise_sigma = float(NOISE_SIGMA)
    img_size = int(IMG_SIZE)
    batch_size = int(BATCH_SIZE)
    methods = METHODS_TO_TEST

    if isinstance(methods, str) and methods == "ALL":
        methods = list(config["method_params"][task].keys())
    elif isinstance(methods, list) and len(methods) == 1 and methods[0] == "ALL":
        methods = list(config["method_params"][task].keys())

    save_mats = SAVE_MATS
    mats_root = MATS_ROOT_BY_TASK[task]
    example_dir = EXAMPLE_DIR_BY_TASK[task]
    csv_dir = CSV_DIR_BY_TASK[task]
    csv_name = TASK_RESULTS_CSV_NAME

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Task={task} Dataset={dataset} Sigma={noise_sigma}")

    test_loader, split_name = setup_loader(dataset, img_size, batch_size)
    physics = setup_physics(config, task, img_size, noise_sigma, device)

    results = []
    for method in methods:
        if method not in config["method_params"][task] and method != "RAM":
            raise ValueError(
                f"Method {method} not configured for task {task}. "
                f"Available: {list(config['method_params'][task].keys())}"
            )

        print("=" * 60)
        print(f"Evaluating method: {method}")
        model = build_method_model(config, task, method, noise_sigma, device)

        psnr, ssim, mat_dir = evaluate_model(
            model=model,
            data_loader=test_loader,
            physics=physics,
            device=device,
            method_name=method,
            task=task,
            noise_sigma=noise_sigma,
            save_example=SAVE_EXAMPLE,
            example_dir=example_dir,
            save_mat=save_mats,
            mat_root=mats_root,
            dataset=dataset,
        )

        print(f"{method} ({split_name}) -> PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}")
        if mat_dir is not None:
            print(f"Saved .mat files to: {mat_dir}")
        results.append([task, method, dataset, noise_sigma, psnr, ssim])

    if SAVE_CSV:
        save_results_csv(results, csv_dir=csv_dir, filename=csv_name)


if __name__ == "__main__":
    main()
