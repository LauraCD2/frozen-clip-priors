import argparse
import os
from typing import Dict, List

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio


TASK_TO_ROOT = {
    "demosaicing": "results/demosaicing/mats",
    "deblurring": "results/deblurring/mats",
}

KEY_TO_TITLE = {
    "measurement": "Measurement",
    "dpir": "DPIR",
    "pnpclip": "Transfer CLIP",
    "gspnp": "GSPnP",
    "ram": "RAM",
    "ours": "Ours (Self)",
    "supervised": "Ours (Sup)",
    "reference": "Reference",
}

FOLDER_TO_KEY = {
    "DPIR": "dpir",
    "GSPnP": "gspnp",
    "RAM": "ram",
    "CLIP": "pnpclip",
    "Ours": "ours",
    "Ours_self": "ours",
    "Ours_gr2r": "ours",
    "Ours_sup": "supervised",
    "Supervised": "supervised",
}

KEY_ALIASES = {
    "dpir": "dpir",
    "gspnp": "gspnp",
    "ram": "ram",
    "clip": "pnpclip",
    "pnpclip": "pnpclip",
    "ours": "ours",
    "self": "ours",
    "supervised": "supervised",
    "sup": "supervised",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one qualitative figure from mats for a given scenario.")
    parser.add_argument(
        "--task",
        type=str,
        default="demosaicing",
        choices=["demosaicing", "deblurring"],
        help="Task (default: demosaicing).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="BSDS500",
        help="Dataset name as folder under mats root (default: BSDS500).",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.01,
        help="Noise sigma (default: 0.01).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["CLIP", "DPIR", "GSPnP", "Ours_sup"],
        help="Methods to display (default: CLIP DPIR GSPnP Ours_sup).",
    )
    parser.add_argument(
        "--indices",
        type=int,
        nargs="+",
        default=None,
        help="Explicit image indices to display, e.g. --indices 13 19 2",
    )
    parser.add_argument("--rows", type=int, default=3, help="Used only when --indices is not provided.")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--spacing", type=float, default=0.01)
    parser.add_argument("--out", type=str, default=None, help="Output path (.png or .pdf).")
    return parser.parse_args()


def sigma_dir(noise_sigma: float) -> str:
    return f"sigma_{float(noise_sigma):.2f}"


def find_dataset_dir(mats_root: str, dataset: str) -> str:
    if not os.path.isdir(mats_root):
        raise FileNotFoundError(f"Missing mats root: {mats_root}")

    for name in os.listdir(mats_root):
        full = os.path.join(mats_root, name)
        if os.path.isdir(full) and name.lower() == dataset.lower():
            return full

    found = [d for d in os.listdir(mats_root) if os.path.isdir(os.path.join(mats_root, d))]
    raise FileNotFoundError(f"Dataset '{dataset}' not found in {mats_root}. Found: {found}")


def find_sigma_root(mats_root: str, dataset: str, noise_sigma: float) -> str:
    dataset_dir = find_dataset_dir(mats_root, dataset)
    root = os.path.join(dataset_dir, sigma_dir(noise_sigma))
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Missing sigma directory: {root}")
    return root


def normalize_method_key(name: str) -> str:
    if name in FOLDER_TO_KEY:
        return FOLDER_TO_KEY[name]
    lower = name.lower()
    if lower in KEY_ALIASES:
        return KEY_ALIASES[lower]
    raise ValueError(f"Unsupported method name: {name}")


def map_available_folders(sigma_root: str) -> Dict[str, str]:
    available: Dict[str, str] = {}
    for folder in sorted(os.listdir(sigma_root)):
        full = os.path.join(sigma_root, folder)
        if not os.path.isdir(full):
            continue
        if folder in FOLDER_TO_KEY:
            available[FOLDER_TO_KEY[folder]] = folder
    return available


def load_mat(path: str) -> dict:
    return sio.loadmat(path)


def to_float(x):
    try:
        return float(np.squeeze(x))
    except Exception:
        return None


def chw_to_hwc(arr: np.ndarray) -> np.ndarray:
    a = np.array(arr)

    if a.ndim == 2:
        return np.clip(a, 0.0, 1.0)

    if a.ndim == 3:
        if a.shape[0] in (1, 3, 4) and a.shape[1] > 4 and a.shape[2] > 4:
            a = np.transpose(a, (1, 2, 0))
        if a.shape[2] == 4:
            a = a[:, :, :3]
        if a.shape[2] == 1:
            a = a[:, :, 0]
        return np.clip(a, 0.0, 1.0)

    raise ValueError(f"Unsupported image shape: {a.shape}")


def annotate_metric(ax, psnr: float, ssim: float, fontsize: int = 14) -> None:
    text = ax.text(
        0.02,
        0.04,
        f"{psnr:.2f} | {ssim:.3f}",
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color="white",
        va="bottom",
        ha="left",
    )
    text.set_path_effects([pe.withStroke(linewidth=2.5, foreground="black")])


def resolve_indices(base_dir: str, explicit_indices: List[int], rows: int) -> List[int]:
    if explicit_indices is not None and len(explicit_indices) > 0:
        return explicit_indices

    mats = sorted(
        f for f in os.listdir(base_dir) if f.startswith("img_") and f.endswith(".mat")
    )
    if not mats:
        raise RuntimeError(f"No img_*.mat files found in {base_dir}")

    indices = []
    for f in mats[:rows]:
        idx = int(f.replace("img_", "").replace(".mat", ""))
        indices.append(idx)
    return indices


def make_figure(grid, col_titles, save_path: str, dpi: int, hspace: float) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    n_rows = len(grid)
    n_cols = len(grid[0])
    fig, axs = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.15 * n_cols, 2.15 * n_rows),
        dpi=dpi,
        gridspec_kw={"wspace": -0.3, "hspace": hspace},
    )

    if n_rows == 1:
        axs = np.expand_dims(axs, 0)
    if n_cols == 1:
        axs = np.expand_dims(axs, 1)

    for col in range(n_cols):
        axs[0, col].set_title(col_titles[col], fontsize=18, fontweight="bold")

    for r in range(n_rows):
        for c in range(n_cols):
            ax = axs[r, c]
            cell = grid[r][c]
            ax.imshow(cell["img"])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")
            if cell.get("psnr") is not None and cell.get("ssim") is not None:
                annotate_metric(ax, cell["psnr"], cell["ssim"], fontsize=14)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01, wspace=-0.3, hspace=hspace)
    fig.savefig(save_path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def default_output(task: str, noise_sigma: float, methods: List[str]) -> str:
    methods_tag = "_".join(methods)
    filename = f"sigma_{noise_sigma:.2f}_{methods_tag}_visual.png"
    return os.path.join("results", task, "pngs", filename)


def main() -> None:
    args = parse_args()

    mats_root = TASK_TO_ROOT[args.task]
    sigma_root = find_sigma_root(mats_root, args.dataset, args.noise)
    available = map_available_folders(sigma_root)
    if not available:
        raise RuntimeError(f"No method folders detected in {sigma_root}")

    desired_keys = [normalize_method_key(name) for name in args.methods]
    desired_keys = [k for k in desired_keys if k not in ("measurement", "reference")]

    missing = [k for k in desired_keys if k not in available]
    if missing:
        raise RuntimeError(f"Requested methods not found for this scenario: {missing}. Available: {available}")

    base_key = desired_keys[0]
    base_dir = os.path.join(sigma_root, available[base_key])
    indices = resolve_indices(base_dir, args.indices, args.rows)

    ordered = ["measurement"] + desired_keys + ["reference"]
    grid = []

    for idx in indices:
        filename = f"img_{idx:06d}.mat"
        base_mat = load_mat(os.path.join(base_dir, filename))
        if "y" not in base_mat or "x_gt" not in base_mat:
            raise RuntimeError(f"Missing 'y' or 'x_gt' in {os.path.join(base_dir, filename)}")

        row = {
            "measurement": {"img": chw_to_hwc(base_mat["y"]), "psnr": None, "ssim": None},
            "reference": {"img": chw_to_hwc(base_mat["x_gt"]), "psnr": None, "ssim": None},
        }

        for key in desired_keys:
            folder = available[key]
            path = os.path.join(sigma_root, folder, filename)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing mat file for method '{key}': {path}")

            mat = load_mat(path)
            if "x_recon" not in mat:
                raise RuntimeError(f"Missing 'x_recon' in {path}")

            row[key] = {
                "img": chw_to_hwc(mat["x_recon"]),
                "psnr": to_float(mat.get("psnr", None)),
                "ssim": to_float(mat.get("ssim", None)),
            }

        grid.append([row[k] for k in ordered])

    col_titles = [KEY_TO_TITLE.get(k, k) for k in ordered]
    out_path = args.out if args.out is not None else default_output(args.task, args.noise, desired_keys)
    make_figure(grid=grid, col_titles=col_titles, save_path=out_path, dpi=args.dpi, hspace=args.spacing)

    print("OK")
    print("Figure:", out_path)
    print("Task:", args.task)
    print("Dataset:", args.dataset)
    print("Sigma:", f"{args.noise:.2f}")
    print("Methods:", " | ".join(desired_keys))
    print("Indices:", indices)
    print("Reading mats from:", sigma_root)


if __name__ == "__main__":
    main()
