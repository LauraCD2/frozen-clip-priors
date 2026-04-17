import csv
import os
from collections import defaultdict

import numpy as np
import scipy.io as sio


# =========================
# CONFIGURATION
# =========================
TASK_MATS_ROOTS = {
    "demosaicing": "results/demosaicing/mats",
}
#     "deblurring": "results/deblurring/mats",
# }

DATASETS = ["BSDS500"]
SIGMAS = ["sigma_0.01"]
METHODS = ["DPIR", "CLIP", "GSPnP", "Ours_sup"]

SAVE_CSV = True
OUT_CSV_BY_TASK = {
    "demosaicing": "results/demosaicing/csvs/mat_means_task_sigma_method.csv",
    "deblurring": "results/deblurring/csvs/mat_means_task_sigma_method.csv",
}
# =========================


def list_mat_files(folder: str) -> list:
    if not os.path.isdir(folder):
        return []
    return sorted(name for name in os.listdir(folder) if name.startswith("img_") and name.endswith(".mat"))


def read_psnr_ssim(mat_path: str):
    try:
        mat = sio.loadmat(mat_path)
        if "psnr" not in mat or "ssim" not in mat:
            return None, None
        psnr = float(np.squeeze(mat["psnr"]))
        ssim = float(np.squeeze(mat["ssim"]))
        if not np.isfinite(psnr) or not np.isfinite(ssim):
            return None, None
        return psnr, ssim
    except Exception:
        return None, None


def collect_folder_values(folder: str):
    psnrs, ssims = [], []
    n_missing = 0
    files = list_mat_files(folder)

    for filename in files:
        psnr, ssim = read_psnr_ssim(os.path.join(folder, filename))
        if psnr is None or ssim is None:
            n_missing += 1
            continue
        psnrs.append(psnr)
        ssims.append(ssim)

    return {
        "psnrs": psnrs,
        "ssims": ssims,
        "n_total": len(files),
        "n_used": len(psnrs),
        "n_missing": n_missing,
    }


def stats_from_values(psnrs: list, ssims: list, n_total: int, n_missing: int) -> dict:
    n_used = len(psnrs)
    if n_used == 0:
        return {
            "mean_psnr": None,
            "std_psnr": None,
            "mean_ssim": None,
            "std_ssim": None,
            "n_total": n_total,
            "n_used": n_used,
            "n_missing": n_missing,
        }

    return {
        "mean_psnr": float(np.mean(psnrs)),
        "std_psnr": float(np.std(psnrs)),
        "mean_ssim": float(np.mean(ssims)),
        "std_ssim": float(np.std(ssims)),
        "n_total": n_total,
        "n_used": n_used,
        "n_missing": n_missing,
    }


def collect_dataset_level_rows() -> list:
    rows = []
    for task, mats_root in TASK_MATS_ROOTS.items():
        for dataset in DATASETS:
            for sigma in SIGMAS:
                for method in METHODS:
                    folder = os.path.join(mats_root, dataset, sigma, method)
                    values = collect_folder_values(folder)
                    if values["n_total"] == 0:
                        continue

                    stats = stats_from_values(
                        psnrs=values["psnrs"],
                        ssims=values["ssims"],
                        n_total=values["n_total"],
                        n_missing=values["n_missing"],
                    )
                    rows.append(
                        {
                            "task": task,
                            "dataset": dataset,
                            "sigma": sigma,
                            "method": method,
                            "_psnrs": values["psnrs"],
                            "_ssims": values["ssims"],
                            **stats,
                        }
                    )
    return rows


def aggregate_by_task_sigma_method(dataset_rows: list) -> list:
    grouped = defaultdict(lambda: {"psnrs": [], "ssims": [], "n_total": 0, "n_missing": 0, "datasets": set()})

    for row in dataset_rows:
        key = (row["task"], row["sigma"], row["method"])
        group = grouped[key]
        group["n_total"] += row["n_total"]
        group["n_missing"] += row["n_missing"]
        group["datasets"].add(row["dataset"])
        group["psnrs"].extend(row.get("_psnrs", []))
        group["ssims"].extend(row.get("_ssims", []))

    aggregated = []
    for (task, sigma, method), group in sorted(grouped.items()):
        stats = stats_from_values(
            psnrs=group["psnrs"],
            ssims=group["ssims"],
            n_total=group["n_total"],
            n_missing=group["n_missing"],
        )
        aggregated.append(
            {
                "task": task,
                "sigma": sigma,
                "method": method,
                "n_datasets": len(group["datasets"]),
                **stats,
            }
        )

    return aggregated


def print_summary(rows: list) -> None:
    print("\n================= AVERAGES BY TASK | SIGMA | METHOD =================")
    if not rows:
        print("No valid .mat entries found for current configuration.")
        print("======================================================================\n")
        return

    for row in rows:
        if row["mean_psnr"] is None:
            print(
                f"{row['task']} | {row['sigma']} | {row['method']}: "
                f"NO VALID DATA (n_total={row['n_total']})"
            )
            continue

        print(
            f"{row['task']} | {row['sigma']} | {row['method']}: "
            f"PSNR={row['mean_psnr']:.2f}+-{row['std_psnr']:.2f} | "
            f"SSIM={row['mean_ssim']:.4f}+-{row['std_ssim']:.4f} | "
            f"n={row['n_used']}/{row['n_total']} missing={row['n_missing']} "
            f"datasets={row['n_datasets']}"
        )

    print("======================================================================\n")


def save_csv(rows: list, out_csv: str) -> None:
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "task",
                "sigma",
                "method",
                "n_datasets",
                "mean_psnr",
                "std_psnr",
                "mean_ssim",
                "std_ssim",
                "n_total",
                "n_used",
                "n_missing",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["task"],
                    row["sigma"],
                    row["method"],
                    row["n_datasets"],
                    "" if row["mean_psnr"] is None else f"{row['mean_psnr']:.6f}",
                    "" if row["std_psnr"] is None else f"{row['std_psnr']:.6f}",
                    "" if row["mean_ssim"] is None else f"{row['mean_ssim']:.6f}",
                    "" if row["std_ssim"] is None else f"{row['std_ssim']:.6f}",
                    row["n_total"],
                    row["n_used"],
                    row["n_missing"],
                ]
            )

    print(f"CSV saved to: {out_csv}")


def split_rows_by_task(rows: list) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task"]].append(row)
    return grouped


def main() -> None:
    dataset_rows = collect_dataset_level_rows()
    aggregated_rows = aggregate_by_task_sigma_method(dataset_rows)
    print_summary(aggregated_rows)

    if SAVE_CSV:
        rows_by_task = split_rows_by_task(aggregated_rows)
        for task, rows in rows_by_task.items():
            out_csv = OUT_CSV_BY_TASK.get(task)
            if out_csv is None:
                continue
            save_csv(rows, out_csv)


if __name__ == "__main__":
    main()
