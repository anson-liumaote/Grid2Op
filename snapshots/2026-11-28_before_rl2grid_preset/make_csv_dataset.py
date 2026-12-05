"""Make an uncompressed copy of the Grid2Op dataset (~0.9 GB of .csv.bz2 -> ~4.5 GB of .csv).

Most of an episode reset is spent decompressing the scenario's .csv.bz2 files; Grid2Op reads a
plain .csv instead when one exists. The original dataset is left untouched: the copy goes next
to it as <name>_csv, and grid_env.GridEnv uses it automatically when it exists.

Example:
    python make_csv_dataset.py
"""
import bz2
import multiprocessing as mp
import os
import shutil
import sys

from grid_env import CSV_DATASET, ENV_NAME

SRC = os.path.expanduser(os.path.join("~", "data_grid2op", ENV_NAME))


def convert(args):
    src, dst = args
    with bz2.open(src, "rb") as fi, open(dst + ".part", "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
    os.replace(dst + ".part", dst)


def main():
    if os.path.exists(CSV_DATASET):
        sys.exit(f"{CSV_DATASET} already exists; delete it first to rebuild")
    tmp = CSV_DATASET + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    # everything except the scenario CSVs is copied as is
    shutil.copytree(SRC, tmp, ignore=lambda d, names: [n for n in names
                    if n.endswith(".csv.bz2") or n == "__pycache__"])
    jobs = []
    for root, _, files in os.walk(SRC):
        for f in files:
            if f.endswith(".csv.bz2"):
                rel = os.path.relpath(os.path.join(root, f), SRC)
                jobs.append((os.path.join(SRC, rel), os.path.join(tmp, rel[:-len(".bz2")])))
    print(f"decompressing {len(jobs)} files from {SRC}")
    with mp.Pool(os.cpu_count()) as pool:
        for i, _ in enumerate(pool.imap_unordered(convert, jobs, chunksize=16), 1):
            if i % 1000 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)
    os.rename(tmp, CSV_DATASET)  # only a complete copy gets the final name
    print(f"done: {CSV_DATASET}")


if __name__ == "__main__":
    main()
