"""Fetch official CAMUS phase images, labels, and optionally image sequences."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile

API = "https://humanheart-project.creatis.insa-lyon.fr/database/api/v1"
IMAGE_FOLDER = "63fde55f73e9f004868fb7ac"
SPLIT_FILES = {
    "train": "66e28049961576b1bad4e9d5",
    "val": "66e28049961576b1bad4e9d8",
    "test": "66e28049961576b1bad4e9d2",
}
LICENSE_FILE = "66e2908e961576b1bad4eddd"


def get(path, **query):
    url = f"{API}/{path}"
    if query:
        url += "?" + urlencode(query)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=40) as response:
                return response.read()
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def atomic_write(path, content):
    stage = path.with_suffix(path.suffix + ".tmp")
    stage.write_bytes(content)
    stage.replace(path)


def fetch(root: Path, include_sequences: bool = False):
    root.mkdir(parents=True, exist_ok=True)
    atomic_write(root / "LICENSE_TERMS.md", get(f"item/{LICENSE_FILE}/download"))
    splits = {
        split: get(f"item/{item}/download").decode().split()
        for split, item in SPLIT_FILES.items()
    }
    ids = set().union(*splits.values())
    if len(ids) != sum(map(len, splits.values())):
        raise ValueError("The official CAMUS patient lists overlap.")
    atomic_write(root / "splits.json", json.dumps(splits, indent=2).encode())
    dirs = json.loads(
        get("folder", parentType="folder", parentId=IMAGE_FOLDER, limit=0)
    )
    folders = {folder["name"]: folder["_id"] for folder in dirs}

    def prepare(patient):
        phase_files = [
            f"{patient}_{view}_{phase}.nii.gz"
            for view in ("2CH", "4CH")
            for phase in ("ED", "ES")
        ]
        if include_sequences:
            phase_files.extend(
                f"{patient}_{view}_half_sequence.nii.gz" for view in ("2CH", "4CH")
            )
        missing = [name for name in phase_files if not (root / name).exists()]
        meta = root / f"{patient}_ef.txt"
        if not missing and meta.exists():
            return []
        items = {
            row["name"]: row["_id"]
            for row in json.loads(get("item", folderId=folders[patient], limit=20))
        }
        if not meta.exists():
            cfg = get(f"item/{items['Info_4CH.cfg']}/download").decode()
            values = dict(
                line.split(":", 1) for line in cfg.splitlines() if ":" in line
            )
            ef = float(values["EF"])
            if not 0 <= ef <= 100:
                raise ValueError(f"Invalid published ejection fraction for {patient}.")
            atomic_write(meta, f"{ef}\n".encode())
        return [(name, items[name]) for name in missing]

    with ThreadPoolExecutor(max_workers=16) as pool:
        items = []
        for index, rows in enumerate(pool.map(prepare, sorted(ids)), 1):
            items.extend(rows)
            if index % 50 == 0:
                print(f"Checked metadata for {index}/{len(ids)} patients", flush=True)

    def download(group):
        data = get(
            "resource/download",
            resources=json.dumps(
                {"item": [key for _, key in group]}, separators=(",", ":")
            ),
        )
        with ZipFile(BytesIO(data)) as archive:
            if set(archive.namelist()) != {name for name, _ in group}:
                raise ValueError(
                    "The server returned an unexpected set of CAMUS frames."
                )
            for name, _ in group:
                atomic_write(root / name, archive.read(name))
        return len(group)

    group_size = 12 if include_sequences else 48
    groups = [items[i : i + group_size] for i in range(0, len(items), group_size)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        done = 0
        for count in pool.map(download, groups):
            done += count
            if done % (5 * group_size) == 0 or done == len(items):
                print(f"Downloaded {done}/{len(items)} missing image files", flush=True)
    print({split: len(patients) for split, patients in splits.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sequences", action="store_true")
    args = parser.parse_args()
    fetch(args.directory, include_sequences=args.sequences)
