"""Fetch the eight published Excel files for Figure 3, checking Figshare's hashes."""

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def download():
    folder = ROOT / "work" / "data"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, checksum) in json.loads((ROOT / "data.json").read_text()).items():
        path = folder / name
        if not path.exists():
            print("Downloading", name, flush=True)
            temp = path.with_suffix(".part")
            for host in ["ndownloader.figshare.com", "figshare.com/ndownloader"]:
                status = subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "2",
                        "--max-time",
                        "120",
                        url.replace("ndownloader.figshare.com", host),
                        "-o",
                        str(temp),
                    ]
                )
                if (
                    status.returncode == 0
                    and hashlib.md5(temp.read_bytes()).hexdigest() == checksum
                ):
                    temp.replace(path)
                    break
        if not path.exists() or hashlib.md5(path.read_bytes()).hexdigest() != checksum:
            raise SystemExit(
                f"Missing or incorrect {path}. Copy the original workbook from Figshare v2 to this path and rerun."
            )
    print("Verified all eight workbooks.")


if __name__ == "__main__":
    download()
