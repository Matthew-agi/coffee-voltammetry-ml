"""Run one or more assessments in isolated, restartable work directories."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from download import ROOT, download

WORK = ROOT / "work"
SOURCE = ROOT / "experiments"
STAGES = {
    "core": ("cycles", ["baseline", "run", "audit", "founder"]),
    "features": ("features", ["classic", "check"]),
    "resolution": (
        "resolution",
        ["linear", "fixed", "spacing", "sparse", "compact", "predict"],
    ),
    "shuffle": ("features", ["perm"]),
    "networks": ("features", ["neural CNN", "neural GRU", "chart"]),
    "attention": ("attention", ["test", "inner", "matched", "scores", "report"]),
    "grid": (
        "resolution",
        [
            "grid 0 1 outside",
            "grid 0 1 inner",
            *[f"refine {n}" for n in range(4)],
            "report --strict",
            "verify",
        ],
    ),
    "curves": ("curves", ["sweep 0.003", "sweep 0.01", "sweep 0.03", "plot"]),
    "schedules": ("schedules", ["launch {workers}", "plot", "report"]),
    "patience": (
        "patience",
        [
            "experiment",
            "controls {workers}",
            "matched",
            "analyze",
            "figures",
            "paired",
            "viewer",
            "verify",
        ],
    ),
    "depth": ("depth", ["depth", "results", "plot"]),
    "full": (
        "full",
        ["full", "sweep", "patience", "analyze", "showinput", "visuals", "verify"],
    ),
}
PREREQUISITES = {
    "networks": ["features"],
    "grid": ["resolution", "networks"],
    "full": ["depth"],
}
BASIC = ["core", "features", "resolution"]


def execute(folder, command):
    script, *args = command.split()
    location = WORK / folder
    log = location / (command.replace(" ", "_") + ".log")
    print(f"Running {folder}/{command}  ({log.relative_to(ROOT)})", flush=True)
    with log.open("w") as stream:
        proc = subprocess.run(
            [sys.executable, script + ".py", *args],
            cwd=location,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        raise SystemExit(log.read_text()[-1800:] + "\nSee " + str(log))


def prepare():
    download()
    for folder in SOURCE.iterdir():
        if not folder.is_dir() or folder.name.startswith("_"):
            continue
        dest = WORK / folder.name
        shutil.copytree(
            folder,
            dest,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        if folder.name not in ("cycles", "features"):
            shutil.copy2(SOURCE / "features/common.py", dest)
    for folder in ("attention", "depth", "patience", "full"):
        shutil.copy2(SOURCE / "features/nets.py", WORK / folder)
    for shared in ("full/full.py", "resolution/compact.py"):
        shutil.copy2(SOURCE / shared, WORK / "attention")
    # Extract once. Give each experiment an independent input file.
    execute("cycles", "extract")
    for folder in {s[0] for s in STAGES.values()} - {"cycles"}:
        shutil.copy2(WORK / "cycles/raw.npz", WORK / folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*", choices=["basic", "all", *STAGES])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ.update(
        COFFEE_WORKERS=str(args.workers),
        PYTHONPATH=str(WORK / "features"),
        MPLBACKEND="Agg",
    )
    prepare()
    complete = set()

    def run(stage):
        if stage in complete:
            return
        for dep in PREREQUISITES.get(stage, []):
            run(dep)
        folder, commands = STAGES[stage]
        if stage == "full":
            dest = WORK / "full/baseline"
            dest.mkdir(exist_ok=True)
            for name in ["summary", "choices", "curves"]:
                shutil.copy2(WORK / "depth" / (name + ".csv"), dest)
        for cmd in commands:
            execute(folder, cmd.format(workers=args.workers))
        complete.add(stage)

    for request in args.stages or ["basic"]:
        for stage in {"basic": BASIC, "all": list(STAGES)}.get(request, [request]):
            run(stage)
    if "core" in complete:
        from check_results import verify

        verify(WORK)
    if "resolution" in complete:
        for script in ["compact", "predict"]:
            print((WORK / "resolution" / (script + ".log")).read_text().strip())
    print("Finished. See work/ for predictions, scores and logs.")


if __name__ == "__main__":
    main()
