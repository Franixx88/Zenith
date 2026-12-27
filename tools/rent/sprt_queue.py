"""Run a queue of SPRT matches in parallel on one machine.

Each job is an independent tools/engine_test.py run. Jobs start while their
concurrency fits in the core budget, so several SPRTs share a large machine.
A job may require another job's decision (for stacked candidates); if that
decision differs, the job is skipped. Re-running the script resumes: finished
jobs are kept, interrupted ones are moved aside and restarted.

    python tools/rent/sprt_queue.py tools/rent/jobs.json --cores 30
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def decision(directory: Path) -> str | None:
    summary = directory / "summary.json"
    if not summary.exists():
        return None
    return json.loads(summary.read_text(encoding="utf-8")).get("sprt_decision", "invalid")


def expand(value: str) -> str:
    return value.replace("{root}", str(ROOT))


def command(job: dict, defaults: dict, out: Path, bins: Path, fastchess: str) -> list[str]:
    exe = ".exe" if os.name == "nt" else ""
    cfg = defaults | job
    argv = [sys.executable, str(ROOT / "tools/engine_test.py"),
            str(bins / f"{cfg['candidate']}{exe}"), str(bins / f"{cfg['baseline']}{exe}"), str(out),
            "--fastchess", fastchess, "--tc", cfg["tc"], "--concurrency", str(cfg["concurrency"]),
            "--threads", str(cfg["threads"]), "--hash", str(cfg["hash"]),
            "--pairs", str(cfg["pairs"]), "--timeout", str(cfg["timeout"]),
            "--seed", str(cfg["seed"])]
    if cfg.get("sprt"):
        argv += ["--sprt", *map(str, cfg["sprt"])]
    for side in ("candidate", "baseline"):
        for item in [*cfg.get("options", []), *cfg.get(f"{side}_options", [])]:
            argv += [f"--{side}-option", expand(item)]
    return argv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs")
    parser.add_argument("--cores", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="concurrent games in total (default: logical CPUs / 2)")
    parser.add_argument("--bins", default=str(ROOT / "target/rent/bins"))
    parser.add_argument("--matches", default=str(ROOT / "target/rent/matches"))
    parser.add_argument("--fastchess", default=str(ROOT / "target/fastchess/fastchess"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    spec = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    defaults, jobs = spec["defaults"], spec["jobs"]
    names = [job["name"] for job in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("job names must be unique")
    matches, bins = Path(args.matches), Path(args.bins)
    matches.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        concurrency = (defaults | job)["concurrency"] * (defaults | job)["threads"]
        if concurrency > args.cores:
            raise SystemExit(f"{job['name']}: needs {concurrency} cores, budget is {args.cores}")
        for side in ("candidate", "baseline"):
            path = bins / ((defaults | job)[side] + (".exe" if os.name == "nt" else ""))
            if not path.exists():
                raise SystemExit(f"{job['name']}: missing binary {path}")
        for required in job.get("requires", {}):
            if required not in names:
                raise SystemExit(f"{job['name']}: unknown requirement {required}")

    def log(text: str) -> None:
        line = f"{time.strftime('%F %T')} {text}"
        print(line, flush=True)
        with (matches / "queue.log").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    pending = list(jobs)
    running: dict[str, tuple[subprocess.Popen, int]] = {}
    results: dict[str, str] = {}
    for job in jobs:  # resume: keep finished, move interrupted aside
        out = matches / job["name"]
        if (found := decision(out)) is not None:
            results[job["name"]] = found
            pending.remove(job)
            log(f"{job['name']}: kept earlier result {found}")
        elif out.exists() and not args.dry_run:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            out.rename(out.with_name(f"{out.name}.interrupted-{stamp}"))
            log(f"{job['name']}: moved interrupted run aside")

    while pending or running:
        for name, (process, _) in list(running.items()):
            if process.poll() is not None:
                results[name] = decision(matches / name) or "invalid"
                del running[name]
                log(f"{name}: {results[name]} (runner exit {process.returncode})")
        used = sum(cores for _, cores in running.values())
        for job in list(pending):
            needs = job.get("requires", {})
            if any(req not in results for req in needs):
                continue
            if any(results[req] != want for req, want in needs.items()):
                pending.remove(job)
                results[job["name"]] = "skipped"
                log(f"{job['name']}: skipped, requirement not met {needs}")
                continue
            cfg = defaults | job
            cores = cfg["concurrency"] * cfg["threads"]
            if used + cores > args.cores:
                continue
            out = matches / job["name"]
            argv = command(job, defaults, out, bins, args.fastchess)
            pending.remove(job)
            if args.dry_run:
                print(" ".join(argv))
                results[job["name"]] = "H1"
                continue
            runner_log = (matches / f"{job['name']}.runner.log").open("w", encoding="utf-8")
            running[job["name"]] = (subprocess.Popen(argv, stdout=runner_log, stderr=subprocess.STDOUT, cwd=ROOT), cores)
            used += cores
            log(f"{job['name']}: started {cfg['candidate']} vs {cfg['baseline']} on {cores} cores")
        if running:
            time.sleep(10)
        elif pending and not args.dry_run:
            blocked = ", ".join(job["name"] for job in pending)
            raise SystemExit(f"cannot schedule: {blocked}")
    log("queue finished: " + ", ".join(f"{k}={v}" for k, v in results.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
