"""Measure the AutoEdge container baseline without running a task."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from edge_sandbox import JetsonSandboxConfig, measure_idle_sandbox


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--interval", type=float)
    args = parser.parse_args()
    config = JetsonSandboxConfig.from_env()
    if args.interval is not None:
        config = replace(
            config, resource_sample_interval_seconds=args.interval
        )
    result = measure_idle_sandbox(args.duration, config)
    usage = result.resource_usage
    raw_path = (
        Path(config.resource_sample_dir) / f"{result.task_id}.csv"
    ).resolve()
    docker_stats_path = (
        Path(config.docker_stats_dir) / f"{result.task_id}.log"
    ).resolve()
    tegrastats_path = (
        Path(config.tegrastats_dir) / f"{result.task_id}.log"
    ).resolve()
    print("AutoEdge idle-container measurement")
    print(f"Task ID: {result.task_id}")
    print(f"Requested duration: {args.duration:.3f}s")
    print(f"Measured duration: {result.timings.execution_seconds:.3f}s")
    print(f"Samples: {usage.sample_count}")
    print(f"Average CPU: {usage.average_cpu_percent:.4f}%")
    print(f"Peak CPU: {usage.peak_cpu_percent:.4f}%")
    print(f"Average memory: {usage.average_memory_bytes / 1024**2:.4f} MiB")
    print(f"Peak memory: {usage.peak_memory_bytes / 1024**2:.4f} MiB")
    print(f"Peak PIDs: {usage.peak_pids}")
    print(f"Startup: {result.timings.startup_seconds:.4f}s")
    print(f"Cleanup: {result.timings.cleanup_seconds:.4f}s")
    print(f"Raw samples: {raw_path}")
    print(f"Raw docker stats: {docker_stats_path}")
    print(f"Raw tegrastats: {tegrastats_path}")
    print(json.dumps(asdict(usage), indent=2, sort_keys=True))
    print("\nOriginal Docker stats output:")
    print("CPU %|MEM USAGE / LIMIT|MEM %|PIDS")
    if result.docker_stats_lines:
        for line in result.docker_stats_lines:
            print(line)
    else:
        print("(no docker stats samples captured)")
    print("\nOriginal Jetson tegrastats output:")
    if result.tegrastats_lines:
        for line in result.tegrastats_lines:
            print(line)
    else:
        print("(no tegrastats samples captured)")
    return 1 if usage.monitor_error or not usage.sample_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
