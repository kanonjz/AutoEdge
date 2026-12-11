"""Remote Docker sandbox controller for AutoEdge Jetson execution."""

from __future__ import annotations

import json
import os
import shlex
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Optional


DEFAULT_JETSON_USER = "nvidia"
DEFAULT_JETSON_PORT = 22


@dataclass(frozen=True)
class JetsonSandboxConfig:
    host: str
    username: str
    password: Optional[str] = None
    key_filename: Optional[str] = None
    port: int = 22
    remote_root: str = "/home/nvidia/Desktop/edge_agent/sandbox_tasks"
    remote_assets_root: str = "/home/nvidia/Desktop/edge_agent"
    image: str = "autoedge-jetson:latest"
    runtime: str = "nvidia"
    memory: str = "4g"
    memory_swap: str = "4g"
    cpus: float = 4.0
    pids_limit: int = 512
    timeout_seconds: int = 600
    timing_log: str = "experiment_result/sandbox_overhead.jsonl"
    resource_sample_dir: str = "experiment_result/sandbox_resource_samples"
    docker_stats_dir: str = "experiment_result/docker_stats"
    tegrastats_dir: str = "experiment_result/tegrastats"
    resource_sample_interval_seconds: float = 0.25

    @classmethod
    def from_env(cls) -> "JetsonSandboxConfig":
        host = os.environ.get("AUTOEDGE_JETSON_HOST")
        if not host:
            raise ValueError("Set AUTOEDGE_JETSON_HOST to the Jetson hostname or IP address.")
        return cls(
            host=host,
            username=os.environ.get("AUTOEDGE_JETSON_USER", DEFAULT_JETSON_USER),
            password=os.environ.get("AUTOEDGE_JETSON_PASSWORD"),
            key_filename=os.environ.get("AUTOEDGE_JETSON_KEY"),
            port=int(os.environ.get("AUTOEDGE_JETSON_PORT", DEFAULT_JETSON_PORT)),
            remote_root=os.environ.get(
                "AUTOEDGE_SANDBOX_ROOT",
                "/home/nvidia/Desktop/edge_agent/sandbox_tasks",
            ),
            remote_assets_root=os.environ.get(
                "AUTOEDGE_ASSETS_ROOT", "/home/nvidia/Desktop/edge_agent"
            ),
            image=os.environ.get("AUTOEDGE_SANDBOX_IMAGE", "autoedge-jetson:latest"),
            runtime=os.environ.get("AUTOEDGE_DOCKER_RUNTIME", "nvidia"),
            memory=os.environ.get("AUTOEDGE_SANDBOX_MEMORY", "4g"),
            memory_swap=os.environ.get("AUTOEDGE_SANDBOX_MEMORY_SWAP", "4g"),
            cpus=float(os.environ.get("AUTOEDGE_SANDBOX_CPUS", "4")),
            pids_limit=int(os.environ.get("AUTOEDGE_SANDBOX_PIDS", "512")),
            timeout_seconds=int(os.environ.get("AUTOEDGE_SANDBOX_TIMEOUT", "600")),
            timing_log=os.environ.get(
                "AUTOEDGE_SANDBOX_TIMING_LOG",
                "experiment_result/sandbox_overhead.jsonl",
            ),
            resource_sample_dir=os.environ.get(
                "AUTOEDGE_SANDBOX_RESOURCE_DIR",
                "experiment_result/sandbox_resource_samples",
            ),
            docker_stats_dir=os.environ.get(
                "AUTOEDGE_DOCKER_STATS_DIR",
                "experiment_result/docker_stats",
            ),
            tegrastats_dir=os.environ.get(
                "AUTOEDGE_TEGRASTATS_DIR",
                "experiment_result/tegrastats",
            ),
            resource_sample_interval_seconds=float(
                os.environ.get("AUTOEDGE_SANDBOX_RESOURCE_INTERVAL", "0.25")
            ),
        )


@dataclass
class SandboxTimings:
    create_seconds: float = 0.0
    start_seconds: float = 0.0
    startup_seconds: float = 0.0
    execution_seconds: float = 0.0
    container_cleanup_seconds: float = 0.0
    workspace_cleanup_seconds: float = 0.0
    cleanup_seconds: float = 0.0


@dataclass
class ResourceSample:
    recorded_at_unix: float
    elapsed_seconds: float
    cpu_percent: float
    memory_usage_bytes: int
    memory_limit_bytes: int
    memory_percent: float
    pids: int


@dataclass
class ResourceUsage:
    sample_count: int = 0
    average_cpu_percent: float = 0.0
    peak_cpu_percent: float = 0.0
    average_memory_bytes: float = 0.0
    peak_memory_bytes: int = 0
    peak_memory_percent: float = 0.0
    peak_pids: int = 0
    monitor_error: str = ""


@dataclass
class SandboxResult:
    task_id: str
    container_name: str
    exit_code: int
    stdout: str
    stderr: str
    timings: SandboxTimings
    resource_usage: ResourceUsage = field(default_factory=ResourceUsage)
    resource_samples: list[ResourceSample] = field(default_factory=list)
    docker_stats_lines: list[str] = field(default_factory=list)
    tegrastats_lines: list[str] = field(default_factory=list)


def _quote(value: object) -> str:
    return shlex.quote(str(value))


def _run(
    ssh, command: str, *, timeout: Optional[int] = None, stream_stdout: bool = False
):
    _, stdout, stderr = ssh.exec_command(command, timeout=timeout)
    with ThreadPoolExecutor(max_workers=1) as pool:
        err_future = pool.submit(stderr.read)
        try:
            if stream_stdout:
                for line in stdout:
                    print(line, end="", flush=True)
                out = ""
            else:
                out = stdout.read().decode("utf-8", errors="replace")
        finally:
            stdout.close()
        err = err_future.result().decode("utf-8", errors="replace")
    return stdout.channel.recv_exit_status(), out, err


def _require_success(ssh, command: str, label: str, *, timeout=None) -> str:
    status, out, err = _run(ssh, command, timeout=timeout)
    if status != 0:
        detail = err.strip() or out.strip() or f"exit status {status}"
        raise RuntimeError(f"{label} failed: {detail}")
    return out


def _connect(config: JetsonSandboxConfig):
    try:
        import paramiko
    except ImportError as exc:
        raise RuntimeError("Install deployment dependency: pip install paramiko") from exc
    ssh = paramiko.SSHClient()
    ssh.load_system_host_keys()
    values = {
        "hostname": config.host,
        "port": config.port,
        "username": config.username,
        "password": config.password,
        "key_filename": config.key_filename,
        "timeout": 15,
    }
    ssh.connect(**{key: value for key, value in values.items() if value is not None})
    return ssh


def _get_remote_identity(ssh) -> tuple[int, int, tuple[int, ...]]:
    uid = int(_require_success(ssh, "id -u", "remote UID lookup").strip())
    gid = int(_require_success(ssh, "id -g", "remote GID lookup").strip())
    groups = tuple(
        sorted(
            {
                int(value)
                for value in _require_success(
                    ssh, "id -G", "remote group lookup"
                ).split()
                if value.isdigit()
            }
        )
    )
    return uid, gid, groups


def _container_create_command(
    config: JetsonSandboxConfig,
    container_name: str,
    remote_workspace: str,
    run_uid: int = 1000,
    run_gid: int = 1000,
    supplementary_gids: tuple[int, ...] = (),
) -> str:
    models = PurePosixPath(config.remote_assets_root) / "models"
    videos = PurePosixPath(config.remote_assets_root) / "videos"
    args = [
        "docker", "create", "--name", container_name,
        "--user", f"{run_uid}:{run_gid}",
        "--runtime", config.runtime,
        "--network", "none",
        "--memory", config.memory,
        "--memory-swap", config.memory_swap,
        "--cpus", str(config.cpus),
        "--pids-limit", str(config.pids_limit),
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=256m",
        "--mount",
        f"type=bind,source={remote_workspace},target=/workspace",
        "--mount",
        f"type=bind,source={models},target=/workspace/models,readonly=true",
        "--mount",
        f"type=bind,source={videos},target=/workspace/videos,readonly=true",
        "--workdir", "/workspace",
    ]
    for gid in supplementary_gids:
        if gid != run_gid:
            args.extend(["--group-add", str(gid)])
    args.extend([config.image, "sleep", "infinity"])
    return " ".join(_quote(arg) for arg in args)


def _size_to_bytes(value: str) -> int:
    units = {
        "B": 1, "kB": 1000, "MB": 1000**2, "GB": 1000**3,
        "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3,
    }
    value = value.strip()
    for unit in sorted(units, key=len, reverse=True):
        if value.endswith(unit):
            return int(float(value[: -len(unit)].strip()) * units[unit])
    return int(float(value))


def _parse_resource_sample(line: str, *, execution_started: float) -> ResourceSample:
    cpu, memory, memory_percent, pids = line.strip().split("|", 3)
    used, limit = (part.strip() for part in memory.split("/", 1))
    return ResourceSample(
        recorded_at_unix=time.time(),
        elapsed_seconds=time.perf_counter() - execution_started,
        cpu_percent=float(cpu.strip().removesuffix("%")),
        memory_usage_bytes=_size_to_bytes(used),
        memory_limit_bytes=_size_to_bytes(limit),
        memory_percent=float(memory_percent.strip().removesuffix("%")),
        pids=int(pids.strip()),
    )


def _collect_resource_samples(
    ssh,
    container_name: str,
    execution_started: float,
    stop_event: threading.Event,
    interval_seconds: float,
    samples: list[ResourceSample],
    errors: list[str],
    raw_lines: Optional[list[str]] = None,
) -> None:
    fmt = "{{.CPUPerc}}|{{.MemUsage}}|{{.MemPerc}}|{{.PIDs}}"
    command = (
        f"docker stats --no-stream --format {_quote(fmt)} "
        f"{_quote(container_name)}"
    )
    while not stop_event.is_set():
        try:
            status, out, err = _run(ssh, command, timeout=10)
            if status != 0:
                errors.append(err.strip() or out.strip() or f"exit status {status}")
                return
            line = next((line for line in out.splitlines() if line.strip()), "")
            if line:
                if raw_lines is not None:
                    raw_lines.append(line)
                samples.append(
                    _parse_resource_sample(line, execution_started=execution_started)
                )
        except Exception as exc:
            errors.append(str(exc))
            return
        stop_event.wait(max(interval_seconds, 0.05))


def _summarize_resource_usage(
    samples: list[ResourceSample], errors: list[str]
) -> ResourceUsage:
    if not samples:
        return ResourceUsage(monitor_error="; ".join(errors))
    return ResourceUsage(
        sample_count=len(samples),
        average_cpu_percent=sum(x.cpu_percent for x in samples) / len(samples),
        peak_cpu_percent=max(x.cpu_percent for x in samples),
        average_memory_bytes=sum(x.memory_usage_bytes for x in samples) / len(samples),
        peak_memory_bytes=max(x.memory_usage_bytes for x in samples),
        peak_memory_percent=max(x.memory_percent for x in samples),
        peak_pids=max(x.pids for x in samples),
        monitor_error="; ".join(errors),
    )


def _write_resource_samples(
    config: JetsonSandboxConfig, task_id: str, samples: list[ResourceSample]
) -> None:
    directory = Path(config.resource_sample_dir)
    directory.mkdir(parents=True, exist_ok=True)
    headers = list(ResourceSample.__dataclass_fields__)
    with (directory / f"{task_id}.csv").open("w", encoding="utf-8") as handle:
        handle.write(",".join(headers) + "\n")
        for sample in samples:
            values = asdict(sample)
            handle.write(",".join(str(values[key]) for key in headers) + "\n")


def _write_docker_stats(
    config: JetsonSandboxConfig,
    task_id: str,
    lines: list[str],
) -> Path:
    directory = Path(config.docker_stats_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{task_id}.log"
    with path.open("w", encoding="utf-8") as handle:
        handle.write("CPU %|MEM USAGE / LIMIT|MEM %|PIDS\n")
        for line in lines:
            handle.write(line.rstrip() + "\n")
    return path


def _append_result_record(
    config: JetsonSandboxConfig, result: SandboxResult, measurement_type: str
) -> None:
    path = Path(config.timing_log)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "recorded_at_unix": time.time(),
        "measurement_type": measurement_type,
        "jetson_host": config.host,
        "image": config.image,
        **asdict(result),
    }
    record.pop("stdout", None)
    record.pop("stderr", None)
    record.pop("resource_samples", None)
    record.pop("docker_stats_lines", None)
    record.pop("tegrastats_lines", None)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _start_tegrastats(
    ssh,
    remote_log: str,
    duration_seconds: float,
    interval_ms: int = 1000,
) -> tuple[bool, str]:
    status, _, _ = _run(ssh, "command -v tegrastats")
    if status != 0:
        return False, "tegrastats is not installed or not on PATH"
    # Prefix each original tegrastats line with the Jetson's wall-clock time.
    # timeout bounds the monitor even if controller cleanup is interrupted.
    monitor_script = (
        f"timeout --signal=INT {max(duration_seconds, 1):.3f}s "
        f"tegrastats --interval {interval_ms} | "
        "while IFS= read -r line; do "
        "printf '%s %s\\n' \"$(date '+%m-%d-%Y %H:%M:%S')\" \"$line\"; "
        "done"
    )
    command = (
        f"nohup sh -c {_quote(monitor_script)} "
        f"> {_quote(remote_log)} 2>&1 < /dev/null &"
    )
    status, out, err = _run(ssh, command)
    if status != 0:
        return False, err.strip() or out.strip() or f"exit status {status}"
    return True, ""


def _write_tegrastats(
    config: JetsonSandboxConfig,
    task_id: str,
    lines: list[str],
) -> Path:
    directory = Path(config.tegrastats_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{task_id}.log"
    with path.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line.rstrip() + "\n")
    return path


def _cleanup(
    ssh,
    container_name: str,
    remote_workspace: str,
    timings: SandboxTimings,
    *,
    container_created: bool,
    workspace_created: bool,
) -> str:
    errors = []
    if container_created:
        started = time.perf_counter()
        status, out, err = _run(ssh, f"docker rm -f {_quote(container_name)}")
        timings.container_cleanup_seconds = time.perf_counter() - started
        if status != 0:
            errors.append(err.strip() or out.strip())
    if workspace_created:
        started = time.perf_counter()
        status, out, err = _run(ssh, f"rm -rf -- {_quote(remote_workspace)}")
        timings.workspace_cleanup_seconds = time.perf_counter() - started
        if status != 0:
            errors.append(err.strip() or out.strip())
    timings.cleanup_seconds = (
        timings.container_cleanup_seconds + timings.workspace_cleanup_seconds
    )
    return "\n".join(error for error in errors if error)


def send_to_jetson(
    code: str,
    config: Optional[JetsonSandboxConfig] = None,
    *,
    stream_stdout: bool = False,
) -> SandboxResult:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Generated Python code must be a non-empty string")
    try:
        from scp import SCPClient
    except ImportError as exc:
        raise RuntimeError("Install deployment dependency: pip install scp") from exc
    config = config or JetsonSandboxConfig.from_env()
    task_id = uuid.uuid4().hex
    name = f"autoedge-{task_id}"
    workspace = str(PurePosixPath(config.remote_root) / task_id)
    timings = SandboxTimings()
    samples: list[ResourceSample] = []
    docker_stats_lines: list[str] = []
    monitor_errors: list[str] = []
    stdout_text = ""
    stderr_text = ""
    exit_code = -1
    workspace_created = False
    container_created = False
    ssh = _connect(config)
    try:
        uid, gid, groups = _get_remote_identity(ssh)
        _require_success(ssh, f"mkdir -p -- {_quote(workspace)}", "workspace creation")
        workspace_created = True
        with tempfile.TemporaryDirectory(prefix="autoedge-") as temporary:
            script = Path(temporary) / "generated_task.py"
            script.write_text(code, encoding="utf-8")
            with SCPClient(ssh.get_transport()) as scp:
                scp.put(str(script), f"{workspace}/generated_task.py")
        started = time.perf_counter()
        _require_success(
            ssh,
            _container_create_command(config, name, workspace, uid, gid, groups),
            "sandbox creation",
        )
        timings.create_seconds = time.perf_counter() - started
        container_created = True
        started = time.perf_counter()
        _require_success(ssh, f"docker start {_quote(name)}", "sandbox start")
        timings.start_seconds = time.perf_counter() - started
        timings.startup_seconds = timings.create_seconds + timings.start_seconds
        started = time.perf_counter()
        stop = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                _collect_resource_samples,
                ssh, name, started, stop,
                config.resource_sample_interval_seconds, samples, monitor_errors,
                docker_stats_lines,
            )
            try:
                exit_code, stdout_text, stderr_text = _run(
                    ssh,
                    f"timeout --signal=KILL {_quote(str(config.timeout_seconds) + 's')} "
                    f"docker exec {_quote(name)} python3 -I -u "
                    f"/workspace/generated_task.py",
                    timeout=config.timeout_seconds + 30,
                    stream_stdout=stream_stdout,
                )
            finally:
                stop.set()
                future.result()
        timings.execution_seconds = time.perf_counter() - started
    finally:
        cleanup_error = _cleanup(
            ssh, name, workspace, timings,
            container_created=container_created,
            workspace_created=workspace_created,
        )
        if cleanup_error:
            stderr_text += f"\n[sandbox cleanup] {cleanup_error}\n"
        ssh.close()
    result = SandboxResult(
        task_id, name, exit_code, stdout_text, stderr_text, timings,
        _summarize_resource_usage(samples, monitor_errors), samples,
        docker_stats_lines,
    )
    _write_resource_samples(config, task_id, samples)
    _write_docker_stats(config, task_id, docker_stats_lines)
    _append_result_record(config, result, "task_execution")
    return result


def measure_idle_sandbox(
    duration_seconds: float = 30.0,
    config: Optional[JetsonSandboxConfig] = None,
) -> SandboxResult:
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be greater than zero")
    config = config or JetsonSandboxConfig.from_env()
    task_id = uuid.uuid4().hex
    name = f"autoedge-{task_id}"
    workspace = str(PurePosixPath(config.remote_root) / task_id)
    timings = SandboxTimings()
    samples: list[ResourceSample] = []
    docker_stats_lines: list[str] = []
    monitor_errors: list[str] = []
    tegrastats_lines: list[str] = []
    stderr_text = ""
    workspace_created = False
    container_created = False
    ssh = _connect(config)
    try:
        uid, gid, groups = _get_remote_identity(ssh)
        _require_success(ssh, f"mkdir -p -- {_quote(workspace)}", "workspace creation")
        workspace_created = True
        started = time.perf_counter()
        _require_success(
            ssh,
            _container_create_command(config, name, workspace, uid, gid, groups),
            "idle sandbox creation",
        )
        timings.create_seconds = time.perf_counter() - started
        container_created = True
        started = time.perf_counter()
        _require_success(ssh, f"docker start {_quote(name)}", "idle sandbox start")
        timings.start_seconds = time.perf_counter() - started
        timings.startup_seconds = timings.create_seconds + timings.start_seconds
        remote_tegrastats_log = f"{workspace}/tegrastats.log"
        tegrastats_started, tegrastats_error = _start_tegrastats(
            ssh,
            remote_tegrastats_log,
            duration_seconds,
        )
        if not tegrastats_started:
            monitor_errors.append(tegrastats_error)
        started = time.perf_counter()
        stop = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                _collect_resource_samples,
                ssh, name, started, stop,
                config.resource_sample_interval_seconds, samples, monitor_errors,
                docker_stats_lines,
            )
            try:
                stop.wait(duration_seconds)
            finally:
                stop.set()
                future.result()
        timings.execution_seconds = time.perf_counter() - started
        if tegrastats_started:
            # Give the line-buffering shell a brief opportunity to flush the
            # last complete sample before reading the task-local log.
            time.sleep(0.2)
            status, raw_tegrastats, tegrastats_read_error = _run(
                ssh,
                f"cat -- {_quote(remote_tegrastats_log)}",
            )
            if status == 0:
                tegrastats_lines = [
                    line
                    for line in raw_tegrastats.splitlines()
                    if line.strip()
                ]
            else:
                monitor_errors.append(
                    tegrastats_read_error.strip()
                    or "unable to read tegrastats log"
                )
    finally:
        cleanup_error = _cleanup(
            ssh, name, workspace, timings,
            container_created=container_created,
            workspace_created=workspace_created,
        )
        if cleanup_error:
            stderr_text = f"[idle sandbox cleanup] {cleanup_error}"
        ssh.close()
    result = SandboxResult(
        task_id, name, 0, "idle container only", stderr_text, timings,
        _summarize_resource_usage(samples, monitor_errors), samples,
        docker_stats_lines,
        tegrastats_lines,
    )
    _write_resource_samples(config, task_id, samples)
    _write_docker_stats(config, task_id, docker_stats_lines)
    _write_tegrastats(config, task_id, tegrastats_lines)
    _append_result_record(config, result, "idle_container")
    return result


def sending(text: str, config: Optional[JetsonSandboxConfig] = None):
    result = send_to_jetson(text, config)
    stderr = result.stderr
    if result.exit_code != 0:
        stderr = (
            f"{stderr.rstrip()}\n"
            f"[sandbox] generated program exited with status {result.exit_code}\n"
        )
    usage = result.resource_usage
    print("\n===== Jetson sandbox stdout =====\n", result.stdout)
    print("\n===== Jetson sandbox stderr =====\n", stderr)
    print(
        f"Sandbox overhead: startup={result.timings.startup_seconds:.3f}s, "
        f"cleanup={result.timings.cleanup_seconds:.3f}s"
    )
    print(
        f"Container resources: samples={usage.sample_count}, "
        f"cpu_avg={usage.average_cpu_percent:.2f}%, "
        f"cpu_peak={usage.peak_cpu_percent:.2f}%, "
        f"memory_avg={usage.average_memory_bytes / 1024**2:.2f}MiB, "
        f"memory_peak={usage.peak_memory_bytes / 1024**2:.2f}MiB, "
        f"pids_peak={usage.peak_pids}"
    )
    return result.stdout, stderr, result.timings.execution_seconds
