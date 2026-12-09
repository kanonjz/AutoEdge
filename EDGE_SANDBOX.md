# AutoEdge Jetson sandbox

`edge_sandbox.py` replaces direct execution of generated code with one fresh
Docker container per validation request. The container has no network, a
read-only root filesystem, no Linux capabilities, no privilege escalation,
bounded memory/CPU/PIDs, and NVIDIA Container Runtime GPU access.

Generated code does not run as container root. For each request, the controller
looks up the authenticated Jetson SSH user's numeric UID, primary GID, and
supplementary groups. Docker runs the sandbox with that identity. This both
denies access to root-only files such as the container's `/etc/shadow` and lets
the process write its SSH-user-owned task workspace. Supplementary numeric
groups preserve access to Jetson GPU device nodes without granting Linux
capabilities or exposing the Docker socket.

## Jetson preparation

Build or install an ARM64 image named `autoedge-jetson:latest` containing
Python, OpenCV, PyTorch, Ultralytics, FFmpeg, and the analytics libraries used by your selected tasks. Tracking uses
`deep_sort_realtime` or the `yolox.tracker` package from ByteTrack. For the latter,
build from ByteTrack commit `d1bf0191adff59bc8fcfeaa0b33d3d1642552a99` with its
tracker dependencies, including `lap` and `cython_bbox`. Apply
[`bytetrack-numpy.patch`](bytetrack-numpy.patch) to that checkout before you
install it in the image. OCR can require `fast_plate_ocr`, `onnxruntime`, or
EasyOCR, plus their local model files. Install the libraries so Python can
import them in isolated mode, and verify import and inference on the Jetson
when building the image. The image must support:

```text
sleep infinity
python3 -I /workspace/edge_task.py
```

Provision the Jetson SSH host key in the controller's `known_hosts` file.
Keep models and videos under:

```text
/home/nvidia/Desktop/edge_agent/models
/home/nvidia/Desktop/edge_agent/videos
```

They are mounted read-only. Per-task code and outputs use a unique directory
under `/home/nvidia/Desktop/edge_agent/sandbox_tasks`, which is deleted after
the container is removed.

Configure the controller without hard-coded credentials:

```bash
export AUTOEDGE_JETSON_HOST=jetson.example
export AUTOEDGE_JETSON_USER=nvidia
export AUTOEDGE_JETSON_KEY=/path/to/jetson_key
export AUTOEDGE_SANDBOX_IMAGE=autoedge-jetson:latest
```

The controller also accepts `AUTOEDGE_JETSON_PASSWORD` and `AUTOEDGE_JETSON_PORT`.
Optional controls include `AUTOEDGE_SANDBOX_MEMORY`,
`AUTOEDGE_SANDBOX_MEMORY_SWAP`, `AUTOEDGE_SANDBOX_CPUS`,
`AUTOEDGE_SANDBOX_PIDS`, `AUTOEDGE_SANDBOX_TIMEOUT`,
`AUTOEDGE_ASSETS_ROOT`, and `AUTOEDGE_SANDBOX_ROOT`.

## Notebook integration

The main notebook imports the sandbox adapter directly:

```python
from edge_sandbox import sending
```

The existing call and return contract remains unchanged. For structured
results, call `send_to_jetson(code)` and inspect `result.timings`.

Each completed request appends a JSON record to
`experiment_result/sandbox_overhead.jsonl`. `startup_seconds` is Docker create
plus start time. `cleanup_seconds` is container removal plus deletion of the
task workspace. Execution time is recorded separately and therefore is not
counted as sandbox lifecycle overhead.

While the generated program is running, the controller samples the container's
cgroup-accounted CPU percentage, memory usage/limit, memory percentage, and PID
count using `docker stats`. The JSONL lifecycle record contains average and peak
summaries under `resource_usage`. Raw samples for each task are written to:

```text
experiment_result/sandbox_resource_samples/<task-id>.csv
```

Set `AUTOEDGE_SANDBOX_RESOURCE_INTERVAL` to change the requested delay between
samples (default `0.25` seconds). A `docker stats --no-stream` call may itself
take roughly one second on some Docker versions, so the effective sampling
period can be longer. Docker CPU percentage is normalized per logical CPU and
can exceed 100% when a container uses multiple cores.
