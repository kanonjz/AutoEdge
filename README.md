# AutoEdge (VA Agent)

AutoEdge turns a natural-language request about a traffic video into a single-stage or multi-stage analytics pipeline for an NVIDIA Jetson. It supports detection, classification, counting, tracking, helmet detection, and license plate recognition.

The notebook probes the Jetson, ranks model combinations using recorded latency profiles, and generates the Python for each stage. It validates each stage together with its predecessors in a Docker sandbox on up to five frames. Once all stages pass, it saves `edge_task.py` and the main workflow runs that script directly on the Jetson host, streaming per-frame results and latency back to the notebook.

## 1. Create the controller environment

The **controller** is the computer where you open the notebook. Use Python 3.10 or newer. From the release folder on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyterlab ipykernel numpy pandas openai paramiko scp
python -m ipykernel install --user --name autoedge --display-name "Python (AutoEdge)"
python -c 'import openai, paramiko, scp, numpy, pandas; print("Controller dependencies OK")'
```

On Windows PowerShell, create and activate the environment with `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`, then run the same `python -m pip` and `ipykernel` commands. Open the release folder in VS Code, open `agent_api.ipynb`, and choose **Python (AutoEdge)** in the kernel picker. To use JupyterLab instead, launch it from the release folder with `python -m jupyterlab agent_api.ipynb`. Starting from the release folder lets the notebook find the local modules and latency profile files. [Python virtual environments](https://docs.python.org/3/library/venv.html) · [VS Code Jupyter notebooks](https://code.visualstudio.com/docs/datascience/jupyter-notebooks)

## 2. Prepare the Jetson

The main workflow uses two Python environments on the Jetson. Provision the task dependencies in both.

| Environment | What runs there | What it needs |
| --- | --- | --- |
| Jetson host | Hardware probe and continuous replay | SSH, Docker access, `ffprobe`, and a `python3` available to the SSH user with compatible PyTorch, OpenCV, NumPy, Ultralytics, and the libraries for your task |
| Docker sandbox | Five-frame validation runs | An ARM64 image with Python, the same task dependencies, and NVIDIA Container Runtime when using CUDA. Packages must be importable with `python3 -I`. |

Use a PyTorch build compatible with the Jetson's JetPack version for GPU execution. The controller probes CUDA using the Jetson host's `python3`, and the sandbox must also be able to use CUDA if the plan selects it. See the sandbox guide for image setup, the pinned ByteTrack revision and NumPy patch, and tracker and OCR dependencies. [Jetson sandbox setup](EDGE_SANDBOX.md#jetson-preparation) · [NVIDIA PyTorch for Jetson](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/)

Put the assets under `AUTOEDGE_ASSETS_ROOT` on the Jetson, which defaults to `/home/nvidia/Desktop/edge_agent`:

```text
edge_agent/
├── models/
│   ├── yolo11n.pt
│   └── yolo11s.pt
└── videos/
    └── c102_640p.mp4
```

Use a video filename that matches the camera ID in the query. The current tracking example uses `c102_640p`. Provision the weights selected by the planner, plus any additional checkpoints you want the live loop to switch to. For tracking, install the selected backend, ByteTrack or DeepSORT, on the host and in the image. A detection-only query is a simpler first run because it needs no tracker. Video files, weights, and the sandbox image are provisioned separately.

Verify that the controller can SSH into the Jetson as the configured user, and verify the host fingerprint before adding it to `known_hosts`. The SSH user needs Docker access and a writable sandbox workspace. On the Jetson, these checks compare CUDA support in the host and validation image:

```bash
python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'

docker run --rm --runtime nvidia --entrypoint python3 autoedge-jetson:latest \
  -I -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

Use your own image tag in the Docker command. For a ByteTrack build, verify the exact dependency in the image with `python3 -I -c 'from yolox.tracker.byte_tracker import BYTETracker'` inside the container.

### Apply the NumPy patch for ByteTrack

Use [`bytetrack-numpy.patch`](bytetrack-numpy.patch) when your plan uses the ByteTrack backend. It replaces the deprecated `np.float` aliases in the pinned ByteTrack source. Apply it **before installing ByteTrack** in the sandbox image. If you install the same checkout on the Jetson host for continuous replay, apply the patch there too.

Put `bytetrack-numpy.patch` in the Docker build context. In your Jetson Dockerfile, add the following after installing the build tools and tracker dependencies, including `lap`, `cython_bbox`, and `loguru`. The `--no-deps` install keeps the image's existing Jetson PyTorch and TorchVision packages.

```dockerfile
COPY bytetrack-numpy.patch /tmp/bytetrack-numpy.patch
RUN git clone https://github.com/FoundationVision/ByteTrack.git /tmp/ByteTrack \
    && git -C /tmp/ByteTrack checkout --detach d1bf0191adff59bc8fcfeaa0b33d3d1642552a99 \
    && git -C /tmp/ByteTrack apply --check /tmp/bytetrack-numpy.patch \
    && git -C /tmp/ByteTrack apply /tmp/bytetrack-numpy.patch \
    && python3 -m pip install --no-build-isolation --no-deps /tmp/ByteTrack
```

Build the image, then check the tracker import using isolated Python. Use the tag you built for `AUTOEDGE_SANDBOX_IMAGE`.

```bash
docker run --rm --runtime nvidia --entrypoint python3 autoedge-jetson:bytetrack \
  -I -c 'from yolox.tracker.byte_tracker import BYTETracker; print("ByteTrack import OK")'
```

For an existing checkout, run `git rev-parse HEAD` from the ByteTrack directory to verify the pinned revision, then use `git apply --check /absolute/path/to/bytetrack-numpy.patch` followed by `git apply /absolute/path/to/bytetrack-numpy.patch`. If the forward check fails, `git apply --reverse --check /absolute/path/to/bytetrack-numpy.patch` can confirm whether the patch is already applied.

## 3. Configure the notebook

**API access.** The notebook uses an OpenAI-compatible client and requests `gpt-4o-mini`. This snapshot supplies explicit API credentials and endpoint arguments in the agent definitions. In your local notebook, replace those explicit `OpenAI(api_key=..., base_url=...)` calls with `OpenAI()` so the client reads your own environment. Set `OPENAI_API_KEY` and, if you use a compatible provider, `OPENAI_BASE_URL`. You can run this in a setup cell before the agents are called:

```python
import os
from getpass import getpass

os.environ["OPENAI_API_KEY"] = getpass("API key: ")
# For a compatible provider, uncomment and enter its API endpoint:
# os.environ["OPENAI_BASE_URL"] = "https://your-provider.example/v1"
```

Clear saved notebook outputs and remove inline credentials before sharing the notebook. If a real credential was shared, rotate it.

**Jetson connection.** Replace the settings in the notebook's existing `os.environ.update(...)` cell with your own. These values belong to the notebook kernel, so rerun the settings cell after restarting it.

```python
import os
from pathlib import Path

os.environ.update({
    "AUTOEDGE_JETSON_HOST": "jetson.example",
    "AUTOEDGE_JETSON_USER": "nvidia",
    "AUTOEDGE_JETSON_PORT": "22",
    "AUTOEDGE_JETSON_KEY": str(Path("~/.ssh/id_ed25519").expanduser()),
    "AUTOEDGE_ASSETS_ROOT": "/home/nvidia/Desktop/edge_agent",
    "AUTOEDGE_SANDBOX_IMAGE": "autoedge-jetson:latest",
})
```

For password authentication, remove the key entry, clear any existing `AUTOEDGE_JETSON_KEY` from the kernel, and set `os.environ["AUTOEDGE_JETSON_PASSWORD"] = getpass("Jetson SSH password: ")`. If you built a tracking image tagged `autoedge-jetson:bytetrack`, set `AUTOEDGE_SANDBOX_IMAGE` to that tag. See the sandbox guide for workspace, timeout, resource, and runtime settings. [Sandbox configuration](EDGE_SANDBOX.md#jetson-preparation)

## 4. Run and inspect the pipeline

Run the notebook cells in order. The **Knowledge Base** cell rebuilds `performance_knowledge_task_centric.json` using the included profile CSV. In **Main loop**, choose a query that matches your video and installed models:

```python
user_query = "Track all vehicles in the c102_640p stream, required_latency: 100 ms"
run_adaptive_on_jetson(user_query)
```

Each validation attempt writes the exact candidate to `edge_task.py` before sending it to the sandbox. After all stages pass, the notebook overwrites that file with the continuous-replay version and launches it on the Jetson host. Use **Interrupt Kernel** to stop the live run. To generate and validate without launching the live process, run `conduct(planner_agent(user_query))`. To run a validated export yourself, copy it to the Jetson asset directory and run `python3 -u edge_task.py` from that directory.

The live script emits one `AUTOEDGE_FRAME` line per frame. Strip the prefix and parse the JSON to read `frame_id`, stage-level `latency_ms`, `total_ms`, `p95_ms`, `models`, `switch`, and `results`. Per-frame latency is the sum of the model-call times reported by the stages. The rolling p95 uses complete frame totals. To choose the number of samples, edit the `window_size` default in `build_streaming_script()` and regenerate the script.

- **Local YOLO switching.** Above `1.1 × SLO`, the loop tries a smaller installed checkpoint. Below `0.7 × SLO`, it tries a larger one. The JSON reports successful switches, which take effect on the next frame.
- **Pipeline replanning.** When p95 exceeds `1.1 × SLO`, the notebook also rechecks the Jetson and asks the planner to rank the pipeline again. The current run continues during sandbox validation. A validated replacement restarts the live script, so the clip starts over and tracker state resets.
- **Profile coverage.** The planner estimates latency from recorded hardware and video configurations. Check that your source video resolution is covered by the profiles. The source clip's height comes from `ffprobe` and is separate from YOLO's `imgsz`.

## Repository contents

| File or folder | Purpose |
| --- | --- |
| [`agent_api.ipynb`](agent_api.ipynb) | Planning, stage generation, validation, and adaptive host execution |
| [`edge_sandbox.py`](edge_sandbox.py) and [`EDGE_SANDBOX.md`](EDGE_SANDBOX.md) | Sandbox runner, Jetson setup, and resource logs |
| [`performance_knowledge_task_centric.json`](performance_knowledge_task_centric.json) | Profile data used to rank pipelines |
| [`experiment_result/`](experiment_result/) | Hardware-specific evaluation inputs and local runtime logs |
| [`latency_expriment.ipynb`](latency_expriment.ipynb), [`graph.ipynb`](graph.ipynb), and [`measure_idle_container.py`](measure_idle_container.py) | Profiling, historical plots, and sandbox overhead measurement |
