# AutoEdge (VA Agent)

AutoEdge turns a natural-language request about a traffic video into an analytics pipeline for edge devices (NVIDIA Jetson as an example here). It extracts the task and latency target, reads the device state, ranks models using a latency knowledge base, and asks an LLM to plan the pipeline and generate Python. It executes and validates each step on the Jetson and can request a repair when a step fails.

## Repository structure

| Path | Purpose |
| --- | --- |
| [`agent_api.ipynb`](agent_api.ipynb) | Main entry point for query parsing, hardware probing, planning, code generation, validation, and execution |
| [`edge_sandbox.py`](edge_sandbox.py) | Runs generated code on the Jetson and collects timing and resource data |
| [`performance_knowledge_task_centric.json`](performance_knowledge_task_centric.json) | Runtime latency knowledge base used to rank model candidates |
| [`EDGE_SANDBOX.md`](EDGE_SANDBOX.md) and [`bytetrack-numpy.patch`](bytetrack-numpy.patch) | Jetson setup, container settings, and the ByteTrack compatibility patch |
| [Orin Nano queries](experiment_result/evaluation/), [Orin NX queries](experiment_result/evaluation_NX/), and [CPU-only queries](experiment_result/evaluation_cpu/) | Hardware-specific evaluation inputs for classification, detection, counting, tracking, helmet detection, and OCR |

## Run the main pipeline

### 1. Set up the controller

From the repository root, create a Python environment and install the notebook and SSH dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab openai paramiko pandas
```

Set `OPENAI_API_KEY` in the controller shell before launching Jupyter. The notebook requests `gpt-4o-mini`. Set `OPENAI_BASE_URL` if you use a compatible endpoint that serves that model. The API receives the query and planning context. Repair calls can include generated code and its execution error.

### 2. Prepare the Jetson

1. Provision SSH, Docker, and NVIDIA Container Runtime on your Jetson. Create or configure a compatible ARM64 image with Python, PyTorch, OpenCV, and Ultralytics. The default image tag is `autoedge-jetson:latest`. [Jetson image and task-specific dependencies](EDGE_SANDBOX.md#jetson-preparation)
2. Install `ffprobe` and PyTorch on the Jetson host for the hardware probe. Add the verified Jetson host key to the controller's `known_hosts`. The SSH user needs access to Docker and a writable sandbox workspace.
3. Place a clip called `c102.mp4` in `videos/` and YOLO classification weights in `models/`, both under the Jetson's asset root. You can provision the five `yolo11{n,s,m,l,x}-cls.pt` checkpoints or run the planner first and provision the weights named in its plan before calling `conduct(plan)`. The container runs without network access, so its dependencies and models must be available in advance.

Set these variables on the **controller**. Change the example values to match your Jetson.

```bash
export AUTOEDGE_JETSON_HOST=jetson.example
export AUTOEDGE_JETSON_USER=nvidia
export AUTOEDGE_JETSON_KEY=/path/to/jetson_ssh_key
export AUTOEDGE_ASSETS_ROOT=/home/nvidia/Desktop/edge_agent
export AUTOEDGE_SANDBOX_IMAGE=autoedge-jetson:latest
```

Provision the videos, model checkpoints, and container image separately when setting up from a clone. The `videos/` and `models/` directories are Git-ignored. If you use a separate SSH port or sandbox workspace, set `AUTOEDGE_JETSON_PORT` or `AUTOEDGE_SANDBOX_ROOT`. The notebook's **Get Jetson Stats** cell uses a Jetson-specific GPU frequency path. Check that path if the hardware probe fails.

### 3. Run an example query

```bash
jupyter lab agent_api.ipynb
```

Run the notebook cells from top to bottom through the example under **Main loop**. The example classifies vehicles in `c102` with a requested latency of 1,000 ms. Change the camera ID to match the filename stem of your clip if you supplied a different video. The final cell in **Main loop** calls `planner_agent(user_query)`, then calls `conduct(plan)` and prints the result. The requested latency guides model selection.

## Evaluation and profiling

The three evaluation folders preserve the hardware-specific query text and latency targets. Nano and NX have 50-query and 10-query sets for each task. The CPU-only folder includes 50-query sets and an alternate tracking set used in earlier runs. These CSVs are benchmark inputs. The main notebook uses the Nano classification queries for its optional resolution sweep.

- [`latency_expriment.ipynb`](latency_expriment.ipynb) contains the original per-model profiling experiments. Its SSH helpers use the same controller settings and require `python -m pip install scp`. The helpers run experiments on the Jetson host. The final coding-accuracy cells require the original ablation scripts.
- [`measure_idle_container.py`](measure_idle_container.py) measures idle-container overhead on a configured Jetson.
- [`graph.ipynb`](graph.ipynb) is the historical plotting notebook. It contains saved figures and requires the original measurement logs and result tables to regenerate them.
