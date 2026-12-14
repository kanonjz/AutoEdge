<h1 align="center">AutoEdge</h1>

<p align="center">
  <a href="#Guidance">
    <img alt="Documentation" src="https://img.shields.io/badge/Docs-Guides-2563EB?style=for-the-badge&logo=readthedocs&logoColor=white">
  </a>
  <a href="https://kanonjz.github.io/academic/share/AutoEdge-tmc26.pdf">
    <img alt="Paper" src="https://img.shields.io/badge/Paper-PDF-B31B1B?style=for-the-badge&logo=adobeacrobatreader&logoColor=white">
  </a>
  <a href="./LICENSE">
    <img alt="MIT License" src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge">
  </a>
</p>

AutoEdge automates the deployment of single- and multi-stage video analytics pipelines from natural-language requests. It uses device-specific latency profiles to select models, validates generated code in a sandbox, and adapts the pipeline using runtime inference latency. Supported tasks include detection, classification, counting, tracking, helmet detection, and license plate recognition.

The paper evaluates AutoEdge on **NVIDIA Jetson devices and Raspberry Pi 5**, spanning GPU-accelerated and CPU-only deployments. It reports a **41% improvement in deployment success rate** over existing LLM-based baselines while meeting latency service-level objectives (SLOs) on successful deployments. In the Jetson evaluation, AutoEdge achieved **96% end-to-end success** across queries.

## System Overview

<p align="center">
  <img src="docs/assets/system_architecture.png" width="100%">
</p>

Suppose an operator issues a natural-language query to AutoEdge—for example, requesting vehicle detection on a specific camera stream with a 100 ms end-to-end latency SLO. AutoEdge turns this query into a real-world deployment through three core components:

1. **Intelligent Query Planner.** Interprets user intent and derives a concrete execution plan tailored to the constraints of the target edge device.
2. **Multi-Agent Code Generator.** Executes the plan by coordinating specialized agents to synthesize, validate, and iteratively refine deployment-ready code.
3. **Adaptive Online Monitor.** Operates post-deployment, continuously tracking hardware resource variations to sustain compliance with application SLOs.

## Repository Layout

```text
AutoEdge-github-release/
├── pipeline/                                    # Runnable pipeline and profiling tools
│   ├── requirements.txt                         # Controller Python dependencies
│   ├── jetson-sandbox-packages.txt                # Recorded Jetson sandbox Python packages
│   ├── agent_api.ipynb                          # Main notebook for planning, validation, and adaptive execution
│   ├── edge_sandbox.py                          # Jetson SSH and Docker validation runner
│   ├── edge_task.py                             # Generated script exported after validation
│   ├── knowledge_base - knowledge_base.csv      # Raw latency measurements
│   ├── performance_knowledge_task_centric.json  # Latency profiles used by the planner
│   ├── bytetrack-numpy.patch                    # NumPy compatibility patch for ByteTrack
│   ├── latency_expriment.ipynb                  # Model latency profiling
│   ├── graph.ipynb                              # Historical evaluation plots
│   └── measure_idle_container.py                # Sandbox overhead measurement
├── models/                                      # YOLO11 checkpoint files
│   ├── yolo11[nsmlx].pt                         # General object detection weights
│   ├── yolo11[nsmlx]-cls.pt                     # General image classification weights
│   ├── yolo11[nmx]-mot.pt                       # Motorcyclist detection weights
│   ├── yolo11[nmx]-cls-hel.pt                   # Helmet classification weights
│   └── yolo11[nmx]-plt.pt                       # License plate detection weights
├── queries/                                     # Evaluation inputs and experiment outputs
│   ├── evaluation/                              # Jetson Orin Nano evaluation inputs
│   ├── evaluation_NX/                           # Jetson Orin NX evaluation inputs
│   └── evaluation_cpu/                          # CPU-only evaluation inputs
└── videos/                                      # Local input clips
```

## Key Features

- **Natural-language query planning.** Turns a traffic-video request into an ordered plan with a task, camera, latency target, and model for each stage.
- **Profile-grounded model selection.** Probes the Jetson and uses recorded latency profiles to rank model combinations for the device, video resolution, and requested latency.
- **Specialized code agents.** Generate Python for individual stages, including YOLO detection and classification, tracking, and license plate recognition.
- **Stage-by-stage sandbox validation.** Tests each new stage together with the stages that already passed, using up to five frames in an isolated Docker container.
- **Failure localization and repair.** Sends validation errors back to the agent responsible for the stage under test, then reruns the pipeline prefix with its revised code.
- **Per-frame monitoring.** Streams model results, per-stage inference latency, rolling p95, and checkpoint changes as JSON records.
- **Hardware-aware replanning.** Rechecks the Jetson when p95 crosses the latency trigger and validates a replacement pipeline before restarting the live run.

## Guidance

| Document | Description |
| --- | --- |
| [Hardware setup and model zoo](docs/README-hardware.md) | Paper testbed, hardware settings, and model families. |
| [Preparation](docs/README-preparation.md) | Set up the virtual environment, Jetson host, sandbox image, and task dependencies. |
| [Configuration and testing](docs/README-configuration.md) | Configure API and SSH access, then validate a short query in the sandbox. |
| [Running](docs/README-running.md) | Run a live query or evaluate queries from a CSV. |

## Getting Started
The setup below targets NVIDIA Jetson. The paper also evaluates Raspberry Pi 5 in CPU-only mode. See [Hardware setup and model zoo](docs/README-hardware.md) for the evaluation configurations.

From the repository root on macOS or Linux, create the controller environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r pipeline/requirements.txt
```

Follow [Preparation](docs/README-preparation.md) to set up your Jetson, then run the [short sandbox test](docs/README-configuration.md#2-run-a-short-sandbox-test) in `pipeline/agent_api.ipynb`. A successful test runs up to five frames and saves `pipeline/edge_task.py`.

Once the test passes, see [Running](docs/README-running.md) to start a live query or evaluate a CSV.

## Citation

If you find AutoEdge useful in your research, please cite our [IEEE TMC paper](https://doi.ieeecomputersociety.org/10.1109/TMC.2026.3753462):

```bibtex
@article{li2026autoedge,
  author  = {Li, Jingzong and Zhang, Caoxi and Yang, Huanqi and Liu, Hai and Xu, Hong and Xing, Guoliang},
  title   = {AutoEdge: Towards Full-Lifecycle Agentic Deployment of Edge Video Analytics},
  journal = {IEEE Transactions on Mobile Computing},
  year    = {2026},
  doi     = {10.1109/TMC.2026.3753462}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
