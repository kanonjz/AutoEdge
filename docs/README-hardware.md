# Hardware setup and model zoo

## Hardware setup

The paper's controller was a **MacBook Air with an Apple M4**, using the **GPT-4o mini API** for planning, code generation, and validation. You can easily replace it with any other LLM of your choice. The controller communicated with the Jetson devices over SSH. The paper's testbed used ngrok for remote access.

The Jetson testbed used **8 GB Jetson Orin Nano and Orin NX modules**, each with a 1,024-core NVIDIA Ampere GPU. The paper reports approximately 102 GB/s of memory bandwidth for the tested configurations. The table gives the clock frequencies used in the evaluation. [NVIDIA Jetson Orin specifications](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)

The **Raspberry Pi 5** uses a Broadcom BCM2712 system-on-chip with a quad-core Arm Cortex-A76 CPU. It ran inference on the CPU in the paper's evaluation, using the same CPU-only query set as the Jetson Orin Nano. [Raspberry Pi 5 specifications](https://www.raspberrypi.com/products/raspberry-pi-5/)

| Device | GPU clock | CPU clock | Query inputs |
| --- | ---: | ---: | --- |
| Jetson Orin Nano | 0.82 GHz | 1.27 GHz | [Nano CSVs](../experiment_result/evaluation/) |
| Jetson Orin NX | 1.12 GHz | 1.57 GHz | [NX CSVs](../experiment_result/evaluation_NX/) |
| Jetson Orin Nano, CPU-only | GPU disabled | 1.497 GHz, 6 cores | [CPU-only CSVs](../experiment_result/evaluation_cpu/) |
| Raspberry Pi 5, CPU-only | — | — | [CPU-only CSVs](../experiment_result/evaluation_cpu/) |

See [Running](README-running.md#evaluate-queries-from-a-csv) for the notebook evaluation commands.

## Model zoo

The table lists the model names and backends used by the planner. YOLO entries use the listed name plus `.pt` under the Jetson's `models/` directory. Provision the checkpoints and backend assets for the tasks you want to run. The repository supplies the [latency profiles](../pipeline/performance_knowledge_task_centric.json) separately from the model weights.

| Models or backends | Pipeline stage | Queries |
| --- | --- | --- |
| `yolo11n-cls`, `yolo11s-cls`, `yolo11m-cls`, `yolo11l-cls`, `yolo11x-cls` | General image classification | Classification |
| `yolo11n`, `yolo11s`, `yolo11m`, `yolo11l`, `yolo11x` | General object detection | Detection, counting, tracking, license plate recognition |
| `yolo11n-mot`, `yolo11m-mot`, `yolo11x-mot` | Motorcyclist detection | Helmet violation detection |
| `yolo11n-cls-hel`, `yolo11m-cls-hel`, `yolo11x-cls-hel` | Helmet classification | Helmet violation detection |
| `bytetrack` (ByteTrack), `deepsort` (DeepSORT) | Object association across frames | Tracking |
| `yolo11n-plt`, `yolo11m-plt`, `yolo11x-plt` | License plate detection | License plate recognition |
| `fastplateocr` (Fast Plate OCR), `easyocr` (EasyOCR) | License plate text recognition | License plate recognition |
