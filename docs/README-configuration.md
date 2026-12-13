# Stage 2 — Configuration and testing

Complete [Stage 1 — Preparation](README-preparation.md) before configuring the notebook and validating your setup with one short query.

## 1. Configure the notebook

Open `pipeline/` as the working folder in VS Code and select **Python (AutoEdge)**. For JupyterLab, activate the virtual environment and run `cd pipeline` followed by `python -m jupyterlab agent_api.ipynb`. [Main notebook](../pipeline/agent_api.ipynb)

### Configure the API client

Add a setup cell near the top of `agent_api.ipynb` and run it before running a query. Enter the API key when prompted. If you use an OpenAI-compatible provider, uncomment `OPENAI_BASE_URL` and enter the API base URL supplied by your provider.

```python
import os
from getpass import getpass

os.environ["OPENAI_API_KEY"] = getpass("API key: ")
# os.environ["OPENAI_BASE_URL"] = "https://your-provider.example/v1"
```

For the standard OpenAI endpoint, leave `OPENAI_BASE_URL` unset. The release notebook currently passes explicit arguments to `OpenAI`. In your local copy, replace each `OpenAI(api_key=..., base_url=...)` call with `OpenAI()` so the client reads the settings above. Run the updated function-definition cells before trying the sandbox test. Re-run the setup cell after restarting the kernel.

### Configure the Jetson connection

Set the following values in the notebook's SSH configuration cell. Substitute your device, paths, and image tag:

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

If you use a password, omit the key setting and set `AUTOEDGE_JETSON_PASSWORD` with `getpass()`.

## 2. Run a short sandbox test

Run the setup and function-definition cells, then run the following in a new cell. Use the camera ID of a clip you provisioned. Leave the final live example cell for Stage 3.

```python
query = "Detect vehicles in c102_640p, required_latency: 1000 ms"
plan = planner_agent(query)
conduct(plan)
```

Check the planner output for the expected camera, model, and device. A successful test validates up to five frames on the Jetson sandbox and saves `pipeline/edge_task.py` on the controller. The continuous host run starts when you call the live workflow in Stage 3.

Continue to [Stage 3 — Running](README-running.md) once the short test passes.
