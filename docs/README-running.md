# Stage 3 — Running

Complete [Stage 2 — Configuration and testing](README-configuration.md) first. Run the following examples from the notebook with `pipeline/` as the working directory.

## Run a live query

Set the camera ID and latency target in the final notebook cell, then run it:

```python
user_query = "Track all vehicles in the c102_640p stream, required_latency: 100 ms"
run_adaptive_on_jetson(user_query)
```

The controller plans the query, validates each generated stage on up to five frames in the sandbox, then starts continuous replay on the Jetson host. The notebook displays `AUTOEDGE_FRAME` JSON records with per-stage inference latency, total latency, rolling p95, active models, and results. A successful YOLO checkpoint change appears in the record's `switch` field. The notebook can also replan a pipeline and deploy a replacement after validation. Use **Interrupt Kernel** to stop the live run.

## Evaluate queries from a CSV

See the [evaluation testbed and model zoo](README-hardware.md) for the paper's hardware settings and the available model names.

Run the notebook's `evaluate_csv()` definition cell, then call it from a separate cell. Keep the live example cell idle during batch evaluation. Begin with one query to check that the input paths and Jetson configuration work:

```python
results_path = evaluate_csv(
    "../experiment_result/evaluation/detection_queries_10.csv",
    "../experiment_result/detection_trial_results.csv",
    limit=1,
)
print(results_path)
```

The bundled inputs are grouped by [Jetson Orin Nano](../experiment_result/evaluation/), [Jetson Orin NX](../experiment_result/evaluation_NX/), and [CPU-only](../experiment_result/evaluation_cpu/) experiments on the Orin Nano and Raspberry Pi 5. For a custom CSV, use a `query` column. Put the camera ID and latency target in each query. Optional `task_type` or `task` columns label the rows, and a numeric `required_latency` column supplies the SLO comparison target in milliseconds.

To evaluate the whole file, omit `limit` and give the results file a fresh name. Existing results are protected from overwrite. The evaluator writes one row at a time and continues after a failed query.

| Result columns | What they show |
| --- | --- |
| `status`, `error` | Sandbox validation outcome and any failure message |
| `plan_json` | The planner's selected pipeline |
| `frames`, `timed_frames` | How many frames ran in the final sandbox check and how many had complete timing |
| `mean_ms`, `p95_ms`, `meets_slo_in_sample` | Inference latency for the validation sample and whether its p95 met the target |

These latency measurements come from **up to five sandbox frames per query**. They describe the validation sample. Use the live workflow to observe a longer run and model adaptation.
