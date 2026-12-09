# Distributed Hierarchical Training Framework

A CPU-based framework for studying distributed training. It uses PyTorch for
training and ZeroMQ for communication. The same code runs on one machine or
across hosts launched over SSH. Run measurements show how worker count,
topology, and synchronization affect training progress.

Workers train copies of the same model on different subsets of the data. In a
flat layout, workers send gradients directly to the root server. In a
hierarchical topology, edge servers combine gradients before forwarding them.
Only the root updates the model.

```mermaid
---
config:
  look: classic
  layout: dagre
---
flowchart LR
    subgraph flat["Flat"]
        direction BT
        fw1["Worker 1"] --> fr["Root"]
        fw2["Worker 2"] --> fr
    end
    subgraph hierarchical["Hierarchical"]
        direction BT
        hw1["Worker 1"] --> he1["Edge 1"]
        hw2["Worker 2"] --> he1
        hw3["Worker 3"] --> he2["Edge 2"]
        he1 --> hr["Root"]
        he2 --> hr
    end
    flat ~~~ hierarchical
    style flat fill:transparent,stroke:transparent
    style hierarchical fill:transparent,stroke:transparent
```

Arrows show gradient flow. Parameter replies and the evaluator are omitted.

[Research report (PDF)](docs/report.pdf)

## Local quickstart

Use a Unix-like environment with Bash and Python 3.10 or newer. Run these
commands from the repository root.

1. Create a virtual environment and install the training dependencies:

   ```bash
   python3 -m venv venv
   venv/bin/python -m pip install -r requirements_node.txt
   ```

2. Download MNIST into the local `datasets/` directory:

   ```bash
   venv/bin/python -c 'from disttrain.data import load_datasets; load_datasets("datasets", download=True, name="mnist")'
   ```

3. Start a run:

   ```bash
   ./run.sh configs/example_config.yaml mnist-local --mode local
   ```

The example runs a root server, two workers, and an evaluator on the same
machine. It trains LeNet on a small subset of MNIST for one epoch and saves the
configuration, logs, and metrics in `logs/mnist-local/`. To run it again,
replace `mnist-local` with a new name; the launcher does not overwrite runs.

## Run on a cluster

Run these commands from the repository root on the launcher host. The launcher
needs noninteractive SSH access to each training host. Each training host needs
Python with `venv` support and an SSH account that can write to the same
absolute project path, `/root/disttrain` in this example.

1. Install the launcher dependencies and copy the local config:

   ```bash
   python3 -m venv venv
   venv/bin/python -m pip install -r requirements_controller.txt
   cp configs/example_config.yaml configs/cluster.yaml
   ```

2. In `configs/cluster.yaml`, set each node's `host` to its SSH destination.
   Replace the loopback addresses in the root and evaluator endpoints with
   hostnames or IP addresses reachable from the other training hosts.
   For example:

   | Node ID     | `host`  | Endpoint changes                                                |
   | ---         | ---     | ---                                                             |
   | `root`      | `host1` | `endpoint: tcp://host1:5550`, `stop_endpoint: tcp://host1:5551` |
   | `evaluator` | `host2` | `endpoint: tcp://host2:5560`                                    |
   | `worker-1`  | `host3` | None                                                            |
   | `worker-2`  | `host4` | None                                                            |

   Replace the example hostnames with actual hostnames or IPv4 addresses.
   Keep the `tcp://` prefix and port in each endpoint.
   Keep the worker `parent: root` entries: `parent` names a node ID,
   not a host.

3. Deploy the runtime, prepare the dataset, and launch the run:

   ```bash
   venv/bin/python -m tools.setup_devices configs/cluster.yaml \
     --workdir /root/disttrain --download-data
   ./run.sh configs/cluster.yaml mnist-cluster --mode ssh --workdir /root/disttrain
   ```

The device setup command copies changed runtime files and prepares a virtual
environment on each host. `--download-data` prepares MNIST on the worker and
evaluator hosts. The example's relative `data.root` resolves to
`/root/disttrain/datasets` on those hosts. For an existing dataset,
set `data.root` to its location and omit `--download-data`.

The launcher sends the configuration to every node and collects results in
`logs/mnist-cluster/` on the launcher host. Add `--dry-run` to either command
to check the configuration and host placement without connecting.

## Configuration

Copy [the example YAML](configs/example_config.yaml) to start an experiment.

### Topology and synchronization

Each node has a unique `id`, a `role`, and a `host`. A run needs one root
server (`root_ps`), one evaluator (`eval`), and at least one worker (`worker`).
For a hierarchical topology, add one or more edge servers (`edge_ps`) with
`parent: root` and a reachable `endpoint`. Set each worker's `parent` to its
edge's ID. The root serves either workers or edges, not both in the same run.

The top-level `mode` sets the default synchronization policy.
A `sync` server waits for a contribution from each active child.
An `async` root applies contributions as they arrive.
An `async` edge forwards without waiting for every worker and combines new
contributions while waiting for the root's reply.
The root and each edge can override the default with their own `mode`.
Workers and the evaluator do not set a policy.

### Other settings

- `workload`: use `lenet_mnist` or `resnet_cifar10`.
- `data`: set the dataset `root`; omit `train_samples` and `eval_samples` to
  use the full splits. Subsets shorten the run, not the download.
- `training`: set `batch_size`, `learning_rate`, and `n_epochs`.
  `local_steps` controls how many batches a worker accumulates before sending
  gradients, without updating its model. `max_rounds` caps root updates, not
  samples. `eval_interval` sets the number of root updates between snapshots
  sent to the evaluator.
- `delay_s`: set on a worker to pause before each gradient contribution.
  This simulates a slow worker without limiting CPU or network bandwidth.
- `model`: set `save_final: true` to save the final model weights.
  Set `load_weights` to a saved model file for the same workload to start a new
  run from those weights. The path is read on the root host, relative to the
  run's working directory if not absolute. This does not resume an earlier run.

## Results and tools

Each run saves its config, one log per node, a `summary.json` with the outcome,
and per-node metric files in `logs/<run-name>/`. For SSH runs, this directory
is on the launcher host.

With `model.save_final: true`, the run directory also contains
`<root-id>.metrics/model.pt` after successful completion, even when CSV
metrics are disabled. For an SSH warm start, copy the file to the root host
before launching.

### Dashboard

Open the dashboard on the machine holding the run directories:

```bash
venv/bin/python -m pip install -r requirements_analysis.txt
venv/bin/python -m streamlit run dashboard/app.py
```

Select runs to compare training progress, evaluation results, and resource use.
The dashboard reads `logs/` by default. Set **Run directory** to read results
from another location.

### Operation traces

Operation traces show when individual operations start and how long they take
on each node. To record a trace, copy the example to `configs/trace.yaml` and add:

```yaml
metrics:
  trace_duration_s: 5
```

Each node records operations that start within five seconds of its first
traced operation. Run the config and export the trace:

```bash
./run.sh configs/trace.yaml mnist-trace --mode local
venv/bin/python -m tools.export_trace logs/mnist-trace --output mnist-trace.json
```

Open the JSON file in [Perfetto](https://ui.perfetto.dev/).

### Standalone baseline

Use the standalone trainer to measure training and final evaluation in a single
process, with no distributed communication. It uses the model, data limits,
and training settings in the config. Use `local_steps: 1` and leave
`max_rounds` unset.

```bash
venv/bin/python -m tools.train configs/example_config.yaml --data-root datasets > baseline.json
```

## Design choices

### Communication

The framework uses ZeroMQ over TCP for message framing and peer routing.
Training, evaluation, and run control use separate connections. Each process
connects to peers at addresses defined in the config; the framework decides
when to send a message, wait for a reply, or update the model.

An earlier implementation used MPI ranks and tags for those exchanges. MPI
supports both direct messages and collectives such as gradient reduction.
ZeroMQ fits the current launch model, where roles start independently and find
each other through configured addresses rather than a shared MPI job.

### Training

Only the root runs stochastic gradient descent. This keeps the optimizer in
one place while the root and edges can use different synchronization policies.
Asynchronous training can apply gradients computed on older model parameters.
PyTorch Distributed Data Parallel with Gloo would provide a synchronous CPU
baseline: workers reduce gradients together and update their own model copies.
That model does not expose the root and edge update rules this framework
compares. Neither MPI nor DDP is benchmarked here.

The topology and synchronization policies stay fixed throughout a run.
Interrupted or failed runs do not resume automatically.

## Repository layout

- [`disttrain/`](disttrain/): training roles, communication, and measurement.
- [`tools/`](tools/): launch, deployment, trace export, and standalone training.
- [`dashboard/`](dashboard/): run analysis and visualization.
- [`tests/`](tests/): protocol, runtime, and analysis tests.
