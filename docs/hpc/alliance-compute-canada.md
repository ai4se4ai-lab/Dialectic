# Alliance / Compute Canada Cluster Guide

This document covers cluster-specific details for running Dialectic on
Alliance Canada systems (Narval, Béluga, Cedar, Graham).

## Available systems (2026)

| Cluster | Notable GPUs | Good for |
|---------|-------------|---------|
| Narval | A100 (40 GB) | Large models (70B+), multi-GPU |
| Béluga | V100 (32 GB) | Mid-size models (13–34B) |
| Cedar | V100 (16 GB), P100 | Smaller models (7–13B) |
| Graham | V100 (16 GB), T4 | Development and testing |

> Always check `sinfo -s` on the login node for current partition availability.
> Quota and fair-share policies change; confirm with `diskusage_report`.

## Recommended partitions

For the **GPU job** (`ollama-serve.slurm`):

| Cluster | Partition name | Flag |
|---------|---------------|------|
| Narval | `gpu` | `--gres=gpu:a100:1` |
| Béluga | `gpu` | `--gres=gpu:v100l:1` |
| Cedar | `gpu` | `--gres=gpu:v100l:1` |
| Graham | `gpu` | `--gres=gpu:v100l:1` |

For the **CPU worker job** (`research-worker.slurm`):

Use `--partition=compute` (Narval/Béluga) or `--partition=cpubase` (Cedar/Graham).
A `--time=01:00:00` allocation with 4 CPUs / 8 GB is typically sufficient.

## Installing Ollama (no root required)

Alliance clusters do not provide Ollama as an environment module at the
time of writing. Install it to your home directory:

```bash
# Run once from the login node
curl -fsSL https://ollama.com/install.sh | OLLAMA_INSTALL_DIR=$HOME/.local sh
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
ollama --version   # should print the version
```

Models are cached under `~/.ollama/models/` by default. The first `ollama pull`
for a large model (e.g., 13 B → ~8 GB) may take several minutes. Run the
pull on a **compute node** (inside a job) to avoid straining the login node
and to benefit from faster internal network bandwidth.

## Shared filesystem for endpoint discovery

The GPU job writes `llm_endpoint.env` to `$DIALECTIC_ENDPOINT_DIR`.
Set this to a path on a shared filesystem accessible from all nodes in your
allocation. Good choices:

| Path | Notes |
|------|-------|
| `$SCRATCH` | Fast, large quota, **not backed up** — ideal for job outputs |
| `$PROJECT` | Backed up, shared with your PI's group |
| `$HOME` | Backed up, smaller quota — use only for small files |

Example in `.env`:
```bash
DIALECTIC_ENDPOINT_DIR=/scratch/$USER/dialectic-jobs
```

## Node-to-node networking

Within a **single multi-node Slurm allocation** (e.g. `--nodes=2`), all nodes
can reach each other by hostname on the cluster's InfiniBand / Ethernet fabric.
`hostname -f` returns the fully-qualified domain name (FQDN) that sibling nodes
can resolve.

The GPU job writes:
```bash
export LLM_BASE_URL="http://<gpu-node-fqdn>:11434/v1"
```

A worker running in the **same allocation** can simply use this URL directly.

### Separate job dependency

If the GPU job and worker are **separate Slurm jobs** (the recommended pattern):

```bash
GPU_JOB=$(sbatch --parsable hpc/slurm/ollama-serve.slurm)
sbatch --dependency=after:${GPU_JOB} hpc/slurm/research-worker.slurm
```

`--dependency=after:N` starts the worker only once job N is **running**
(not just scheduled), ensuring the endpoint file exists. The worker then reads
the file from shared storage and connects over the cluster network.

> Note: `--dependency=afterok:N` waits until job N **succeeds**, which only
> happens when `ollama-serve.slurm` exits naturally (at its wall-clock limit).
> Use `after:N` so the worker can start as soon as Ollama is running.

## Firewall / port notes

Alliance clusters do **not** expose compute-node ports to the public internet.
Port 11434 (Ollama default) is accessible only within the cluster's internal
network. This is the desired behavior for security.

If you need to connect to Ollama from your **laptop**:

```bash
# SSH tunnel through the login node (forward local port 11434 to the GPU node)
ssh -L 11434:<gpu-node-hostname>:11434 <username>@<cluster-login>.computecanada.ca
# Then on your laptop:
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_INSECURE_NO_AUTH=1
python tools/llm_complete.py --prompt "hello"
```

The tunnel must remain open while you use the model.

## CUDA and module loading

Ollama bundles its own GPU runtime, so you generally do **not** need to load
a CUDA module separately. If your site admin's Ollama build does require a
specific CUDA version, add the module load to the GPU job script:

```bash
# Example — check with your sysadmin for the correct module name
module load StdEnv/2023 cuda/12.2
```

## Slurm account and allocation

Replace `YOUR_ALLOC` in the `.slurm` files with your PI's allocation ID:

```bash
grep -r YOUR_ALLOC hpc/slurm/
# Edit each file and replace YOUR_ALLOC with e.g. def-mypi
```

Check your allocations:
```bash
sacct -u $USER --format=Account | sort -u
```

## Checking job status

```bash
squeue -u $USER                        # running/pending jobs
tail -f dialectic-ollama-<JOBID>.out   # GPU job log
cat $DIALECTIC_ENDPOINT_DIR/llm_endpoint.env   # endpoint once ready
```
