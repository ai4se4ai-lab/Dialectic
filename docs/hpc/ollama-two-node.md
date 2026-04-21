# Two-Node Ollama Walkthrough

This guide walks through the full lifecycle of a Dialectic HPC run:
a GPU Slurm job that serves Ollama, and a CPU job (or interactive session)
that uses the model to produce research output.

## Prerequisites

- Alliance account with GPU allocation
- Ollama installed under `~/.local/bin/` (see [alliance-compute-canada.md](alliance-compute-canada.md))
- Repo cloned to `$HOME` or `$PROJECT`:
  ```bash
  git clone <repo-url> ~/Dialectic && cd ~/Dialectic
  ```
- `.env` configured:
  ```bash
  cp .env.example .env
  ```

## Step 1 — Configure `.env`

Edit `.env` (the `.env.example` documents every variable):

```bash
# Model to pull and serve
OLLAMA_MODEL=llama3.2          # 2 B, fast; or mistral, qwen2.5-coder:7b, deepseek-r1:8b …

# Bind Ollama to all interfaces so sibling nodes can connect
OLLAMA_HOST=0.0.0.0
OLLAMA_PORT=11434

# Where to write the endpoint discovery file (must be on shared storage)
DIALECTIC_ENDPOINT_DIR=/scratch/$USER/dialectic-jobs
```

> For workers that access the endpoint file, the path must be the **same**
> absolute path from both nodes.

## Step 2 — Edit the GPU job script

Open `hpc/slurm/ollama-serve.slurm` and fill in the site-specific lines:

```bash
#SBATCH --account=YOUR_ALLOC          # e.g. def-yourpi
#SBATCH --partition=YOUR_GPU_PARTITION # e.g. gpu
#SBATCH --gres=gpu:1                  # or gpu:a100:1 on Narval
#SBATCH --time=04:00:00               # how long you need the model running
```

If Ollama is not in `$PATH`, uncomment and adapt the `export PATH` line near
the top of the script.

## Step 3 — Submit the GPU job

```bash
GPU_JOB=$(sbatch --parsable hpc/slurm/ollama-serve.slurm)
echo "GPU job: $GPU_JOB"
```

Monitor startup:
```bash
squeue -u $USER
tail -f dialectic-ollama-${GPU_JOB}.out
```

Wait until you see lines like:
```
[dialectic] Ollama is ready.
[dialectic] Model ready.
[dialectic] Endpoint file written: /scratch/you/dialectic-jobs/llm_endpoint.env
[dialectic] Smoke test response: OK
```

## Step 4a — Submit the CPU worker job (batch)

Edit `hpc/slurm/research-worker.slurm` (`--account`, `--partition`), then:

```bash
sbatch --dependency=after:${GPU_JOB} hpc/slurm/research-worker.slurm
```

The worker will start automatically once the GPU job is RUNNING. It reads
`llm_endpoint.env`, waits for the endpoint to be reachable, then calls
`tools/llm_complete.py` and writes the output to
`research_output_<JOBID>.md` in `$SLURM_SUBMIT_DIR`.

You can customise the prompt without editing the script:
```bash
export DIALECTIC_PROMPT="Explain the key contributions of chain-of-thought prompting."
export DIALECTIC_OUTPUT_FILE="/scratch/$USER/cot_summary.md"
sbatch --dependency=after:${GPU_JOB} hpc/slurm/research-worker.slurm
```

## Step 4b — Interactive use on a login node

If you just want to run a single query interactively (without a worker job):

```bash
# Wait for the GPU job to write the endpoint file, then:
source /scratch/$USER/dialectic-jobs/llm_endpoint.env
echo $LLM_BASE_URL   # should print http://<gpu-node>:11434/v1

python tools/llm_complete.py \
    --prompt "Summarise the key findings of RAG-based QA systems." \
    --output /scratch/$USER/dialectic-jobs/rag_summary.md
```

> The login node can reach compute nodes over the cluster network, so no
> SSH tunnel is needed when running on the login node itself.

## Step 5 — Using the MCP server with an IDE

If you are using Cursor / Claude Code on the login node (via VS Code Remote),
you can point the llm-chat MCP server at the Ollama endpoint:

```bash
source /scratch/$USER/dialectic-jobs/llm_endpoint.env
# In your IDE's MCP config, set:
#   LLM_BASE_URL=$LLM_BASE_URL
#   LLM_MODEL=$LLM_MODEL
#   LLM_INSECURE_NO_AUTH=1
#   LLM_API_KEY=   (leave empty)
```

Or set the variables globally in your shell before starting the IDE:
```bash
export LLM_BASE_URL="http://<gpu-node>:11434/v1"
export LLM_MODEL="llama3.2"
export LLM_INSECURE_NO_AUTH="1"
```

## Single-job (one allocation, two steps) alternative

For short interactive experiments, use `salloc` to get a two-node allocation
and run both the server and client in the same job:

```bash
salloc --account=YOUR_ALLOC --partition=gpu --gres=gpu:1 \
       --nodes=2 --cpus-per-task=4 --mem=16G --time=01:00:00

# In the allocation shell:
GPU_NODE=$(srun --nodes=1 --ntasks=1 hostname -f)

# Start Ollama on the GPU node in the background
srun --nodes=1 --ntasks=1 --nodelist=$GPU_NODE \
     bash -c 'OLLAMA_HOST=0.0.0.0:11434 ollama serve &
              sleep 30; ollama pull llama3.2; echo READY' &

# Export endpoint for local use
export LLM_BASE_URL="http://${GPU_NODE}:11434/v1"
export LLM_INSECURE_NO_AUTH=1
export LLM_MODEL=llama3.2

# Wait, then run
sleep 45
python tools/llm_complete.py --prompt "Hello from HPC!" --smoke
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `GPU job without specifying a GPU type` (sbatch) | Scheduler needs a concrete GPU kind, not `--gres=gpu:1` | Edit `hpc/slurm/ollama-serve.slurm`: set `#SBATCH --gres=gpu:<TYPE>:<COUNT>` using a type your site lists (e.g. `h100`, `a100`, `t4`, or a full name like `nvidia_h100_80gb_hbm3_1g.10gb`). |
| `Ollama did not become ready within 5 minutes` | GPU node can't start (OOM, CUDA error) | Check `nvidia-smi` in job log; try smaller model |
| `curl: connection refused` in worker | GPU node hostname not resolving | Verify `LLM_BASE_URL` in `llm_endpoint.env`; check cluster network |
| Worker exits immediately with `Endpoint file not found` | GPU job not yet running | Add `--dependency=after:GPU_JOBID` or wait longer |
| Model output is empty / very short | Model too small for the task | Switch to a larger variant (e.g. `llama3.2:70b`, `qwen2.5:72b`) |
| `CUDA out of memory` during model pull | Insufficient GPU VRAM | Choose a quantized model (e.g. `q4_0`) or request more GPU RAM |
