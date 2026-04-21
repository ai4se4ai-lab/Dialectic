# Dialectic on HPC (Alliance / Compute Canada)

This directory documents how to run Dialectic research workflows on
Alliance Canada (formerly Compute Canada) HPC clusters using a two-node
Slurm arrangement: a **GPU job** that serves an open-source LLM via
[Ollama](https://ollama.com), and a **CPU job** (or local session) that
generates research output by calling the LLM through the same
OpenAI-compatible interface the llm-chat MCP server already uses.

## Contents

| Document | Purpose |
|----------|---------|
| [alliance-compute-canada.md](alliance-compute-canada.md) | Cluster-specific guidance: partitions, modules, shared filesystems, networking |
| [ollama-two-node.md](ollama-two-node.md) | Step-by-step walkthrough: GPU job → endpoint file → worker job |
| [environment-reference.md](environment-reference.md) | Full table of all `LLM_*`, `OLLAMA_*`, and `DIALECTIC_*` variables |

## Architecture overview

```
┌─────────────────────────────────┐       shared filesystem ($SCRATCH)
│        GPU Slurm job            │──────────────────────────────────┐
│  hpc/slurm/ollama-serve.slurm   │  writes llm_endpoint.env         │
│  ─────────────────────────────  │                                  │
│  ollama pull <model>            │                                  ▼
│  ollama serve (port 11434)      │         ┌────────────────────────────┐
└─────────────────────────────────┘         │  llm_endpoint.env           │
                │                           │  export LLM_BASE_URL=...    │
                │ HTTP on cluster network   │  export LLM_MODEL=...       │
                ▼                           │  export LLM_INSECURE_NO_AUTH│
┌─────────────────────────────────┐         └────────────────────────────┘
│       CPU worker (job / IDE)    │◄──source───────────────────────────┘
│  hpc/slurm/research-worker.slurm│
│  ─────────────────────────────  │
│  tools/llm_complete.py          │──► research_output_<JOBID>.md
│  mcp-servers/llm-chat/server.py │
└─────────────────────────────────┘
```

## Quick start (15 minutes)

1. **Clone and configure:**
   ```bash
   git clone <repo-url> Dialectic
   cd Dialectic
   cp .env.example .env
   # edit .env: set OLLAMA_MODEL and DIALECTIC_ENDPOINT_DIR
   ```

2. **Submit the GPU job:**
   ```bash
   # Edit hpc/slurm/ollama-serve.slurm: set --account, --partition
   sbatch hpc/slurm/ollama-serve.slurm
   # Note the job ID
   GPU_JOB=<JOBID>
   ```

3. **Submit the worker (depends on GPU job being RUNNING):**
   ```bash
   # Edit hpc/slurm/research-worker.slurm: set --account, --partition
   sbatch --dependency=after:${GPU_JOB} hpc/slurm/research-worker.slurm
   ```

4. **Or run interactively on a login node after the GPU job writes its endpoint:**
   ```bash
   source ${DIALECTIC_ENDPOINT_DIR}/llm_endpoint.env
   python tools/llm_complete.py --prompt "Summarise attention mechanisms."
   ```

See [ollama-two-node.md](ollama-two-node.md) for a detailed walkthrough.

## Running tests

```bash
# From the repo root:
pip install -r requirements.txt        # httpx + pytest
pytest tests/ -v
```
