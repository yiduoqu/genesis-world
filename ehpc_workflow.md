# EuroHPC workflow overview

High-level summary of how we run Genesis simulations on the EuroHPC JU system **Arrhenius**. The step-by-step
operational details live in `hpc/eurohpc_runbook.md`; this file is the map of the process.

## 1. How EuroHPC access works (high level)

EuroHPC JU is an EU initiative that co-owns a handful of LCU-class supercomputers. Access is not per-machine
sign-up: research groups apply through project calls (e.g. EuroHPC Single Access), a peer review grants a project
an **allocation** (compute hours + storage) on a named system, and the allocation defines an **account id** used
for every job submission.

- **Allocation** -> project in the EuroHPC Federation Platform (EFP, `docs.my-eurohpc.eu`), which fronts the
  connected systems (Leonardo, LUMI, Karolina, Arrhenius, ...).
- **Identity**: logins federate through **MyAccessID** (your institution's eduGAIN/EUDI identity). There is no
  per-system password; authentication is your institutional identity + an SSH certificate.
- **SSH-CA**: an EFP certificate authority signs short-lived SSH certificates instead of registering long-term
  public keys. You keep one local key pair (`~/.ssh/id_EFP`), log in to `https://sshca.my-eurohpc.eu`, and the
  portal gives you one-time commands that fetch a certificate and connect to the resource.
- **Arrhenius** specifics: Swedish system (NAISS/KTH), 382 GPU nodes each with 4 NVIDIA GH200 Grace-Hopper
  superchips (aarch64 CPU + Hopper GPU), Slingshot interconnect, SLURM scheduler, Lmod modules. Good fit for
  Genesis because `quadrants` needs CUDA (LUMI's AMD GPUs would not run it).

## 2. End-to-end process (one full cycle)

```
local Windows/WSL2 workstation                     Arrhenius cluster
-------------------------------------              -------------------------------------
1. edit Genesis fork + examples
2. stage assets + scripts  --------------------->
                                                   3. SSH-CA login (certificate from portal)
                                                   4. build env: Lmod PyTorch + venv, pip -e .
                                                   5. sbatch hpc/run_drop_test.sbatch
                                <---------------   6. SLURM queues the job on a `gpu` node
                                                   7. job runs drop test, writes mp4 + log
8. scp video/results back, review, iterate
```

Steps 3-5 are setup (rarely repeated); the daily loop is 2 -> 5 -> 8.

## 3. How the jobs work (high level)

The cluster is a batch system: you never run long work on the login node, you **describe** the job in a script and
SLURM decides when and where it runs.

- A job script (`hpc/run_drop_test.sbatch`) declares resource **requirements**: account, partition (`gpu`),
  node count, GPU count (`--gpus=1`), walltime, memory, CPUs - and a body with the shell commands to run.
- `sbatch <script>` submits it; SLURM queues against the allocation, picks a free GH200 node with the requested
  GPU, and runs the script there with its own environment (SLURM env vars, module stacks).
- `interactive` is the special-case job that gives you a shell on a GPU node for debugging, still billed from
  the allocation.
- The runbook job does: activate venv, point `ASSET_DIR` at the staged asset folder, run the Python drop test,
  write outputs (`out/drop_test_job-<jobid>/`) plus a SLURM log next to the script.
- Results are files on the cluster filesystem, not streamed: home quota is 30 GiB, so assets/outputs live under
  `/nobackup/proj/<project>/` (starts at 250 GiB); job-local scratch is `/scratch/local` (node-local, ephemeral).

## 4. Where each repo piece fits

| Piece | Role |
|---|---|
| `examples/deformable/diaggen_asset_drop_test.py` | The workload: TetGen asset -> FEM drop test -> mp4/logs |
| `hpc/run_drop_test.sbatch` | Job description: resources + run commands |
| `hpc/eurohpc_runbook.md` | Operational detail: SSH-CA, env build, staging, debugging |
| `D:/DATA/diaggen/selected_assets_for_video_2026-09-15_v1/` | Asset source (staged via scp/rsync) |

## 5. Open risks (checked on first cluster run)

- `quadrants==1.3.0` ships prebuilt CUDA wheels for x86_64; Arrhenius is aarch64, so the first `pip install -e .`
  may need a source build or an Apptainer image.
- Genesis FEM contact behavior on GH200 (sm90) is untested until we fire the first job.
