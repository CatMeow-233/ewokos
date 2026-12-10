# Appendix: KUDA on a Linux Host — Offline Gate and Experimental Tier

> Language: **English** | [中文](kuda-host-experimental.zh.md)
>
> Goal: know what the `projects/` fork adds around KUDA and the llm engine
> for an ordinary Linux PC: the RTX 5090 route (Route B1) and how far it has
> been tested, the one-command offline gate `check_host.sh`, the experimental
> tier where new training algorithms and kernels live next to the stable code,
> and what to do after merging upstream. This page is an overview; the details
> live in the documents under `projects/` linked at the end.
>
> Read [28 KUDA](28-kuda.md) first for the `ku*` API itself.
> Terminology is collected in the [glossary](99-glossary.md).

**KUDA** (`projects/kuda`) is the in-house library **libkuda**: a
CUDA driver-API style compute layer whose `ku*` functions follow NVIDIA's
`cu*` driver API, with a built-in CPU simulator so code runs without a GPU
(see [`kuda/README.md`](../../projects/kuda/README.md) and
[28 KUDA](28-kuda.md)). The **llm engine** (`projects/llm`) is a GGUF
inference stack (CLI `llm`, HTTP service `llm_server`) that sends all its
compute through KUDA (see [`llm/README.md`](../../projects/llm/README.md)).
The fork's additions are host-side. The only upstream file it patches is
`llm/libs/engine/src/llm.c` (host build switches plus two fixes copied from
upstream), listed in `README_5090.md`.

Everything on this page was checked only on an x86-64 Linux host without a
GPU (gcc 13, clang 18). The bring-up commands in section 1 ran there only
against a mock driver and a fake `nvcc`. **Nothing was run on a GPU or
verified on an RTX 5090.**

---

## 1. The RTX 5090 route (Route B1)

On a Linux PC with NVIDIA's official driver, the same libkuda API is
implemented on the real CUDA driver API **at link time**: the build links
`kuda/backends/cuda_driver_b1/` (`kuda_cuda.c` + `cuda_bridge.c`) in place of
libkuda, plus the official `libcuda`. No EwokOS and no custom GPU driver are
involved. The shim implements the 21 `ku*` functions that `llm`,
`llm_server` and the experimental tier use (`kuda.h` declares 46); any other
`ku*` call fails at link time instead of misbehaving silently.

| Step | Command (from `projects/`) | Output |
|---|---|---|
| Compile kernels for sm_120 | `sh kuda/scripts/build_cubins_sm120.sh` | `kuda/cubin/sm_120/ops.cubin`, experimental `llm/build/cubin_sm_120/ops_x.cubin` |
| Build the stable programs | `sh llm/scripts/build_linux_5090.sh` | `llm/build/linux_5090/{llm,llm_server}` |

**Status:** the code is written and tested on the host against a **mock
driver** (`kuda/backends/cuda_driver_b1/tests/mock_cuda/`) and a fake `nvcc`.
No kernel has been compiled with a real `nvcc`, no cubin for sm_120 exists in
the tree, and nothing has run on a card yet. The bring-up order, exit codes
and the checklist for the first run on the card are in
[`README_5090.md`](../../projects/kuda/backends/cuda_driver_b1/README_5090.md).

## 2. The offline gate: `check_host.sh`

`llm/scripts/check_host.sh` runs every offline check in one go. It needs no
GPU and no CUDA Toolkit. It runs six steps in order:

| Step | What it checks | Script |
|---|---|---|
| `b1` | Route B1 shim self-check against the mock driver (46 items with `system/`, 41 without) | `kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh` |
| `selftest` | stable engine's `llm --selftest` on the CPU simulator, compared with a recorded baseline | `llm/scripts/host/selftest_sim.sh` |
| `simimg` | host loader that lets the simulator load a cubin/fatbin image | `kuda/backends/sim_host/tests/run.sh` |
| `api` | API lock: the stable headers `kuda.h`, `kuda_sim.h`, `llm.h`, `gguf.h`, `tok.h` may only gain items | `llm/scripts/host/api_lock.sh` |
| `x` | all tests of the experimental tier | `llm/experimental/tests/run.sh` |
| `abi` | kernel parameter layout of the experimental kernels (clang PTX vs. the simulator's table) | `kuda/experimental/ops/tests/abi_check.sh` |

Run it from the **main repository root**. The script finds its own tree, and
the main repository's `system/` directory is found next to `projects/` by
default (set `EWOKOS_SYS=<main repository>/system` if it is elsewhere):

```sh
sh projects/llm/scripts/check_host.sh
sh projects/llm/scripts/check_host.sh --cc clang
```

A full run takes about 100 seconds. Logs go to `projects/llm/build/check_host/`
(change with `CHECK_HOST_OUT=<dir>`). The last line must be
`結果：全部通過` ("all passed") and the exit code 0; exit 1 means a step
failed, 2 a usage error. Without `system/` the `selftest` step and some `b1`
items are reported as skipped (not as failures); the last line is then
`結果：通過（1 項略過；1 項部分略過：b1）` with exit code 0, and a skipped
check checked nothing. On the current tree both compilers give
`結果：全部通過`, also when run from the main repository root as shown. Options (`--only`,
`--skip`, `--list`, ...), statuses and every form of the last line are in
[`llm/scripts/README.md`](../../projects/llm/scripts/README.md).

Run the gate with gcc and with clang before every commit to `projects/`.

## 3. The experimental tier

The rule is **additive only**: new algorithms and kernels are added as new
files in fork-owned directories (`llm/experimental/`, `kuda/experimental/`)
next to the stable code, and never change it. The stable headers, the stable
kernel image `ops.cubin`, the existing programs and the upstream files stay as
they are; the stable builds do not compile any experimental file. The gate
enforces this mechanically: `api` locks the headers, `selftest` compares the
stable engine with its baseline, `b1` checks that every user calls only the
21 `ku*` functions the shim provides. The experimental tier has its own
versioned headers, its own tool `llm_x`, its own tests, and its own kernel
module **`ops_x`**: 8 kernels, one per `kuda/experimental/ops/x_<name>.cu`.
The simulator runs their C twins (the same `.cu` compiled as C); on the card
`ops_x.cubin` is loaded separately from `ops.cubin`. The kernels are
reference grade: correct and simple, not tuned.

The three algorithms (code in `llm/experimental/speed/`):

- **RMSNorm weight folding.** When a linear layer reads the output of
  RMSNorm, the norm weight g can be multiplied into the layer (W[r][j] *= g[j])
  and g set to 1.0 without changing the model mathematically. `llm_x fold`
  rewrites an F32 GGUF file this way (llama, mistral, qwen2, qwen3, phi3; gemma
  models are refused). The tests assert that each folded weight is the
  correctly rounded f32 product W[r][j]·g[j] bit for bit, that the folded
  norms are 1.0 and every other byte of the file is unchanged, and that the
  folded model's logits differ from the original's by at most 1e-6 through
  the engine's double reference and 1e-5 through the simulated device (both
  as max|Δz|/max|z|). In this engine the norm kernels still run after
  folding, so no decode speed-up is expected; none was measured.
- **Chunked cross-entropy with an online log-sum-exp.** The loss and its
  gradient over the vocabulary are computed chunk by chunk; the log-sum-exp is
  accumulated as each chunk arrives, so the full N×V logits matrix never
  exists. The only logits buffer on the device has N·min(C,V) floats instead
  of N·V. In double precision the chunked result equals the unchunked one to
  1e-13 in the tests.
- **Top-K plus tail-bucket KL distillation loss.** The teacher gives, per
  position, K token logits and its full log-normaliser; every other token goes
  into one tail bucket. The loss is the exact KL divergence between teacher
  and student after both are coarsened to these K+1 outcomes. It is a **lower
  bound** of the full-vocabulary KL, equal to it only when the two
  distributions have the same shape inside the tail; it is not the full KL.

All results come from the CPU simulator; device paths are f32. Speed, memory
and tokens-per-second results on the card are still marked
"待 RTX 5090 實測" (to be measured on the RTX 5090) in the project docs.

**Where a contributor starts:** read
[`llm/experimental/README.md`](../../projects/llm/experimental/README.md)
(its checklist for adding an algorithm as a module directory
`llm/experimental/<name>/`) and the rules C1–C7 in
[`DESIGN.md`](../../projects/llm/experimental/DESIGN.md). For a new kernel,
follow [`kuda/experimental/README.md`](../../projects/kuda/experimental/README.md)
and run `sh kuda/experimental/ops/tests/abi_check.sh`. Then run the gate.

## 4. After merging upstream

The fork merges upstream `ewokos.projects` regularly. In short:

1. Start the merge of the main repository first (upstream branch `master`),
   so that `system/` is the merged one; its only conflict is the `projects`
   submodule pointer, which stays open for now. Then merge upstream `main`
   inside `projects/` and run the gate on the merged tree.
2. Expect red steps where upstream changed something on purpose and fix them
   by hand: new stable kernel files must be classified in
   `kuda/scripts/kernels.manifest` **and** in the fallback list inside
   `kuda/scripts/build_cubins_sm120.sh` (`b1` item [7] compares both);
   new stable API items are recorded with `api_lock.sh --update`; a changed
   selftest result is compared against a pristine upstream tree with
   `selftest_sim.sh --tree <dir>` and, once the cause is shown to be upstream,
   recorded with `selftest_sim.sh --update` (or `--update --accept-abort`
   for a reviewed early abort).
3. Run the gate again with gcc and clang. A last line
   `結果：通過（1 項用了已接受的例外：selftest）` ("passed; 1 step used an
   accepted exception") means it passes only thanks to a reviewed exception
   recorded in the baseline.
4. Commit in `projects/`, then finish the main repository's merge by pointing
   the `projects` submodule at that commit (`git add projects`, `git commit`).

The full procedure is in
[`llm/scripts/README.md`](../../projects/llm/scripts/README.md).

## 5. Where the details are

| Document | Job |
|---|---|
| [`CLAUDE.md`](../../projects/CLAUDE.md) | short brief for the next maintainer: ownership map, rules, checks before every commit |
| [`llm/experimental/README.md`](../../projects/llm/experimental/README.md) | entry point of the experimental tier: build, tests, the three algorithms, adding an algorithm, limits, RTX 5090 result table |
| [`llm/experimental/DESIGN.md`](../../projects/llm/experimental/DESIGN.md) | design contract: rules C1–C7 and the "DESIGN x.y" sections cited by code and tool output |
| [`kuda/experimental/README.md`](../../projects/kuda/experimental/README.md) | rules for experimental kernels (`ops_x`) and the steps for a new kernel |
| [`kuda/backends/README.md`](../../projects/kuda/backends/README.md) | the two host backends: `cuda_driver_b1` and `sim_host` |
| [`kuda/backends/cuda_driver_b1/README_5090.md`](../../projects/kuda/backends/cuda_driver_b1/README_5090.md) | RTX 5090 bring-up guide |
| [`llm/scripts/README.md`](../../projects/llm/scripts/README.md) | host scripts, the gate in detail, the procedure after merging upstream |

The project documents are written in Traditional Chinese.

---

Back to [28 KUDA](28-kuda.md); unfamiliar abbreviations are in the
[glossary](99-glossary.md).
