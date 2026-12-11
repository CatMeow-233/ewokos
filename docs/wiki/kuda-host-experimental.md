# Appendix: KUDA on a Linux Host — Offline Gate and Experimental Tier

> Language: **English** | [中文](kuda-host-experimental.zh.md)
>
> Goal: know what the `projects/` fork adds around KUDA and the llm engine
> for an ordinary Linux PC: the RTX 5090 route (Route B1) and how far it has
> been tested, the one-command offline gate `check_host.sh`, the experimental
> tier where new training algorithms, kernels and self-contained modules live
> next to the stable code, and what to do after merging upstream. This page is an overview; the details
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
GPU (gcc 13, clang 18, Python 3.13 with numpy). The bring-up commands in section 1 ran there only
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
`結果：全部通過`, also when run from the main repository root as shown; the `x`
step reports `12 項，檢查通過 6492、失敗 0` (12 rows, 6492 passing checks).
Some sub-checks of the `formula` module (section 3) need things a host may
lack, such as `python3` 3.8 or later with numpy, a C++ compiler, or a clang
that can emit AArch64 assembly. On a host without one of them that sub-check is
skipped, the `x` step is reported as partly skipped, and the last line is
`結果：通過（1 項部分略過：x）` with exit code 0. That is expected and not a
failure, but the skipped sub-check checked nothing. For example, with no
`python3` on `PATH` the `x` step reports 13 rows and 6486 passing checks.
Options (`--only`, `--skip`, `--list`, ...), statuses and every form of the
last line are in [`llm/scripts/README.md`](../../projects/llm/scripts/README.md).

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

All results of the three algorithms come from the CPU simulator; device paths
are f32. Speed, memory and tokens-per-second results on the card are still
marked "待 RTX 5090 實測" (to be measured on the RTX 5090) in the project docs.

Two **self-contained modules** use neither the engine nor the device; their
libraries are plain C (the C standard library, plus libm for `ceql`) and run
on the CPU only:

- **`formula`** (`llm/experimental/formula/`): oblivious piecewise sparse
  formula networks. A model with inputs x[0..n-1] and outputs o = 0..K-1 is a
  sum of M sub-tables. Sub-table m has D_m hyperplane gates that are all
  evaluated; their sign bits form a bucket index, and each of the 2^D_m
  buckets is an affine function on a sparse support S_m:

  ```
  f_o(x) = Σ_m ( b[m][k_m(x)][o] + Σ_{j∈S_m} w[m][k_m(x)][o][j] · x[j] )
  k_m(x) = Σ_{d<D_m} 2^d · 1[ <a[m][d], x> + c[m][d] > 0 ]
  ```

  The module has the API `fnet.h` (model, the `.fnet` text format, a float
  evaluator with a fixed operation order, a double reference, and a
  generator of branch-free C headers), the tool `fnetc` (`check`, `emit`,
  `eval`, `gen`, `bench`), and a Python bridge `formula/py/fnetpy.py`
  (Python 3.8 or later, standard library; numpy optional). The bridge writes,
  reads, checks and evaluates `.fnet` models from Python data, and its
  selftest compares its results bit for bit with `fnetc`.
- **`ceql`** (`llm/experimental/ceql/`): the CEQL basis of an equation
  learner, regularised through the complex plane. With u = w·x + b and
  δ ≥ 0:

  ```
  phi_inv(u; δ) = Re( 1 / (u + iδ) ) = u / (u² + δ²)
  phi_log(u; δ) = log | u + iδ |     = ½ · log(u² + δ²)
  ```

  Only the basis is there: values, exact derivatives, and the neuron forward
  and backward pass, in f64 and f32.

Both are reference implementations written from these formulas, not the code
of the original research. Not included: a trainer, the tree executor and
multi-start search around the CEQL basis, trained models, and a converter
from existing model files to `.fnet` (the bridge reads only Python data and
its own npz layout). No measurement made on other machines is reproduced.
Nothing was run on a GPU or on AArch64 hardware; the AArch64 checks of the
generated C read only the assembly that clang emits. A short run from
`projects/`:

```sh
sh llm/experimental/build.sh sim
mkdir -p llm/build/fnet_demo
llm/build/x_sim/fnetc gen --inputs 4 --outputs 2 --tables 2 --gates 2 --support 2 --seed 7 -o llm/build/fnet_demo/small.fnet
llm/build/x_sim/fnetc check llm/build/fnet_demo/small.fnet
python3 -B llm/experimental/formula/py/fnetpy.py check llm/build/fnet_demo/small.fnet
```

Both checks print
`格式正確：inputs 4、outputs 2、tables 2、係數 68 個、depth 2 到 2、support 最多 2 個`
("format correct: ..."). `-B` keeps Python bytecode out of the source tree.

**Modules by convention.** An experimental module is a directory
`llm/experimental/<name>/` with `include/`, `src/*.c`, `tests/test_*.c` and
optional tools `bin/<tool>.c`; it is found without editing any list.
`build.sh sim` builds each tool as `llm/build/x_sim/<tool>` (this is how
`fnetc` is built). Each test gets three environment variables: `X_MOD_BIN`
(the built tools), `X_MOD_SRC` (the tree's `llm/experimental`, read only) and
`X_TEST_CC` (the C compiler). The summary of the `x` step has one row per test
(on the current tree 12 rows, among them `test_ceql` with 85 checks and
`test_formula` with 346). It can also show three other kinds of row: a failed
`tool:<name>` row for a tool that did not build; a skipped `mod:<name>` row
for a module that has sources or tools but no test; and a skipped
`test_<name>_skips` row when a test skipped sub-checks because the host lacks
something. The skip lines are printed under that row, at most 10 of them.
With one skipped row the result is `結果：通過（1 項略過）`, not `全部通過`. Without
`python3`, for example, `test_formula` passes 340 checks and a
`test_formula_skips` row appears.

**Where a contributor starts:** read
[`llm/experimental/README.md`](../../projects/llm/experimental/README.md)
(sections 4.5 and 4.6 for the two modules, and section 6, the checklist for
adding a module directory `llm/experimental/<name>/`) and the rules C1–C7 in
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
| [`llm/experimental/README.md`](../../projects/llm/experimental/README.md) | entry point of the experimental tier: build, tests, the three algorithms, the modules `formula` and `ceql`, adding an algorithm or module, limits, RTX 5090 result table |
| [`llm/experimental/DESIGN.md`](../../projects/llm/experimental/DESIGN.md) | design contract: rules C1–C7 and the "DESIGN x.y" sections cited by code and tool output |
| [`kuda/experimental/README.md`](../../projects/kuda/experimental/README.md) | rules for experimental kernels (`ops_x`) and the steps for a new kernel |
| [`kuda/backends/README.md`](../../projects/kuda/backends/README.md) | the two host backends: `cuda_driver_b1` and `sim_host` |
| [`kuda/backends/cuda_driver_b1/README_5090.md`](../../projects/kuda/backends/cuda_driver_b1/README_5090.md) | RTX 5090 bring-up guide |
| [`llm/scripts/README.md`](../../projects/llm/scripts/README.md) | host scripts, the gate in detail, the procedure after merging upstream |

The project documents are written in Traditional Chinese.

---

Back to [28 KUDA](28-kuda.md); unfamiliar abbreviations are in the
[glossary](99-glossary.md).
