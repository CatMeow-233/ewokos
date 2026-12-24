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
`llm/libs/engine/src/llm.c`: it splits the host build switch `LLM_HOST` into
"built on a POSIX host" and `LLM_HOST_UNIFIED_PTR` ("device pointers are host
pointers", simulator only), so that `-DLLM_HOST -DLLM_REAL_CUDA` builds for a
discrete GPU. The two upstream fixes the fork used to carry in that file are
upstream since `f79e78c`. Details are in `README_5090.md`.

Everything on this page was checked only on an x86-64 Linux host without a
GPU (gcc 13, clang 18, Rust 1.97, Python 3.13 with numpy). The programs ran there only against a mock
driver; the kernels were compiled with NVIDIA's `nvcc` 13.5.79 but not executed. **Nothing was run on a GPU or
verified on an RTX 5090.**

---

## 1. The RTX 5090 route (Route B1)

On a Linux PC with NVIDIA's official driver, the same libkuda API is
implemented on the real CUDA driver API **at link time**: the build links
`kuda/backends/cuda_driver_b1/` (`kuda_cuda.c` + `cuda_bridge.c`) in place of
libkuda, plus the official `libcuda`. No EwokOS and no custom GPU driver are
involved. The shim implements the 24 `ku*` functions that `llm`,
`llm_server` and the experimental tier use (`kuda.h` declares 60; before the
merge of upstream `f79e78c` it was 21 of 46); any other
`ku*` call fails at link time instead of misbehaving silently. One deliberate
difference: the official driver's `CUDA_ERROR_LAUNCH_FAILED` (719) is returned
as `KUDA_ERROR_UNKNOWN`, because the engine's `CHECK()` treats 719 as an Orin
false timeout and would keep running on a dead context. Whether an RTX 5090
reports kernel faults as 719 is not verified on the card.

| Step | Command (from `projects/`) | Output |
|---|---|---|
| Compile kernels for sm_120 | `sh kuda/scripts/build_cubins_sm120.sh` | `kuda/cubin/sm_120/ops.cubin`, experimental `llm/build/cubin_sm_120/ops_x.cubin` |
| Build the stable programs | `sh llm/scripts/build_linux_5090.sh` | `llm/build/linux_5090/{llm,llm_server}` |

**Status:** the code is written and executed on the host only against a **mock
driver** (`kuda/backends/cuda_driver_b1/tests/mock_cuda/`). With NVIDIA's
`nvcc` 13.5.79 all 56 stable kernel files and the 20 experimental ones compile
for sm_120, and the shim compiles without warnings against the real `cuda.h`;
no cubin for sm_120 is kept in the tree, and nothing has run on a card yet.
sm_120 has no native 4-bit matrix instruction: `ptxas` emulates the one the
Q4_K kernels use, so they will be slower than numbers scaled from Orin.
`KUDA_CUDA_IMPL=rust` builds the programs with a Rust version of the shim that
can replay a token's launches as a few CUDA graph launches (opt-in; section 3). The bring-up order, exit codes
and the checklist for the first run on the card are in
[`README_5090.md`](../../projects/kuda/backends/cuda_driver_b1/README_5090.md).

## 2. The offline gate: `check_host.sh`

`llm/scripts/check_host.sh` runs every offline check in one go. It needs no
GPU and no CUDA Toolkit. It runs seven steps in order:

| Step | What it checks | Script |
|---|---|---|
| `b1` | Route B1 shim self-check against the mock driver (61 items with `system/`, 55 without) | `kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh` |
| `selftest` | stable engine's `llm --selftest` on the CPU simulator, run twice and compared with two recorded baselines: descriptor mode (the simulator's own kernel table, `LLM_SIM_OPS=1`; 1582 checks) and fill mode (the shipped `kuda/cubin` image; 1551 checks) | `llm/scripts/host/selftest_sim.sh` |
| `simimg` | host loader that lets the simulator load a cubin/fatbin image | `kuda/backends/sim_host/tests/run.sh` |
| `api` | API lock: the stable headers `kuda.h`, `kuda_sim.h`, `llm.h`, `gguf.h`, `tok.h` may only gain items | `llm/scripts/host/api_lock.sh` |
| `x` | all tests of the experimental tier | `llm/experimental/tests/run.sh` |
| `abi` | kernel parameter layout of the experimental kernels (clang PTX vs. the simulator's table) | `kuda/experimental/ops/tests/abi_check.sh` |
| `rust` | the Rust workspace: the SIMD runtime of the `formula` module against its C version, and the Rust shim against the C shim on a mock driver that executes the kernels (skipped without cargo) | `llm/experimental/rust/tests/run.sh` |

Run it from the **main repository root**. The script finds its own tree, and
the main repository's `system/` directory is found next to `projects/` by
default (set `EWOKOS_SYS=<main repository>/system` if it is elsewhere):

```sh
sh projects/llm/scripts/check_host.sh
sh projects/llm/scripts/check_host.sh --cc clang
```

After the merge of upstream `f79e78c` the `selftest` step runs the full
upstream self-test twice, so a full run takes well over ten minutes: the last
gcc run of the current tree took 1477 s on a busy 4-CPU host (`rust` 611 s,
`x` 446 s, `selftest` 287 s, `b1` 105 s, the rest about 30 s). Logs go to `projects/llm/build/check_host/`
(change with `CHECK_HOST_OUT=<dir>`). The last line must be
`結果：全部通過` ("all passed") and the exit code 0; exit 1 means a step
failed, 2 a usage error. Without `system/` the `selftest` step, some `b1`
items and three rows of the `x` step (the stable CLI now needs `system/`
headers) are reported as skipped (not as failures); the last line is then
`結果：通過（1 項略過；2 項部分略過：b1 x）` with exit code 0, and a skipped
check checked nothing. On the current tree both compilers give
`結果：全部通過` (run in a copy of `projects/`; running from the main repository
root as shown was last checked before the upstream merge); the `x` step reports
`29 項，檢查通過 13227、失敗 0` (29 rows, 13227 passing checks).
Some sub-checks of the `formula` module (section 3) need things a host may
lack, such as `python3` 3.8 or later with numpy, a C++ compiler, or a clang
that can emit AArch64 assembly. On a host without one of them that sub-check is
skipped, the `x` step is reported as partly skipped, and the last line is
`結果：通過（1 項部分略過：x）` with exit code 0. That is expected and not a
failure, but the skipped sub-check checked nothing.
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
stable engine with its baselines, `b1` checks that every user calls only the
24 `ku*` functions the shim provides. The experimental tier has its own
versioned headers, its own tool `llm_x`, its own tests, and its own kernel
module **`ops_x`**: 20 kernels, one per `kuda/experimental/ops/x_<name>.cu`.
The simulator runs their C twins (the same `.cu` compiled as C); on the card
`ops_x.cubin` is loaded separately from `ops.cubin`. Eight kernels are
reference grade: correct and simple, not tuned. Four (`x_q4k_mv`, `x_q6k_mv`,
`x_attn_split`, `x_argmax`) are written for sm_120 as replacements of stable
kernels in the extended engine below. Three (`x_gemm_*_tile`) are tiled
versions of the reference GEMMs with the same bits, used by `llm_x` with
`LLMX_DEV_TILED=1`; two more (`x_ce_p1_tile`, `x_lse_fold`) fuse the first pass
of the chunked cross-entropy with `LLMX_DEV_FUSED_P1=1`. The last three (`x_xquant`, `x_q4k_gemm`, `x_q6k_gemm`)
multiply up to 128 prompt columns at once in the extended engine with
`LLM_EXT_X_GEMM=1` (off by default, also with `LLM_X5090=1`). The GPU bodies of
these twelve run on the host in a SIMT emulator (`kuda/experimental/emu/`), which compares them bit for
bit with a written-out reference and reports races and out-of-bounds accesses.

**The extended engine for `llm` and `llm_server`.** Building with
`LLM_ENGINE=ext` links both programs with the unmodified `llm.c` plus a launch
hook; the default, `LLM_ENGINE=stable`, is the build as before. The extended
engine samples with a faster function that returns the same tokens as the
stable one, bit for bit. `LLM_X5090=1` at run time also turns on the launch
profile and the first four kernels for the card; three of them round differently
from the stable kernels, within the bounds of the tests. The `x` step compares
the two engines through the self-test, token generation and the server. Its
order of trials on the card is step 6 of
[`README_5090.md`](../../projects/kuda/backends/cuda_driver_b1/README_5090.md).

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

**The Rust workspace** (`llm/experimental/rust/`, no external crates) holds two
crates. `fnet` evaluates `.fnet` models with AVX2 or AVX-512, one input at a
time or in batches, and matches the C evaluator bit for bit. `kuda-cuda` is the
Rust version of the Route B1 shim: the same 24 functions, plus a mode that
records launches and replays a repeated sequence as one CUDA graph. Its results
equal the C shim's on the executing mock driver; whether it is faster on the
card is to be measured. See
[`llm/experimental/rust/README.md`](../../projects/llm/experimental/rust/README.md).

**Modules by convention.** An experimental module is a directory
`llm/experimental/<name>/` with `include/`, `src/*.c`, `tests/test_*.c` and
optional tools `bin/<tool>.c`; it is found without editing any list.
`build.sh sim` builds each tool as `llm/build/x_sim/<tool>` (this is how
`fnetc` is built). Each test gets three environment variables: `X_MOD_BIN`
(the built tools), `X_MOD_SRC` (the tree's `llm/experimental`, read only) and
`X_TEST_CC` (the C compiler). The summary of the `x` step has one row per test
(on the current tree 24 rows, among them `test_ceql` with 85 checks and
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
   inside `projects/`. The only file that can conflict there is
   `llm/libs/engine/src/llm.c`: take upstream's version and put the
   `LLM_HOST_UNIFIED_PTR` split back.
2. Run the gate on the merged tree and find the cause of each red step before
   changing anything: what upstream changed, and which fork file has to follow.
   Fix fork files only, never upstream ones, and never make a step green by
   rewriting a baseline or a lock.
3. Then regenerate the generated files with their tools: classify new stable
   kernel files in `kuda/scripts/kernels.manifest` **and** in the fallback
   list inside `kuda/scripts/build_cubins_sm120.sh` (`b1` item [7] compares
   both); record new stable API items with `api_lock.sh --update`; compare a
   changed self-test result against a pristine upstream tree with
   `selftest_sim.sh --tree <dir>` and, once the cause is shown to be upstream,
   record it in the two baselines (`selftest_sim.sh --update`, and with
   `--image-fill --baseline llm/scripts/host/selftest_sim.fill.baseline`).
4. Run the gate again with gcc and clang until both end with `結果：全部通過`,
   update the numbers in the documents, commit in `projects/`, then finish the
   main repository's merge by pointing the `projects` submodule at that commit
   (`git add projects`, `git commit`).

The merge of upstream `f79e78c` (126 upstream commits under `kuda/` and
`llm/`) is the worked example in section 6 of
[`llm/scripts/README.md`](../../projects/llm/scripts/README.md). It needed: three
new shim functions (`kuCtxSynchronize`, `kuFuncGetAttribute`,
`kuOccupancyMaxActiveBlocksPerMultiprocessor`); the new source
`llm/libs/gguf/src/iquant.c` in the host build list, and the board probe
`ops/fence.cu` kept out of the simulator build; 28 new kernel files
classified; an sm_87 device model in the simulator glue, because the core now
unwraps fatbin containers itself; the self-test switched to descriptor mode,
because the shipped `ops.cubin` contains 8 kernels the simulator cannot run
(in fill mode those 8 are left out of the module, so the simulator does not
check them); and 84 new lines in the API locks. Three upstream behaviours the
gate could not see were found by reading the diff and are now checked: the
engine treats error 719 as advisory, a fallback of `rms_add` overwrites the
residual (so `rms_add.cu` is a required kernel for sm_120), and `ops_all.cu`
now guards some includes with preprocessor conditionals. None of this was run
on an RTX 5090.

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
