# 附录：Linux 主机上的 KUDA——离线检查与实验层

> 语言: [English](kuda-host-experimental.md) | **中文**
>
> 目标：了解 `projects/` 这个分支（fork）在普通 Linux PC 上围绕 KUDA 与
> llm 引擎加了什么：RTX 5090 路线（路线 B1）以及它测试到什么程度、一条命令
> 跑完的离线检查 `check_host.sh`、让新训练算法、核心（kernel）与自足模块放在
> 稳定代码旁边的实验层，以及合并上游之后要做的事。本页只是总览，细节在文末链接的
> `projects/` 文档里。
>
> 请先读 [28 KUDA](28-kuda.zh.md) 了解 `ku*` API 本身。
> 术语汇总见[术语表](99-glossary.zh.md)。

**KUDA**（`projects/kuda`）是自研的库 **libkuda**：一层 CUDA driver API 形态的
计算层，`ku*` 函数仿照 NVIDIA 的 `cu*` driver API，并内置 CPU 模拟器，没有 GPU
也能运行（见 [`kuda/README.md`](../../projects/kuda/README.md) 与
[28 KUDA](28-kuda.zh.md)）。**llm 引擎**（`projects/llm`）是 GGUF 推理栈
（命令行 `llm`、HTTP 服务 `llm_server`），全部计算都经 KUDA 发出（见
[`llm/README.md`](../../projects/llm/README.md)）。分支新增的都是主机端的部分；
它唯一改动的上游文件是 `llm/libs/engine/src/llm.c`：把主机构建开关 `LLM_HOST` 拆成“在 POSIX 主机上构建”
与 `LLM_HOST_UNIFIED_PTR`（“设备指针就是主机指针”，只用于模拟器），这样 `-DLLM_HOST -DLLM_REAL_CUDA` 能为独立显卡构建。
分支以前在这个文件里带着的两处上游修正，从 `f79e78c` 起已经在上游里。细节见 `README_5090.md`。

本页的所有内容只在一台没有 GPU 的 x86-64 Linux 主机上检查过（gcc 13、clang 18、Rust 1.97、带 numpy 的 Python 3.13）。
程序在那里只对假驱动运行过；核心用 NVIDIA 的 `nvcc` 13.5.79 编译过，但没有执行过。
**没有任何东西在 GPU 上运行过，也没有在 RTX 5090 上验证过。**

---

## 1. RTX 5090 路线（路线 B1）

在装了 NVIDIA 官方驱动的 Linux PC 上，同一套 libkuda API **在链接时**由真正的
CUDA driver API 实现：构建时用 `kuda/backends/cuda_driver_b1/`（`kuda_cuda.c` +
`cuda_bridge.c`）取代 libkuda，再链接官方的 `libcuda`。不经过 EwokOS，也不需要
自己写显卡驱动。转接层实现了 `llm`、`llm_server` 与实验层用到的 24 个 `ku*`
函数（`kuda.h` 声明了 60 个；合并上游 `f79e78c` 之前是 46 个里的 21 个）；调用其他 `ku*` 函数会在链接时报错，
而不是悄悄出错。有一处刻意的不同：官方驱动的 `CUDA_ERROR_LAUNCH_FAILED`（719）被改成 `KUDA_ERROR_UNKNOWN` 返回，
因为引擎的 `CHECK()` 把 719 当成 Orin 上的假超时，会带着已失效的 context 继续跑。RTX 5090 出错时报的是不是 719，
没有在 RTX 5090 上验证。

| 步骤 | 命令（在 `projects/` 下执行） | 产物 |
|---|---|---|
| 为 sm_120 编译核心 | `sh kuda/scripts/build_cubins_sm120.sh` | `kuda/cubin/sm_120/ops.cubin`，实验模块 `llm/build/cubin_sm_120/ops_x.cubin` |
| 构建稳定版程序 | `sh llm/scripts/build_linux_5090.sh` | `llm/build/linux_5090/{llm,llm_server}` |

**现状：** 代码已写完，在主机上只对**假驱动**
（`kuda/backends/cuda_driver_b1/tests/mock_cuda/`）运行过。用 NVIDIA 的 `nvcc` 13.5.79，
56 个稳定核心文件与 20 个实验核心文件都能编成 sm_120，转接层对真的 `cuda.h` 编译没有警告；
树里不放 sm_120 的 cubin，也还没有在显卡上运行过。sm_120 没有原生的 4 位矩阵指令：Q4_K 核心用的那一条
由 `ptxas` 改成子程序模拟，所以会比按 Orin 推算的慢。构建时设 `KUDA_CUDA_IMPL=rust` 改用 Rust 版转接层，
它可以把一个 token 的发射合并成少数几次 CUDA graph 发射（可选；见第 3 节）。上机顺序、退出码与第一次上机的检查清单见
[`README_5090.md`](../../projects/kuda/backends/cuda_driver_b1/README_5090.md)。

## 2. 离线检查：`check_host.sh`

`llm/scripts/check_host.sh` 一次跑完全部离线检查，不需要 GPU，也不需要
CUDA Toolkit。它依序执行七个步骤：

| 步骤 | 检查什么 | 脚本 |
|---|---|---|
| `b1` | 路线 B1 转接层对假驱动的自检（有 `system/` 时 61 项，没有时 55 项） | `kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh` |
| `selftest` | 稳定版引擎在 CPU 模拟器上的 `llm --selftest`，跑两次，分别与两份基准比对：描述表模式（模拟器自己的核心表，`LLM_SIM_OPS=1`；1582 项）与补齐模式（读提交的 `kuda/cubin` 映像；1551 项） | `llm/scripts/host/selftest_sim.sh` |
| `simimg` | 让模拟器能载入 cubin/fatbin 核心映像的主机端载入层 | `kuda/backends/sim_host/tests/run.sh` |
| `api` | API 锁：稳定头文件 `kuda.h`、`kuda_sim.h`、`llm.h`、`gguf.h`、`tok.h` 只能新增 | `llm/scripts/host/api_lock.sh` |
| `x` | 实验层的全部测试 | `llm/experimental/tests/run.sh` |
| `abi` | 实验核心的参数布局（clang 生成的 PTX 对照模拟器的描述表） | `kuda/experimental/ops/tests/abi_check.sh` |
| `rust` | Rust 工作区：`formula` 模块的 SIMD 运行时对照 C 版，Rust 版转接层在会执行核心的假驱动上对照 C 版（没有 cargo 时略过） | `llm/experimental/rust/tests/run.sh` |

在**主仓库根目录**执行。脚本自己找到所在的树；主仓库的 `system/` 目录默认在
`projects/` 旁边找（在别处时设 `EWOKOS_SYS=<主仓库>/system`）：

```sh
sh projects/llm/scripts/check_host.sh
sh projects/llm/scripts/check_host.sh --cc clang
```

合并上游 `f79e78c` 之后，`selftest` 要把上游完整的自我测试跑两次，所以完整跑一次要十几分钟以上：在一台很忙的 4 核主机上，用 gcc 跑一次目前的树是 1477 秒
（`rust` 611 秒、`x` 446 秒、`selftest` 287 秒、`b1` 105 秒，其余约 30 秒）。日志在 `projects/llm/build/check_host/`
（用 `CHECK_HOST_OUT=<目录>` 改）。最后一行必须是 `結果：全部通過`、退出码 0；
退出码 1 表示有步骤失败，2 表示用法错误。没有 `system/` 目录时，`selftest`
步骤、`b1` 的部分小项和 `x` 的三行（稳定版 CLI 现在需要 `system/` 的头文件）列为“略过”（不算失败）；这时最后一行是
`結果：通過（1 項略過；2 項部分略過：b1 x）`、退出码 0，而略过的检查等于没有检查。
在当前的树上，两种编译器都是 `結果：全部通過`（在 `projects/` 的副本里跑的；按上面那样从主仓库根目录执行，最后一次检查是在合并上游之前）；
`x` 步骤报告 `29 項，檢查通過 13227、失敗 0`（29 行、13227 项检查通过）。
`formula` 模块（第 3 节）有些小项需要主机上不一定有的东西，例如 3.8 以上带 numpy 的
`python3`、C++ 编译器、能生成 AArch64 汇编的 clang。主机缺少其中一样时，那个小项被略过，
`x` 步骤列为部分略过，最后一行是 `結果：通過（1 項部分略過：x）`、退出码 0。这是预期的，
不是失败，但略过的小项等于没有检查。选项（`--only`、`--skip`、`--list` 等）、状态与最后一行的各种形式见
[`llm/scripts/README.md`](../../projects/llm/scripts/README.md)。

每次向 `projects/` 提交之前，用 gcc 和 clang 各跑一次。

## 3. 实验层

规则是**只新增**：新算法与新核心以新文件的形式放在分支自有的目录
（`llm/experimental/`、`kuda/experimental/`），与稳定代码并列，绝不修改它。
稳定头文件、稳定核心映像 `ops.cubin`、现有程序与上游的文件保持原样；稳定版的
构建不编译任何实验文件。离线检查机械地守住这一点：`api` 锁住头文件，`selftest`
把稳定引擎与基准比对，`b1` 检查所有使用方只调用转接层提供的 24 个 `ku*` 函数。
实验层有自己带版本号的头文件、自己的工具 `llm_x`、自己的测试，以及自己的核心
模块 **`ops_x`**：20 个核心，每个是一个 `kuda/experimental/ops/x_<名称>.cu`。
模拟器执行它们的 C 对应版本（同一份 `.cu` 当作 C 编译）；在显卡上 `ops_x.cubin` 与 `ops.cubin` 分开载入。其中 8 个是
参考级的：正确、简单、没有调优。4 个（`x_q4k_mv`、`x_q6k_mv`、`x_attn_split`、`x_argmax`）是为 sm_120 写的，
在下面的扩展引擎里替换稳定核心。3 个（`x_gemm_*_tile`）是参考 GEMM 的分块版，结果逐位相同，`llm_x` 在 `LLMX_DEV_TILED=1` 时使用；
另有 2 个（`x_ce_p1_tile`、`x_lse_fold`）在 `LLMX_DEV_FUSED_P1=1` 时把分块交叉熵的第一遍合成一次发射。
最后 3 个（`x_xquant`、`x_q4k_gemm`、`x_q6k_gemm`）一次乘最多 128 列提示词，扩展引擎在 `LLM_EXT_X_GEMM=1` 时使用
（默认关，`LLM_X5090=1` 也不会打开）。这 12 个核心的 GPU 本体在主机上由 SIMT 模拟器（`kuda/experimental/emu/`）执行，
和照文档顺序写的参考实现逐位比较，并报告数据竞争与越界访问。

**给 `llm` 与 `llm_server` 的扩展引擎。** 构建时设 `LLM_ENGINE=ext`，两个程序就链接未修改的 `llm.c` 加上一层发射挂钩；
默认的 `LLM_ENGINE=stable` 和以前的构建完全相同。扩展引擎用更快的函数取样，返回的 token 和稳定版逐位相同。
运行时再设 `LLM_X5090=1`，会打开给这张卡的发射配置和上面替换稳定核心的那 4 个；其中 3 个的舍入和稳定核心不同，差距在测试的界限之内。
`x` 步骤用自我测试、token 生成与服务器比较这两个引擎。在卡上的试验顺序见
[`README_5090.md`](../../projects/kuda/backends/cuda_driver_b1/README_5090.md) 的步骤 6。

三个算法（代码在 `llm/experimental/speed/`）：

- **RMSNorm 权重折叠。** 线性层读取 RMSNorm 的输出时，可以把 norm 的权重 g
  乘进该层（W[r][j] *= g[j]）并把 g 设为 1.0，模型在数学上不变。`llm_x fold`
  按这个方法改写 F32 的 GGUF 文件（llama、mistral、qwen2、qwen3、phi3；gemma
  系列一律拒绝）。测试断言：每个折叠后的权重逐位等于正确舍入的 f32 乘积
  W[r][j]·g[j]，折叠后的 norm 权重是 1.0，文件的其他字节都不变；折叠后模型的
  logits 与原模型的差，经引擎的 double 参考不超过 1e-6，经模拟设备不超过 1e-5
  （都以 max|Δz|/max|z| 计）。在这个引擎里折叠后 norm 核心照样执行，
  所以不预期解码变快；也没有测过速度。
- **分块交叉熵（在线 log-sum-exp）。** 损失和它的梯度沿词表一块一块计算；
  log-sum-exp 随每一块到来累加，所以完整的 N×V logits 矩阵从不存在。设备上唯一的
  logits 缓冲区是 N·min(C,V) 个 float，而不是 N·V。测试里，double 精度下分块结果
  与不分块结果的差在 1e-13 以内。
- **Top-K 加尾桶的 KL 蒸馏损失。** 老师每个位置给出 K 个 token 的 logits 和整行的
  对数归一化常数；其余 token 合成一个尾桶。损失是老师和学生都粗化成这 K+1 个结果
  之后的精确 KL 散度。它是全词表 KL 的**下界**，只有两个分布在尾桶内部的形状相同时
  才相等；它不是全词表 KL。

三个算法的所有结果都来自 CPU 模拟器；设备路径是 f32。显卡上的速度、显存与每秒
token 数，在项目文档里仍标为“待 RTX 5090 實測”（待在 RTX 5090 上实测）。

两个**自足模块**既不用引擎也不用设备；它们的库是纯 C（C 标准库，`ceql` 另外用 libm），
只在 CPU 上运行：

- **`formula`**（`llm/experimental/formula/`）：无分支分段稀疏公式网络（oblivious
  piecewise sparse formula network）。输入 x[0..n-1]、输出 o = 0..K-1 的模型是 M 个子表的和。
  子表 m 有 D_m 个一定都会计算的超平面闸，它们的符号位组成桶的编号；2^D_m 个桶中的每一个
  都是稀疏支撑集 S_m 上的仿射函数：

  ```
  f_o(x) = Σ_m ( b[m][k_m(x)][o] + Σ_{j∈S_m} w[m][k_m(x)][o][j] · x[j] )
  k_m(x) = Σ_{d<D_m} 2^d · 1[ <a[m][d], x> + c[m][d] > 0 ]
  ```

  模块包括 API `fnet.h`（模型、`.fnet` 文本格式、运算顺序固定的 float 求值器、double
  参考，以及生成无分支 C 头文件的生成器）、工具 `fnetc`（`check`、`emit`、`eval`、`gen`、
  `bench`），以及 Python 桥接 `formula/py/fnetpy.py`（Python 3.8 以上，只用标准库；numpy
  可选）。桥接从 Python 数据写出、读入、检查并求值 `.fnet` 模型，它的自我测试与 `fnetc`
  逐位比对结果。
- **`ceql`**（`llm/experimental/ceql/`）：方程学习器经复平面正则化的 CEQL 基底。令
  u = w·x + b、δ ≥ 0：

  ```
  phi_inv(u; δ) = Re( 1 / (u + iδ) ) = u / (u² + δ²)
  phi_log(u; δ) = log | u + iδ |     = ½ · log(u² + δ²)
  ```

  只有基底：数值、精确的导数、神经元的前向与反向，各有 f64 与 f32。

两者都是照上面的公式写的参考实现，不是原始研究的代码。不包括：训练器、CEQL 基底外围的
树状执行器与多起点搜索、训练好的模型，以及把现有模型文件转成 `.fnet` 的转换器（桥接只读
Python 数据和它自己约定的 npz 布局）。其他机器上的测量都没有在这里重现。没有任何东西在
GPU 或 AArch64 硬件上运行过；生成的 C 代码的 AArch64 检查只读 clang 生成的汇编。
在 `projects/` 下的一次简短运行：

```sh
sh llm/experimental/build.sh sim
mkdir -p llm/build/fnet_demo
llm/build/x_sim/fnetc gen --inputs 4 --outputs 2 --tables 2 --gates 2 --support 2 --seed 7 -o llm/build/fnet_demo/small.fnet
llm/build/x_sim/fnetc check llm/build/fnet_demo/small.fnet
python3 -B llm/experimental/formula/py/fnetpy.py check llm/build/fnet_demo/small.fnet
```

两次检查都印出
`格式正確：inputs 4、outputs 2、tables 2、係數 68 個、depth 2 到 2、support 最多 2 個`
（“格式正确：……”）。`-B` 让 Python 字节码不进源码树。

**Rust 工作区**（`llm/experimental/rust/`，不依赖外部 crate）有两个 crate。`fnet` 用 AVX2 或 AVX-512 求值 `.fnet` 模型，
可以一次一个输入或成批，和 C 求值器逐位相同。`kuda-cuda` 是路线 B1 转接层的 Rust 版：同样的 24 个函数，另有一个模式把发射记录下来，
重复的序列以一个 CUDA graph 重播。它在会执行核心的假驱动上和 C 版结果相同；在显卡上是否更快有待实测。见
[`llm/experimental/rust/README.md`](../../projects/llm/experimental/rust/README.md)。

**按惯例找到的模块。** 实验模块是一个目录 `llm/experimental/<名称>/`，里面有 `include/`、
`src/*.c`、`tests/test_*.c`，以及可有可无的工具 `bin/<工具>.c`；不用改任何清单就会被找到。
`build.sh sim` 把每个工具建成 `llm/build/x_sim/<工具>`（`fnetc` 就是这样建出来的）。每个测试
拿到三个环境变量：`X_MOD_BIN`（建好的工具）、`X_MOD_SRC`（这棵树的 `llm/experimental`，只读）
和 `X_TEST_CC`（C 编译器）。`x` 步骤的总表每个测试一行（当前的树上 24 行，其中 `test_ceql`
85 项检查、`test_formula` 346 项）。另外还可能出现三种行：没建好的工具是失败的 `tool:<名称>`；
有源码或工具却没有测试的模块是略过的 `mod:<名称>`；测试因为主机缺少条件而略过小项时，是略过的
`test_<名称>_skips`。略过的那些行印在这一行下面，最多 10 行。有一行略过时结果是
`結果：通過（1 項略過）`，不是 `全部通過`。例如没有 `python3` 时，`test_formula` 通过
340 项，并多出一行 `test_formula_skips`。

**贡献者从哪里开始：** 先读
[`llm/experimental/README.md`](../../projects/llm/experimental/README.md)
（两个模块见第 4.5 与 4.6 节；第 6 节是把模块加成目录 `llm/experimental/<名称>/` 的检查清单）和
[`DESIGN.md`](../../projects/llm/experimental/DESIGN.md) 里的规则 C1–C7。
要加新核心时照 [`kuda/experimental/README.md`](../../projects/kuda/experimental/README.md)
做，并运行 `sh kuda/experimental/ops/tests/abi_check.sh`。最后跑离线检查。

## 4. 合并上游之后

分支会定期合并上游 `ewokos.projects`。简要步骤：

1. 先开始主仓库的合并（上游分支 `master`），让 `system/` 变成合并后的内容；唯一的
   冲突是子模块指针 `projects`，先不解决。然后在 `projects/` 里合并上游 `main`。
   那里唯一可能冲突的是 `llm/libs/engine/src/llm.c`：取上游的版本，再把 `LLM_HOST_UNIFIED_PTR` 的拆分放回去。
2. 在合并后的树上跑离线检查，改动之前先查清每个变红步骤的原因：上游改了什么，分支的哪个文件要跟着改。
   只改分支自己的文件，不改上游的文件，也不靠改写基准或锁定文件让它变绿。
3. 然后用工具重新产生生成的文件：新的稳定核心文件要在 `kuda/scripts/kernels.manifest` **以及**
   `kuda/scripts/build_cubins_sm120.sh` 里的备用清单中分类（`b1` 的第 [7] 项比对两者）；新的稳定 API 项用
   `api_lock.sh --update` 记录；自我测试结果变了，先用 `selftest_sim.sh --tree <目录>` 在干净的上游树上对照，
   确认原因在上游之后，记进两份基准（`selftest_sim.sh --update`，以及加上
   `--image-fill --baseline llm/scripts/host/selftest_sim.fill.baseline`）。
4. 用 gcc 和 clang 再跑，直到两次都是 `結果：全部通過`；更新文档里的数字，在 `projects/` 里提交，
   再回到主仓库，把 `projects` 子模块指向这个提交，完成合并（`git add projects`、`git commit`）。

合并上游 `f79e78c`（`kuda/` 与 `llm/` 下 126 个上游提交）是
[`llm/scripts/README.md`](../../projects/llm/scripts/README.md) 第 6 节的范例。这次需要：转接层新增三个函数
（`kuCtxSynchronize`、`kuFuncGetAttribute`、`kuOccupancyMaxActiveBlocksPerMultiprocessor`）；主机构建清单加上新的
`llm/libs/gguf/src/iquant.c`，并把板上用的探针 `ops/fence.cu` 排除在模拟器构建之外；给 28 个新核心文件分类；
模拟器接合层加上 sm_87 的设备模型，因为核心现在自己拆开 fatbin 容器；自我测试改成描述表模式，因为提交的
`ops.cubin` 里有 8 个模拟器跑不了的核心（补齐模式把这 8 个从模块里拿掉，所以模拟器没有检查到它们）；API 锁新增 84 行。
另有三处上游行为是离线检查看不到、读 diff 才找到的，现在都有检查：引擎把错误 719 当成提醒继续跑；`rms_add`
的一条退路会覆盖残差（所以 `rms_add.cu` 是 sm_120 的必备核心）；`ops_all.cu` 开始用条件编译包住部分 include。
这些都没有在 RTX 5090 上运行过。

## 5. 细节在哪里

| 文档 | 用途 |
|---|---|
| [`CLAUDE.md`](../../projects/CLAUDE.md) | 给下一位维护者的简介：归属划分、规则、每次提交前的检查 |
| [`llm/experimental/README.md`](../../projects/llm/experimental/README.md) | 实验层入口：构建、测试、三个算法、`formula` 与 `ceql` 两个模块、新增算法或模块、限制、RTX 5090 结果表 |
| [`llm/experimental/DESIGN.md`](../../projects/llm/experimental/DESIGN.md) | 设计约定：规则 C1–C7，以及代码与工具输出引用的“DESIGN x.y”各节 |
| [`kuda/experimental/README.md`](../../projects/kuda/experimental/README.md) | 实验核心（`ops_x`）的规则与新增核心的步骤 |
| [`kuda/backends/README.md`](../../projects/kuda/backends/README.md) | 两个主机后端：`cuda_driver_b1` 与 `sim_host` |
| [`kuda/backends/cuda_driver_b1/README_5090.md`](../../projects/kuda/backends/cuda_driver_b1/README_5090.md) | RTX 5090 上机指南 |
| [`llm/scripts/README.md`](../../projects/llm/scripts/README.md) | 主机脚本、离线检查的细节、合并上游之后的流程 |

项目文档用繁体中文写成。

---

回到 [28 KUDA](28-kuda.zh.md)；不认识的缩写请查[术语表](99-glossary.zh.md)。
