# CephLink

输入头颅侧位片和病人的主诉（如"下巴太长"），判断是**下巴局部问题**还是**颌骨问题**；把握不够就交给医生。
整个 agent 不用大模型，全部能在命令行里跑。

![框架](docs/figures/framework.png)

## 核心思路

1. **把医生读片的固定动作做成算子。** 每个算子有成本，只往病例里加证据，不覆盖旧证据。

   | 算子 | 成本 | 作用 |
   |---|---|---|
   | `zoom` | 1 | 局部放大，重新定这个点 |
   | `restart` | 1 | 按其余点的解剖关系猜位置，再从那里放大，纠正粗检测的大错 |
   | `doctor` | 首次 3，之后 1 | 请医生定这个点 |
   | `search` | 0 | 在已有证据的所有组合里，找能下结论且余量最大的 |
   | `stop` | 0 | 交给医生 |

2. **够安全才下结论。** 每个测量值带误差界 `v ± Q·U`，整个区间在阈值一侧才提交。
3. **保证对任何调用顺序都成立。** Q 按"所有可能走到的错误状态里最坏的那个"标定，所以换规则、换学到的策略、换大模型，都有 P(提交且错) ≤ α。前提是新病例和标定病例来自同一分布。
4. **换机器时在线修正 Q**（站点记忆）：`Q ← Q + η(err − α)`。

细节见 [docs/operators.md](docs/operators.md)，结果见 [docs/results.md](docs/results.md)，一页报告见 [docs/report_2026-12-14.pdf](docs/report_2026-12-14.pdf)。

## 目录

```
agent/
├── README.md
├── cephlink/               代码
│   ├── cli.py              命令行入口，所有命令在这里登记
│   ├── config.py           数据和输出放在哪
│   ├── core/               核心：点位 → 测量 → 主诉 → 带误差界的结论（只用 numpy）
│   │   ├── measures.py     测量和常模
│   │   ├── concerns.py     主诉 → 假设 → 用哪些测量
│   │   ├── bounds.py       误差界
│   │   ├── consult.py      问诊流程和规则控制器
│   │   ├── harness.py      版本管理：输入变了，哪些结论要重算
│   │   └── lateral.py      把上面这套切换到 2D 侧位片
│   ├── data/               数据预处理
│   ├── tools/              图像工具：粗检测、放大、形状模型、重启
│   ├── agent/              规则 agent 的评测
│   ├── certificate/        证书：标定 Q、站点记忆
│   ├── operators/          算子、学习调用顺序、单病例追踪、强化学习
│   ├── sim/  demo/         模拟实验和演示，不需要数据
│   └── ct/                 3D CT（PDDCA），独立的一条线
├── definitions/ programs/  CT 点位的文字定义和程序
├── docs/                   算子定义、结果、报告
└── tests/
```

## 安装

需要 Python ≥ 3.8。

```bash
git clone https://github.com/jkl-66/agent.git
cd agent
pip install -e ".[ops,tools,dev]"    # 训练要用 GPU 的话，先按 pytorch.org 装好对应 CUDA 的 torch
pytest -q                            # 检查安装
```

只跑演示时 `pip install -e .` 就够；跑 CT 再加 `pip install -e ".[ct]"`。

## 先试一下（不需要数据）

```bash
cephlink --help            # 所有命令
cephlink demo consult      # 一次完整问诊：主诉 → 测量 → 调工具 → 方案 → 改输入后重算
cephlink demo preference   # 用二选一问出病人想要的效果
cephlink ops list          # 有哪些算子
cephlink sim policies --n 40 --n-cal 60    # 模拟病例上比较几种策略，约 1 分钟
```

## 在真实数据上跑

数据用 [Aariz](https://doi.org/10.1038/s41597-025-05542-3)，自己下载，文件夹里应有 `train/ valid/ test/` 和 `cephalogram_machine_mappings.csv`。

先指定两个文件夹（不设就用仓库下的 `data/aariz` 和 `outputs`）：

```bash
export CEPHLINK_DATA=/大硬盘/aariz_prep     # 预处理数据、权重、工具输出
export CEPHLINK_OUT=/大硬盘/outputs         # 实验结果
```

Windows PowerShell 写成 `$env:CEPHLINK_DATA = "D:\aariz_prep"`。

**随时运行 `cephlink status`，它会列出哪些步骤做完了、下一条该敲什么。**

### A. 同分布实验（按顺序）

| 步骤 | 命令 | 产出 |
|---|---|---|
| 1 预处理 | `cephlink data prep --raw <Aariz 文件夹>` | `img02/`、`meta.json` |
| 2 粗检测（GPU） | `cephlink tools train --set all --model coarse` | `all/coarse*` |
| 3 放大（GPU） | `cephlink tools train --set all --model zoom` | `all/zoom*` |
| 4 形状模型 | `cephlink tools shape --set all` | `all/shape.json` |
| 5 重启（GPU） | `cephlink tools restart --set all` | `all/zoom_shape.json` |
| 6 标定证书 | `cephlink cert decision --setting same` | `cert_decision_same_all.json` |
| 7 学顺序并比较 | `cephlink ops train --setting same` | `op_policy_same*` |

第 6 步几分钟；第 7 步在 16 核服务器上用 6 个进程约 1 小时，先加 `--limit 24` 可以快速试通（不会覆盖正式结果）。

### B. 新机器实验

把 A 的 2–5 步换成 `--set art`（只用 ART Plus 训练），然后：

```bash
cephlink ops train --setting shift    # 固定 Q
cephlink ops online                   # 加站点记忆
```

### C. 看单个病例

```bash
cephlink ops case --id <图像编号> --complaint chin_long --draw
```

逐步打印调了哪个算子、花了多少、余量多大；`--draw` 会画在片子上。主诉可选 `chin_long`、`chin_short`、`underbite`。

### D. 其他实验（可选）

```bash
cephlink agent eval --setting same    # 规则 agent 和消融
cephlink cert oracle                  # 任何控制器的上限
cephlink cert ablate                  # 哪个工具影响证书
cephlink cert path                    # 只针对一个控制器的更紧证书
cephlink cert shape                   # 学误差界的形状
cephlink cert decision --setting shift --tools auto --cal A   # cert online 要先跑这条
cephlink cert decision --setting shift --tools auto --cal B   # 和这条
cephlink cert online
cephlink ops rl                       # 强化学习版，约 80 分钟，要先跑完 ops train
cephlink ops rl-diagnose
```

每条命令加 `--help` 能看到做法、参数和产出文件。

## 想改东西，改哪里

| 想做什么 | 改哪个文件 |
|---|---|
| 换常模、加测量 | `cephlink/core/measures.py`；2D 侧位片的在 `core/lateral.py` |
| 加主诉或假设 | `cephlink/core/concerns.py`；2D 的在 `core/lateral.py` |
| 改算子成本、加算子 | `cephlink/operators/policy.py`，候选来源在 `certificate/decision.py` |
| 换检测网络 | `cephlink/tools/nets.py` 和 `detector.py` |
| 加一条命令 | 写一个有 `add_args(ap)` 和 `main(a)` 的文件，在 `cli.py` 的 `GROUPS` 里加一行 |

加新算子要满足：只加证据不覆盖；同一病例上输出固定，与调用顺序无关；只通过 `search` 提交。然后**重跑 `cert decision` 标定 Q**，否则保证不成立。

## 常见问题

- **`missing file: ...`**：前面有步骤没跑，运行 `cephlink status`。
- **`this step needs the package ...`**：按提示安装。
- **CPU 占满或内存不够**：把 `--procs` 调小。Windows 上只能单进程，会慢很多，大实验建议用 Linux。
- **指定显卡**：`CUDA_VISIBLE_DEVICES=1 cephlink tools train ...`

## 注意

- 数据、权重、结果都不进仓库（见 `.gitignore`）。
- 常模是占位值，医生确认前不能用于临床。
- 新机器上学到的顺序错误率 9.28%，超过 5%，还没解决。其他不足见 [docs/results.md](docs/results.md)。
