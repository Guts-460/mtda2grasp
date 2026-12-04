# MT-GRASP 推理

推理从解折叠态和折叠态各启动一轮周期性采样。每步由 CVAE 和 cmapping 沿不同方向生成候选骨架，经 PDBFixer 补全原子，再由 OpenMM 进行隐式溶剂能量最小化。成功优化的候选参与后续路径选择，并写入同一条全原子轨迹。

## 运行

激活 `mt-grasp` 后，从 `grasp/inference/` 运行：

```bash
conda activate mt-grasp
bash run.sh 1AKI 7.0 --check-inputs
bash run.sh 1AKI 7.0
```

也可直接运行 `python scripts/inference.py --pdb-code 1AKI --pH 7.0`。默认 PDB code 为 `1AKI`，默认 pH 为 `7.0`。相对输入路径以 `grasp/inference/` 为基准。默认参数为 `models/checkpoints/` 下的 `grasp_cvae.pth`、`grasp_cvae_scaler.pkl` 和 `grasp_cmapping.pth`。环境安装见 [项目 README](../README.md)。

如果本地副本缺少默认权重，在 gu27 上可从与 `grasp/` 同级的
`lysozyme-final/trained_sam/ai-sam-dataset/models/checkpoints/` 恢复同一套三个文件，随后运行 `bash run.sh 1AKI 7.0 --check-inputs`。OpenMM 优化依次尝试建立 CUDA、OpenCL 和 CPU 上下文。

## 配置与构象数

唯一的运行配置是 `models/configs/inference.json`，包含模型架构、输入路径、初始和目标集体变量，以及采样参数。若需使用自定义配置，可传 `--config /path/to/config.json`。

| 设置 | 含义 |
|---|---|
| `Replic_NUM = 8` | 每步尝试 8 个方向，每个方向生成一个待优化副本 |
| `Tot_step_u2f = 150` | 从解折叠态出发、以折叠态为初始目标的周期性采样，共 150 步 |
| `Tot_step_f2u = 150` | 从折叠态出发、以解折叠态为初始目标的周期性采样，共 150 步 |
| `--pH 7.0` | OpenMM 优化前 PDBFixer 补氢使用的 pH |

默认共尝试 `8 × (150 + 150) = 2400` 个构象。优化失败的构象直接跳过。若某步全部方向失败，保留上一个有效构象并继续下一步。与输出拓扑的原子数、类型或顺序不一致的构象也会跳过，以保持 XTC 可用。

`template_pdb` 支持 `{pdbcode}` 路径占位符，并与 `condition_seq` 中的目标序列匹配。默认初始结构、参考结构、集体变量和起始势能沿用原 1AKI 示例。换用其他起始结构或需要在指定 pH 下使用重新计算的初始值时，同步修改 `ori_folded`、`ori_unfolded`、`ref_pdb`、`ori_*_cvs`、`target_cvs_*` 和 `ori_*_energy`。集体变量顺序为 `[√SASA, Rg]`，均以 Å 为单位。旧推理使用 FreeSASA 和 AMBER14/GBn2。新训练 checkpoint 的接入方式见 [训练 README](../train/README.md)。

## 输出

pH 目录采用简写，例如输入 `7.0` 会写入 `7/`。

```text
grasp/outputs/inference/{pH}/
├── {pdbcode}.xtc
└── {pdbcode}/
    ├── topol.pdb
    ├── frames.csv
    ├── edr.csv
    └── json/
```

`topol.pdb` 来自首个成功写入的全原子构象，原子顺序与每帧一致。每个 PDB code 保有自己的拓扑文件，因此同一 pH 下可以保存多个蛋白质的结果。`frames.csv` 把从 0 开始的 XTC 帧号映射到采样轮次、步和方向。`edr.csv` 保存结构与能量指标，`json/` 保存候选和路径选择记录。PDB 形式的候选和最小化中间文件只在运行时重用，结束后自动清理。没有成功构象时不会发布轨迹。已有该 PDB code 和 pH 的结果时，程序会提示并退出。

读取示例：

```python
import mdtraj as md

traj = md.load("outputs/inference/7/1AKI.xtc",
               top="outputs/inference/7/1AKI/topol.pdb")
```

以上 Python 路径以 `grasp/` 为基准。
