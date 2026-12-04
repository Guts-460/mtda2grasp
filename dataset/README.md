# GRASP 离散结构数据集

每个批次以一条野生型蛋白质为起点，为同长度的野生型或替换突变体生成离散构象。目录交付时不包含实际蛋白质、轨迹或运行结果。

```text
dataset/
├── README.md
├── anal/
│   ├── anal.ipynb
│   ├── README.md
│   └── figures/
├── scripts/
│   ├── build_ensembles.py
│   ├── configs/ensemble.json
│   ├── mutation_library/mutations.txt
│   └── raw_pdbs/
└── outputs/
    └── {pdbcode}/
        ├── traj.xtc
        └── topol.pdb
```

## 准备输入

- 在 `scripts/raw_pdbs/` 放入野生型和每个目标各自的天然态晶体结构，命名为 `{pdbcode}.pdb`。每个 PDB 须为一个模型、一条连续蛋白链，无金属、配体和水。先处理替代构象，只保留标准氨基酸，并保证每个残基具有 N、CA、C、O。支持补全缺失侧链和氢；缺失残基、插入以及删除需要在准备阶段解决。
- 在 `scripts/mutation_library/mutations.txt` 写入目标代码及其完整大写单字母序列，每行一条，无表头。支持空白分隔和旧流程的逗号分隔。代码与晶体文件名大小写一致。需要输出野生型轨迹时，也把野生型加入该文件。
- 在 `scripts/configs/ensemble.json` 填写 `wild_type`。两个输入路径相对于 `scripts/`。可为不同野生型建立不同的配置文件。目标序列必须按野生型逐位对应，且与自己的晶体一致。

## 运行

环境需要 Python 3、NumPy、MDTraj、OpenMM 和 PDBFixer。从 `grasp/dataset` 运行：

```bash
conda activate mt-grasp
python scripts/build_ensembles.py --config scripts/configs/ensemble.json
```

`samples` 是每个目标的帧数，`max_torsions` 是每帧随机扭转数的上限，`sigma_deg` 是角度扰动的标准差。样本从野生型晶体骨架独立生成，共用于各目标。采样不按 RMSD 分箱。随机种子控制骨架采样。全原子结构按目标序列重建，使用配置中的全原子力场和隐式溶剂进行局部能量最小化。默认使用 AMBER14 和 OBC2，`tolerance` 的单位为 kJ·mol⁻¹·nm⁻¹，`max_iterations` 是迭代上限。

## 输出与对齐

每帧使用目标的 Cα 原子刚体对齐到野生型晶体的对应 Cα 原子。成功的目标写入 `outputs/{pdbcode}/`：

- `traj.xtc` 保存所有对齐后的全原子构象，坐标单位为 nm。帧顺序为采样顺序，帧索引不代表物理时间。
- `topol.pdb` 取该目标的天然态晶体结构，补全缺失侧链和氢后刚体对齐到野生型。晶体中已有原子的构象随刚体变换保留。输出轨迹按该 PDB 的原子顺序写入。

程序在临时目录内重用一份中间 PDB，完成整个目标后才发布输出。遇到失败帧会报告目标及帧号。已有目标目录会阻止覆盖。读取可用 `mdtraj.load("outputs/CODE/traj.xtc", top="outputs/CODE/topol.pdb")`。

分析入口与结构指标说明见 [anal/README.md](anal/README.md)。

## 与旧流程的对应

`lysozyme-final/dataset` 中的输入筛选 notebook、`random-bb.py`、`random-opt.py` 和 `rmsd-rg-sasa-energies.py` 分别提供了数据准备、骨架采样、隐式溶剂优化以及对齐流程的参考。此源码聚焦于离散结构生成与打包。旧分析 notebook 的图表和逐帧指标表不属于输出。

## 构象生成方法的取舍

随机扭转二面角后做局部能量最小化，是一种较粗略但高效的离散构象生成方案，适合批量构建数据集。它可以快速拓宽构象覆盖范围，但生成的离散样本缺乏分子动力学轨迹的时间连续性，不能用于推断真实折叠动力学或平衡态布居。

对构象质量和物理合理性要求更高时，可考虑用高温分子动力学或拉伸分子动力学生成数据。这两种方法可以提供连续的构象演化，并有望获得更合理的构象及中间态。相比随机扭转加局部优化，它们通常需要更多计算时间，单位时间内生成构象的效率也较低。
