# GRASP 数据集分析

在 `mt-grasp` 环境中从 `dataset/anal/` 打开并运行 `anal.ipynb`。依赖 NumPy、pandas、SciPy、Matplotlib、MDTraj、OpenMM、PDBFixer 和 IPython。默认读取 `../scripts/configs/ensemble.json`、其中指定的野生型及突变输入，以及 `../outputs/{pdbcode}/traj.xtc` 和 `topol.pdb`。从其他目录启动时可设置 `GRASP_DATASET` 为 dataset 的绝对路径。空输入会打印提示。

| 处理类型 | 目的与口径 |
|---|---|
| 输入检查 | 验证单链、无金属、标准残基和骨架连续性，统计链长、重复序列、相对野生型的替换数，并核对文库序列和轨迹文件。 |
| RMSD | 每个晶体和每帧分别对野生型晶体对应 Cα 做最优刚体叠合，单位 Å。仅适用于逐位对应的等长序列。 |
| Rg | Cα 的等权重回转半径，单位 Å。 |
| SASA | MDTraj Shrake–Rupley，探针半径 1.4 Å。分别报告重原子及 C、CA、N、O、CB 子集的面积，单位 Å²。各自以所选原子构建表面并计算遮挡。 |
| Es | 用生成配置的蛋白力场和隐式溶剂对每帧重新求总势能，单位 kJ/mol。 |
| Ex | 用同一帧和同一拓扑，仅用 `forcefield_xml` 的第一个 XML（蛋白力场）求势能，单位 kJ/mol。 |
| Fmax | Es 体系中所有原子力模长的最大值，单位 kJ/(mol·nm)。 |
| 跨目标分布 | 在共享物理坐标网格上比较平滑归一化直方图，以 Jensen–Shannon 距离生成热图。 |

能量和力来自解码后的 XTC 坐标，未进行二次优化。XTC 坐标量化会使这些值与优化结束时的原始值有差异。不同序列的总势能受组成和原子数影响，不应直接用来排序蛋白稳定性。

所有落盘的图与汇总统计表图保存为 `figures/*.tiff`（300 dpi）。包括晶体和序列统计、各目标的 RMSD/Rg/SASA 散点图、能量与力分布、逐目标汇总表，以及有至少两个有效目标时的分布距离热图。用于进一步计算的逐帧数值保存在 notebook 的 `frames` DataFrame，质控结果保存在 `quality`，汇总在 `summary`，距离矩阵在 `distance_tables`。无效目标会记录原因并跳过。
