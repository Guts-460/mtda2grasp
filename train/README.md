# GRASP 训练与分析

从 `grasp/train/` 启动。适配后的脚本位于 `scripts/`，配置位于 `config/`，训练产物位于 `grasp/outputs/train/{run_name}/`，分析 notebook 位于 `anal/`。旧版训练目录保留为参考。

```bash
cd /home/wenyanbing/MT-GRASP/grasp/train
conda activate mt-grasp
python scripts/train.py --config config/train.json
python scripts/attentions.py --config config/train.json
```

依赖 PyTorch、NumPy、MDTraj、pandas。分析另需 Matplotlib 和 IPython。默认自动选择 CUDA 或 CPU，也可设置 JSON 的 `device`。相对数据路径以 `train/` 为基准。通过 `run_name` 选择输出子目录。不同实验使用不同名称。同名运行会重写所执行阶段的产物。

## 数据与阶段

1. 从 `../dataset/scripts/mutation_library/mutations.txt` 读取目标代码和序列，支持空白或逗号分隔。每个目标从 `../dataset/outputs/{pdbcode}/traj.xtc` 和 `topol.pdb` 读取所有构象。要求相同序列长度，每个 PDB 的单链序列必须与文库一致。
2. **CVAE** 使用每个残基固定 N、CA、C、O 顺序的骨架坐标，原子坐标以 Å 计。保留旧版序列标量编码与 CVAE 模型结构。输出 `cvae.pt`（含坐标归一化和模型形状）及 `cvae-loss.csv`。
3. **潜变量提取** 输出 `latent-features.npz`，含 PDB 代码、从 0 开始的 XTC 帧号、序列、μ、logvar、Cα Rg（Å）和重原子 SASA（Å²；1.4 Å 探针）。直接从结构计算，无需旧 CSV。
4. **cmapping** 先按目标划分训练帧和验证帧，再分别采样同目标有序帧对，允许自配对，帧对数上限由配置指定。输入为序列、目标减源的 Δ√SASA 和 ΔRg、源帧的 `[μ, logvar]`，预测目标帧潜变量。归一化只拟合训练对。输出 `cmapping-train-pairs.npz`、`cmapping-val-pairs.npz`、`cmapping-loss.csv` 和验证损失最低的 `cmapping.pt`。验证帧对与训练帧对无帧重叠，CVAE 本身使用全体帧。准确率是反归一化后绝对误差小于 0.1 至 0.5 的潜变量分量比例。MMD 用统一的批次核带宽。
5. **注意力** 读取 checkpoint 和保存的归一化帧对，平均各样本、Transformer 层、头和潜变量查询对每个残基位置的权重。输出 `residue-attention.csv`，包含原始均值及和为 1 的归一化权重。配置 `attention_split` 支持 `train`、`val` 或 `all`。

可用 `--skip-cvae`、`--skip-extract`、`--skip-cmapping` 跳过已有阶段。同一运行目录应使用同一套兼容的模型和数据。注意力应在对应 cmapping 训练完成后运行。

## 分析

从 `train/` 或 `train/anal/` 打开 `anal/anal.ipynb`。修改 `run_names` 可比较多次运行。Notebook 读取训练损失、验证指标、潜变量和注意力，报告尚未生成的产物，并将 TIFF 保存到 `anal/figures/`。

旧格式模型的推理方法和新 checkpoint 的适配说明见 [inference/README.md](../inference/README.md)。
