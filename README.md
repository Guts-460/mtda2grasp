# MT-GRASP

## 项目目标

MT-GRASP 面向蛋白质野生型及其突变体的批量、高效折叠路径采样。项目用于比较序列突变和 pH 变化如何改变折叠路径，并将路径分析用于评估突变体的热稳定性和设计新的热稳定性突变。

项目流程包括构象数据集构建、条件生成模型训练，以及按序列和 pH 进行折叠路径推理。操作说明见 [数据集](dataset/README.md)、[训练](train/README.md) 和 [推理](inference/README.md)。

## 环境配置

以下步骤适用于 Linux x86_64，使用名为 `mt-grasp` 的 Conda 环境和 Python 3.10.15。下方版本依据 gu27 上现有 mt-grasp 环境的已安装包和 Conda 渠道记录。

## 1. 安装 Miniconda 并创建环境

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc
conda --version

conda create -n mt-grasp python=3.10.15
conda activate mt-grasp
conda install -c conda-forge ipython=8.37.0 ipykernel=7.2.0
python -m pip install uv
```

## 2. 安装 PyTorch 和项目依赖

gu27 上实测 PyTorch 为 `2.5.0+cu121`，TorchVision 为 `0.20.0+cu121`，TorchAudio 为 `2.5.0+cu121`。`cu121` 表示 wheel 的 CUDA 12.1 运行时。可用 `nvidia-smi` 查看驱动和 GPU，再用下方的 Python 命令检查 PyTorch 是否能实际调用 GPU。该 wheel 无需单独安装原部署记录里注释掉的 CUDA Toolkit 11.8。 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) · [PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/)

```bash
uv pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 --index-url https://download.pytorch.org/whl/cu121

uv pip install \
  numpy==1.25.0 scipy==1.15.3 pandas==2.3.3 \
  mdtraj==1.10.3 openmm==8.3.1 pdbfixer==1.12.0 \
  matplotlib==3.10.8 pillow==12.0.0
```

当前环境中的 OpenMM 和 PDBFixer 均为 PyPI 安装。原始部署记录中的 Conda 命令曾指定 OpenMM 8.2.0。

下面这些包也安装在现有环境里，供旧版脚本及辅助分析使用。

```bash
uv pip install \
  prody==2.6.1 mdanalysis==2.9.0 freesasa==2.2.1 \
  scikit-learn==1.7.1 biopython==1.86 joblib==1.5.3
```

## 3. 注册 Notebook 内核

```bash
python -m ipykernel install --user --name mt-grasp --display-name "mt-grasp"
```

在 Jupyter 或 VS Code 中选择 `mt-grasp` 内核。以上版本覆盖项目和旧版脚本使用的主要依赖。

## 4. 验证环境

已在 gu27 的现有环境运行 `python -m pip check`，未发现依赖冲突。

```bash
python --version
python -m pip check
nvidia-smi
python - <<'PY'
import mdtraj
import numpy
import openmm
import pdbfixer
import torch

print("NumPy:", numpy.__version__)
print("MDTraj:", mdtraj.__version__)
print("OpenMM:", openmm.__version__)
print("PyTorch:", torch.__version__)
print("PyTorch CUDA runtime:", torch.version.cuda)
print("PyTorch GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU tensor check:", torch.ones(1, device="cuda").item())
print("OpenMM platforms:", [
    openmm.Platform.getPlatform(i).getName()
    for i in range(openmm.Platform.getNumPlatforms())
])
PY
```

数据集构建和分析见 [dataset/README.md](dataset/README.md) 与 [dataset/anal/README.md](dataset/anal/README.md)。训练和注意力提取见 [train/README.md](train/README.md)。

## 工作目录与输出

| 阶段 | 启动位置 | 主要输出 |
|---|---|---|
| 数据集构建 | `grasp/dataset/` | `grasp/dataset/outputs/{pdbcode}/` |
| 训练及注意力提取 | `grasp/train/` | `grasp/outputs/train/{run_name}/` |
| 预训练模型推理 | `grasp/inference/` | `grasp/outputs/inference/{pH}/{pdbcode}.xtc` 和 `{pH}/{pdbcode}/topol.pdb` |

分析 notebook 分别位于 `dataset/anal/` 和 `train/anal/`，各自把 TIFF 写入同目录的 `figures/`。

## 引用

Yanbing Wen, Hao Dong. Generalizable Protein Folding Pathway Exploration with DA2-GRASP: Extending Beyond Miniproteins. *J. Chem. Theory Comput.* 27 October 2026; 22 (20): 10977–10987. [DOI: 10.1021/acs.jctc.6c00480](https://doi.org/10.1021/acs.jctc.6c00480)
