# Nüwa.RNA：深度融合二级结构的统一表征 RNA 基础模型

[English](README.md) | 中文

**Nüwa.RNA（NeurIPS 2026）官方 PyTorch 实现。** [[论文]](https://neurips.cc/virtual/2026/poster/155495)

<p align="center">
  <img src="assets/nuwa_framework.png" alt="Nüwa.RNA 框架图" width="100%">
</p>

**Nüwa.RNA** 是基于 RNAcentral 非编码 RNA 序列预训练的仅编码器（encoder-only）RNA 基础模型，采用**结构驱动多层级预训练框架**，在三个层面同步融入 RNA 二级结构：（1）**双粒度掩码**，结合随机单碱基掩码与结构基元掩码；（2）**含噪结构注意力偏置**，向每一层 Transformer 注入课程加噪的接触图先验；（3）**结构去噪目标**，从含噪输入中恢复干净的碱基配对状态。推理阶段无需任何外部折叠工具，模型仅凭**裸 RNA 序列**即可运行。

## 预训练权重

| 模型 | 参数量 | 层数 | 隐藏维度 | 注意力头数 | FFN 维度 | 获取方式 | 许可证 | 权重地址 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Nüwa.RNA-650M** | ~650M | 33 | 1,280 | 20 | 5,120 | 开放下载 | Apache-2.0 | [Hugging Face](https://huggingface.co/hunterkun/NvwaRNA-650M) |
| **Nüwa.RNA-1.6B** | ~1.6B | 32 | 2,048 | 32 | 8,192 | 申请访问 | CC-BY-NC-4.0 | [Hugging Face](https://huggingface.co/hunterkun/NvwaRNA-1.6B) |

> **说明：** 论文主基准评测使用 **Nüwa.RNA-1.6B**（面向学术与非商业研究在 Hugging Face 开放申请下载），消融实验使用 **Nüwa.RNA-650M**（遵循 Apache-2.0 协议直接开放下载）。

## 环境配置

```bash
conda create -n nvwarna python=3.10 -y
conda activate nvwarna
pip install -r requirements.txt
```

请安装与本机 CUDA 版本匹配的 PyTorch。如需在 GPU 上启用高速无填充（unpadded）推理，建议安装 `flash-attn>=2.5.7`；未安装 `flash-attn` 或在 CPU 上运行时，模型会自动回退至 PyTorch SDPA。

## 仓库结构

```text
.
├── assets/
│   └── nuwa_framework.png              # 整体框架图
├── configs/
│   ├── config-650m.json                # Nüwa.RNA-650M 架构配置
│   └── config-1.6b.json                # Nüwa.RNA-1.6B 架构配置
├── infer.py                            # 序列嵌入提取命令行与 Python 接口
├── nvwarna/
│   ├── __init__.py
│   └── modeling_nvwa.py                # 序列级分类与回归封装模块
├── downstream/
│   ├── train_ss.py                     # 二级结构预测微调脚本（bpRNA）
│   └── structure/
│       ├── data.py
│       ├── lm.py
│       ├── predictor.py                # 外积 + 2D ResNet 配对预测头
│       └── resnet.py
└── zero-shot/
    ├── predict_nvwarna_zeroshot.py     # 基于注意力图的单序列零样本二级结构预测
    └── umap_visualization.py           # 非编码 RNA 嵌入 UMAP 可视化
```

## 1. 快速开始：序列嵌入提取

使用 `AutoTokenizer` 与 `AutoModelForMaskedLM`（设置 `trust_remote_code=True`）直接从 Hugging Face 加载：

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

model_id = "hunterkun/NvwaRNA-650M"  # 申请获批后可替换为 "hunterkun/NvwaRNA-1.6B"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForMaskedLM.from_pretrained(model_id, trust_remote_code=True).to(device).eval()

sequences = [
    "GGCUAGCUCAGUCGGUAGAGCACGACCUUGCCAAGGUCGGGGUCGCGAGUUCGAGUCUCGUGCUAGCCACCA",
    "GGCGUCAGGCUUUGCUUGUGGUGGCUGGCAGCGACUGACGUCU",
]
inputs = tokenizer(sequences, padding=True, truncation=True, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = model.bert(**inputs, return_dict=True)
    hidden = outputs.last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1).float()
    embeddings = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

print(embeddings.shape)
```

也可直接运行仓库自带的命令行脚本处理单条序列或 FASTA 文件：

```bash
python infer.py \
    --model hunterkun/NvwaRNA-650M \
    --seq GGCUAGCUCAGUCGGUAGAGCACGACCUUGCCAAGGUCGGGGUCGCGAGUUCGAGUCUCGUGCUAGCCACCA \
    --pooling mean \
    --output embeddings.pt
```

## 2. 零样本二级结构预测

无需下游微调，直接从预训练注意力图预测嵌套二级结构：

```bash
python zero-shot/predict_nvwarna_zeroshot.py \
    --ckpt hunterkun/NvwaRNA-650M \
    --seq GGCUAGCUCAGUCGGUAGAGCACGACCUUGCCAAGGUCGGGGUCGCGAGUUCGAGUCUCGUGCUAGCCACCA
```

可传入 `--layer L --head H` 探测指定注意力头，传入 `--threshold T` 调整配对阈值，或添加 `--allow_crossing` 允许预测假结（pseudoknot）。

## 3. 下游微调（二级结构预测）

在 `<data_path>` 目录下按如下格式准备 bpRNA 数据集：

```text
<data_path>/
├── bpRNA.csv              # 列名：data_name, file_name, seq
├── TR0/<file_name>.npy    # L x L 二值接触图
├── VL0/<file_name>.npy
└── TS0/<file_name>.npy
```

使用外积 + 2D ResNet 配对预测头运行微调：

```bash
python downstream/train_ss.py \
    --data_path /path/to/bpRNA \
    --model_name_or_path hunterkun/NvwaRNA-650M \
    --output_dir ./ckpts/nvwarna-ssp \
    --run_name ssp-650m \
    --per_device_train_batch_size 2 \
    --num_epochs 60 \
    --lr 1e-4
```

添加 `--is_freeze` 可仅训练预测头，使用 `accelerate launch` 可启动多卡训练。序列级分类或回归任务请使用 `nvwarna/modeling_nvwa.py` 中的 `NvwaForSequenceClassification`。

## 4. 表征分析（UMAP 可视化）

对 RNAcentral MosaicML Streaming（MDS）格式数据集（含 `obj_type`、`obj_seq` 字段）中的非编码 RNA 家族嵌入绘制 UMAP 可视化图：

```bash
python zero-shot/umap_visualization.py \
    --checkpoint hunterkun/NvwaRNA-650M \
    --data_dir /path/to/rnacentral_active_dedup/dev \
    --output umap_ncrna.pdf \
    --num_samples_per_family 5000
```

## 联系我们

如有任何问题或希望进一步交流，请发送邮件至 huangkun@sais.org.cn。

## 引用

如果 Nüwa.RNA 或本仓库代码对您的研究有帮助，欢迎引用我们的论文：

```bibtex
@inproceedings{huang2026nuwarna,
  title     = {N{\"u}wa.{RNA}: An {RNA} Foundation Model for Unified Representation with Deep Structure Infusion},
  author    = {Kun Huang and Jiyang Li and Xin Guo and Limei Han and Yuan Cheng},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## 开源协议

本仓库代码与 **Nüwa.RNA-650M** 权重遵循 [Apache License 2.0](LICENSE) 协议开源。**Nüwa.RNA-1.6B** 权重遵循 [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) 协议，面向学术与非商业研究开放。
