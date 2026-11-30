# Nüwa.RNA: An RNA Foundation Model for Unified Representation with Deep Structure Infusion

**Official PyTorch implementation of Nüwa.RNA (NeurIPS 2026).** [[Paper]](https://neurips.cc/virtual/2026/poster/155495) [[NvwaRNA-650M]](https://huggingface.co/hunterkun/NvwaRNA-650M) [[NvwaRNA-1.6B (Gated)]](https://huggingface.co/hunterkun/NvwaRNA-1.6B)

<p align="center">
  <img src="assets/nuwa_framework.png" alt="Nüwa.RNA framework" width="100%">
</p>

**Nüwa.RNA** is an encoder-only RNA foundation model pre-trained on non-coding RNA sequences from RNAcentral with a **structure-driven multi-level pre-training framework** that integrates secondary structure across three stages simultaneously: **(1) dual-granularity masking**, combining random single-token masking with structure motif masking; **(2) noisy structural attention bias**, injecting curriculum-corrupted contact maps into every Transformer layer; and **(3) a structure denoising objective**, recovering clean base-pairing states from corrupted inputs. At inference time, Nüwa.RNA operates from **raw RNA sequences alone** without requiring an external folding tool.

## Pretrained Weights

| Model | Params | Layers | Hidden | Heads | FFN | Access | License | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Nüwa.RNA-650M** | ~650M | 33 | 1,280 | 20 | 5,120 | Open | Apache-2.0 | [Hugging Face](https://huggingface.co/hunterkun/NvwaRNA-650M) |
| **Nüwa.RNA-1.6B** | ~1.6B | 32 | 2,048 | 32 | 8,192 | Request Access | CC-BY-NC-4.0 | [Hugging Face (Gated)](https://huggingface.co/hunterkun/NvwaRNA-1.6B) |

> **Note:** Main benchmark tables in the paper evaluate **Nüwa.RNA-1.6B** (available via Hugging Face access request for academic/non-commercial research), while ablation studies use **Nüwa.RNA-650M** (openly downloadable under Apache-2.0).

## Setup

```bash
conda create -n nvwarna python=3.10 -y
conda activate nvwarna
pip install -r requirements.txt
```

Install PyTorch matching your CUDA version. For fast unpadded GPU inference, installing `flash-attn>=2.5.7` is recommended; without `flash-attn` (or on CPU), the model automatically falls back to PyTorch SDPA.

If you are loading the gated **Nüwa.RNA-1.6B** checkpoint after approval, authenticate first with:

```bash
hf auth login
```

## Repository Structure

```text
.
├── assets/
│   └── nuwa_framework.png              # Framework overview figure
├── configs/
│   ├── config-650m.json                # Architecture config for Nüwa.RNA-650M
│   └── config-1.6b.json                # Architecture config for Nüwa.RNA-1.6B
├── infer.py                            # CLI and Python helper for embedding extraction
├── nvwarna/
│   ├── __init__.py
│   └── modeling_nvwa.py                # Sequence classification / regression wrapper
├── downstream/
│   ├── train_ss.py                     # Secondary structure fine-tuning (bpRNA)
│   └── structure/
│       ├── data.py
│       ├── lm.py
│       ├── predictor.py                # Outer-product + 2D ResNet pair-wise head
│       └── resnet.py
└── zero-shot/
    ├── predict_nvwarna_zeroshot.py     # Single-sequence zero-shot SSP from attention
    └── umap_visualization.py           # UMAP visualization of ncRNA embeddings
```

## 1. Quickstart: Embedding Extraction

Load directly from Hugging Face using `AutoTokenizer` and `AutoModelForMaskedLM` (`trust_remote_code=True`):

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

model_id = "hunterkun/NvwaRNA-650M"  # or "hunterkun/NvwaRNA-1.6B" after approval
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

Or run the bundled CLI on sequences or a FASTA file:

```bash
python infer.py \
    --model hunterkun/NvwaRNA-650M \
    --seq GGCUAGCUCAGUCGGUAGAGCACGACCUUGCCAAGGUCGGGGUCGCGAGUUCGAGUCUCGUGCUAGCCACCA \
    --pooling mean \
    --output embeddings.pt
```

## 2. Zero-Shot Secondary Structure Prediction

Predict nested secondary structures directly from pre-trained attention maps without task-specific fine-tuning:

```bash
python zero-shot/predict_nvwarna_zeroshot.py \
    --ckpt hunterkun/NvwaRNA-650M \
    --seq GGCUAGCUCAGUCGGUAGAGCACGACCUUGCCAAGGUCGGGGUCGCGAGUUCGAGUCUCGUGCUAGCCACCA
```

Pass `--layer L --head H` to probe a specific attention head, `--threshold T` to adjust the pairing cutoff, or `--allow_crossing` to permit pseudoknots.

## 3. Downstream Fine-Tuning (Secondary Structure Prediction)

Prepare the bpRNA dataset under `<data_path>`:

```text
<data_path>/
├── bpRNA.csv              # columns: data_name, file_name, seq
├── TR0/<file_name>.npy    # L x L binary contact map
├── VL0/<file_name>.npy
└── TS0/<file_name>.npy
```

Run fine-tuning with an outer-product + 2D ResNet prediction head:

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

Pass `--is_freeze` to train only the prediction head, or launch under `accelerate launch` for multi-GPU training. For sequence-level classification or regression tasks, use `NvwaForSequenceClassification` in `nvwarna/modeling_nvwa.py`.

## 4. Representation Analysis (UMAP)

Visualize ncRNA family embeddings from an RNAcentral MosaicML Streaming (MDS) dataset (`obj_type`, `obj_seq`):

```bash
python zero-shot/umap_visualization.py \
    --checkpoint hunterkun/NvwaRNA-650M \
    --data_dir /path/to/rnacentral_active_dedup/dev \
    --output umap_ncrna.pdf \
    --num_samples_per_family 5000
```

## Connection

If you have any question or want further communications, please email to huangkun@sais.org.cn.

## Citation

If you find Nüwa.RNA or this code useful in your research, please consider citing our paper:

```bibtex
@inproceedings{huang2026nuwarna,
  title     = {N{\"u}wa.{RNA}: An {RNA} Foundation Model for Unified Representation with Deep Structure Infusion},
  author    = {Kun Huang and Jiyang Li and Xin Guo and Limei Han and Yuan Cheng},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

The code in this repository and the **Nüwa.RNA-650M** checkpoint are released under the [Apache License 2.0](LICENSE). The gated **Nüwa.RNA-1.6B** checkpoint is released under [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) for academic and non-commercial research.
