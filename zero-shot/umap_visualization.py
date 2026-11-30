#!/usr/bin/env python3
"""
UMAP visualization of Nüwa-RNA ncRNA embeddings on an RNAcentral MDS dataset.

Usage:
    python umap_visualization.py \
        --checkpoint /path/to/nuwa-rna-hf-ckpt \
        --data_dir   /path/to/rnacentral_active_dedup/dev \
        --output     umap_ncrna.pdf
"""

import argparse
import random
from collections import defaultdict
from contextlib import nullcontext

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import umap
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer


FAMILY_COLORS = {
    'rRNA':                '#E63946',
    'tRNA':                '#457B9D',
    'lncRNA':              '#2A9D8F',
    'misc_RNA':            '#E9C46A',
    'sRNA':                '#F4A261',
    'ncRNA':               '#264653',
    'pre_miRNA':           '#A8DADC',
    'snRNA':               '#6A0572',
    'snoRNA':              '#BC4749',
    'piRNA':               '#606C38',
    'tmRNA':               '#DDA15E',
    'SRP_RNA':             '#9B2226',
    'hammerhead_ribozyme': '#0077B6',
    'miRNA':               '#80B918',
    'RNase_P_RNA':         '#FF006E',
    'siRNA':               '#3A86FF',
    'antisense_RNA':       '#8338EC',
    'other':               '#BBBBBB',
    'ribozyme':            '#FB5607',
    'Y_RNA':               '#FFBE0B',
    'precursor_RNA':       '#8AC926',
    'RNase_MRP_RNA':       '#FF70A6',
    'scRNA':               '#70D6FF',
    'guide_RNA':           '#E07A5F',
    'telomerase_RNA':      '#81B29A',
}


def get_encoder(model):
    if hasattr(model, 'bert'):
        return model.bert
    if hasattr(model, 'model'):
        return model.model
    return model


def pick_compute_dtype(device: torch.device) -> torch.dtype:
    """Use bf16 on GPUs with native support; otherwise stay in fp32."""
    if device.type == 'cuda' and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def load_pretrained_model(checkpoint_path, device, dtype):
    print(f"Loading Nüwa-RNA from {checkpoint_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True)
    print(f"Tokenizer vocab size: {len(tokenizer)}")

    model = AutoModelForMaskedLM.from_pretrained(checkpoint_path, trust_remote_code=True)
    print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")

    model.to(device=device, dtype=dtype)
    model.eval()
    return model, tokenizer


def load_rna_data(data_dir, num_samples_per_family, max_seq_len, min_count=30, seed=42):
    """Load RNA sequences from an RNAcentral MDS dataset.

    Each sample is expected to have fields `obj_type` (ncRNA family) and
    `obj_seq` (nucleotide sequence).
    """
    from streaming import StreamingDataset

    print(f"Loading data from {data_dir} ...")
    ds = StreamingDataset(local=data_dir)
    total = len(ds)
    print(f"Total samples in dataset: {total}")

    family_data = defaultdict(list)
    scan_limit = min(total, 200000)
    print(f"Scanning {scan_limit} samples ...")
    for i in tqdm(range(scan_limit), desc="Scanning"):
        try:
            sample = ds[i]
            rna_type = sample['obj_type']
            seq_len = len(sample['obj_seq'])
            if 20 <= seq_len <= max_seq_len:
                family_data[rna_type].append(i)
        except (IndexError, KeyError):
            continue

    print(f"\nRNA families found ({len(family_data)} types):")
    for fam, indices in sorted(family_data.items(), key=lambda x: -len(x[1])):
        print(f"  {fam:35s}: {len(indices):>6d}")

    selected = {
        fam: indices for fam, indices in family_data.items()
        if len(indices) >= min_count
    }
    print(f"\nSelected {len(selected)} families (>= {min_count} samples each)")

    rng = random.Random(seed)
    sequences, labels = [], []
    for fam in sorted(selected):
        indices = selected[fam]
        n = min(num_samples_per_family, len(indices))
        sampled = rng.sample(indices, n)
        for idx in sampled:
            try:
                sample = ds[idx]
                sequences.append(sample['obj_seq'])
                labels.append(fam)
            except (IndexError, KeyError):
                continue

    family_names = sorted(set(labels))
    print(f"\nTotal sampled: {len(sequences)} sequences, {len(family_names)} families")
    for fam in family_names:
        print(f"  {fam:35s}: {labels.count(fam):>6d}")

    return sequences, labels, family_names


@torch.no_grad()
def extract_embeddings(model, tokenizer, sequences, batch_size, device, dtype, desc="Extracting"):
    encoder = get_encoder(model)
    all_embeddings = []

    autocast_enabled = (device.type == 'cuda' and dtype != torch.float32)

    for i in tqdm(range(0, len(sequences), batch_size), desc=desc):
        batch_seqs = sequences[i:i + batch_size]
        inputs = tokenizer(batch_seqs, truncation=True, padding=True, return_tensors='pt')
        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)

        ctx = torch.autocast(device_type='cuda', dtype=dtype) if autocast_enabled else nullcontext()
        with ctx:
            output = encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )

        hidden = output['last_hidden_state']
        mask_exp = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
        mean_emb = (hidden.float() * mask_exp).sum(1) / mask_exp.sum(1).clamp(min=1e-9)
        all_embeddings.append(mean_emb.cpu().numpy())

    return np.vstack(all_embeddings)


def run_umap(embeddings, min_dist=0.5, n_neighbors=15, n_jobs=25, seed=42):
    print(f"Running UMAP on {embeddings.shape} ...")
    reducer = umap.UMAP(
        n_components=2,
        min_dist=min_dist,
        n_neighbors=n_neighbors,
        n_jobs=n_jobs,
        random_state=seed,
        metric='cosine',
    )
    coords = reducer.fit_transform(embeddings)
    print("UMAP done.")
    return coords


def get_color(family):
    return FAMILY_COLORS.get(family, '#AAAAAA')


def plot_umap(coords, labels, family_names, output_path, title='Nüwa-RNA'):
    fig, ax = plt.subplots(figsize=(10, 9))

    fam_counts = {f: labels.count(f) for f in family_names}
    families_sorted = sorted(family_names, key=lambda f: -fam_counts[f])

    for fam in families_sorted:
        mask = np.array([l == fam for l in labels])
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=get_color(fam),
            label=f'{fam} ({fam_counts[fam]:,})',
            s=3, alpha=0.5, edgecolors='none', rasterized=True,
        )

    ax.set_title(title, fontsize=18, fontweight='bold', pad=12)
    ax.set_xlabel('UMAP 1', fontsize=13)
    ax.set_ylabel('UMAP 2', fontsize=13)
    ax.tick_params(labelsize=10)

    legend = ax.legend(
        loc='center left', bbox_to_anchor=(1.02, 0.5),
        fontsize=8, markerscale=4, frameon=True,
        title='ncRNA Family', title_fontsize=10,
        handletextpad=0.5, borderpad=0.8,
    )
    for handle in legend.legend_handles:
        handle.set_alpha(1.0)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")

    png = output_path.rsplit('.', 1)[0] + '.png'
    fig.savefig(png, dpi=300, bbox_inches='tight')
    print(f"Saved: {png}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='UMAP visualization of Nüwa-RNA ncRNA embeddings')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to a pretrained Nüwa-RNA checkpoint (HF format).')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='RNAcentral MDS dataset directory (fields: obj_type, obj_seq).')
    parser.add_argument('--output', type=str, default='umap_ncrna.pdf')
    parser.add_argument('--num_samples_per_family', type=int, default=5000)
    parser.add_argument('--max_seq_len', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--min_dist', type=float, default=0.5)
    parser.add_argument('--n_neighbors', type=int, default=15)
    parser.add_argument('--n_jobs', type=int, default=25)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default=None,
                        help='Torch device (default: cuda if available, else cpu).')
    parser.add_argument('--save_embeddings', action='store_true')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = pick_compute_dtype(device)
    print(f"Device: {device}, compute dtype: {dtype}")

    sequences, labels, family_names = load_rna_data(
        args.data_dir, args.num_samples_per_family, args.max_seq_len, seed=args.seed,
    )

    model, tokenizer = load_pretrained_model(args.checkpoint, device, dtype)
    print("\n=== Extracting embeddings ===")
    emb = extract_embeddings(
        model, tokenizer, sequences, args.batch_size, device, dtype, "Nüwa-RNA",
    )
    print(f"Shape: {emb.shape}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.save_embeddings:
        npz_path = args.output.rsplit('.', 1)[0] + '_embeddings.npz'
        np.savez(
            npz_path,
            embeddings=emb,
            labels=np.array(labels),
            family_names=np.array(family_names),
        )
        print(f"Embeddings saved: {npz_path}")

    coords = run_umap(
        emb,
        min_dist=args.min_dist, n_neighbors=args.n_neighbors,
        n_jobs=args.n_jobs, seed=args.seed,
    )

    plot_umap(
        coords, labels, family_names, args.output,
        title='Nüwa-RNA ncRNA Embeddings (UMAP)',
    )

    print("\nDone!")


if __name__ == '__main__':
    main()
