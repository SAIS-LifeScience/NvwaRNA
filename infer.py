#!/usr/bin/env python3
"""Extract sequence or nucleotide-level embeddings with Nüwa.RNA.

Examples:
    python infer.py --model hunterkun/NvwaRNA-650M --seq GGCUAGCUCAGUCGGUAGAGCACGACCUUGCC
    python infer.py --model hunterkun/NvwaRNA-650M --fasta sequences.fa --output embeddings.pt
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer


def read_fasta(path: str | Path) -> Tuple[List[str], List[str]]:
    """Read sequence names and strings from a FASTA file."""
    names: List[str] = []
    seqs: List[str] = []
    cur_name = None
    cur_chunks: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    names.append(cur_name)
                    seqs.append("".join(cur_chunks))
                cur_name = line[1:].strip()
                cur_chunks = []
            else:
                cur_chunks.append(line)
        if cur_name is not None:
            names.append(cur_name)
            seqs.append("".join(cur_chunks))
    return names, seqs


def get_encoder(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "bert"):
        return model.bert
    if hasattr(model, "model"):
        return model.model
    return model


@torch.no_grad()
def extract_embeddings(
    model_name_or_path: str,
    sequences: List[str],
    pooling: str = "mean",
    batch_size: int = 16,
    max_length: int = 1024,
    device: str | None = None,
) -> torch.Tensor | List[torch.Tensor]:
    """Compute sequence-level or per-nucleotide embeddings for RNA sequences."""
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        model_max_length=max_length,
        trust_remote_code=True,
    )
    model = AutoModelForMaskedLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
    ).to(dev).eval()
    encoder = get_encoder(model)

    results = []
    for start in range(0, len(sequences), batch_size):
        batch_seqs = [s.upper().replace("T", "U") for s in sequences[start : start + batch_size]]
        inputs = tokenizer(
            batch_seqs,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"].to(dev)
        attention_mask = inputs["attention_mask"].to(dev)

        ctx = torch.autocast(device_type="cuda", dtype=compute_dtype) if use_bf16 else nullcontext()
        with ctx:
            outputs = encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        hidden = outputs.last_hidden_state.float()  # (B, L, D)

        if pooling == "cls":
            results.append(hidden[:, 0].cpu())
        elif pooling == "mean":
            # Average over non-padding, non-special nucleotide tokens
            mask = attention_mask.clone().bool()
            for special_id in (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id):
                if special_id is not None:
                    mask &= input_ids != special_id
            # Fallback to full non-pad mask if a sequence has no valid nucleotide tokens
            empty = ~mask.any(dim=1)
            if empty.any():
                mask[empty] = attention_mask[empty].bool()
            weights = mask.unsqueeze(-1).float()
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-9)
            results.append(pooled.cpu())
        elif pooling == "tokens":
            lengths = attention_mask.sum(dim=1).tolist()
            for b, length in enumerate(lengths):
                # Strip leading [CLS] and trailing [SEP]
                results.append(hidden[b, 1 : max(1, int(length) - 1)].cpu())
        else:
            raise ValueError(f"Unsupported pooling mode: {pooling!r}")

    return results if pooling == "tokens" else torch.cat(results, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract RNA embeddings with Nüwa.RNA")
    parser.add_argument("--model", type=str, default="hunterkun/NvwaRNA-650M",
                        help="Hugging Face model ID or local checkpoint directory.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seq", type=str, nargs="+", help="One or more RNA sequences.")
    group.add_argument("--fasta", type=str, help="Path to an input FASTA file.")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "cls", "tokens"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=str, default=None,
                        help="Optional output .pt path to save embeddings.")
    args = parser.parse_args()

    if args.fasta:
        names, seqs = read_fasta(args.fasta)
    else:
        names = [f"seq_{i}" for i in range(len(args.seq))]
        seqs = args.seq

    embeddings = extract_embeddings(
        model_name_or_path=args.model,
        sequences=seqs,
        pooling=args.pooling,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
    )

    if args.pooling == "tokens":
        print(f"Extracted token embeddings for {len(embeddings)} sequences; first shape: {tuple(embeddings[0].shape)}")
    else:
        print(f"Extracted embeddings with shape: {tuple(embeddings.shape)}")

    if args.output:
        torch.save({"names": names, "embeddings": embeddings}, args.output)
        print(f"Saved embeddings to {args.output}")


if __name__ == "__main__":
    main()
