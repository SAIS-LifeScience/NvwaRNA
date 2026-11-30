import warnings
warnings.filterwarnings("ignore")

import json
import os
import random
import time

import numpy as np
import scipy
import torch
import torch.nn as nn
from accelerate import Accelerator, DistributedDataParallelKwargs
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from structure.data import SSDataset
from structure.lm import get_extractor
from structure.predictor import SSCNNPredictor


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if torch.cuda.device_count() > 0:
        torch.cuda.manual_seed_all(seed)
    print(f"seed fixed to {seed}")


def compute_binary_metrics(logits: np.ndarray, labels: np.ndarray):
    """Compute precision / recall / F1 on flattened pair-wise predictions.

    Both inputs are 1-D arrays of equal length, with padding already removed.
    """
    labels = labels.astype(int)
    probs = scipy.special.expit(logits)
    preds = probs > 0.5
    return {
        "precision": precision_score(labels, preds, average='binary', zero_division=0),
        "recall": recall_score(labels, preds, average='binary', zero_division=0),
        "f1": f1_score(labels, preds, average='binary', zero_division=0),
    }


class Collator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        seqs = [x['seq'] for x in batch]
        struct = [x['struct'] for x in batch]
        max_len = max(len(seq) for seq in seqs)

        weight_mask = torch.ones((len(seqs), max_len + 2))

        data_dict = self.tokenizer(
            seqs,
            padding='longest',
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors='pt',
        )

        struct = np.array([
            np.pad(x, ((0, max_len - x.shape[0]), (0, max_len - x.shape[1])),
                   'constant', constant_values=-1)
            for x in struct
        ])
        data_dict['struct'] = torch.tensor(struct, dtype=torch.float32)
        data_dict['weight_mask'] = weight_mask
        return data_dict


def evaluate(model, loader, accelerator):
    """Collect predictions on `loader`, masking out padding (-1) before scoring."""
    model.eval()
    logits_all, labels_all = [], []
    with torch.no_grad():
        for data_dict in tqdm(loader, desc='eval'):
            for key in data_dict:
                data_dict[key] = data_dict[key].to(accelerator.device)
            logits = model(data_dict)[:, 1:-1, 1:-1]
            labels = data_dict['struct']

            label_mask = labels != -1
            logits_all.append(logits[label_mask].detach().cpu().numpy())
            labels_all.append(labels[label_mask].detach().cpu().numpy())

    logits_flat = np.concatenate(logits_all, axis=0)
    labels_flat = np.concatenate(labels_all, axis=0)

    metrics = compute_binary_metrics(logits_flat, labels_flat)
    print(
        f'Precision: {metrics["precision"]:.4f}, '
        f'Recall: {metrics["recall"]:.4f}, '
        f'F1: {metrics["f1"]:.4f}'
    )
    return metrics


def save_checkpoint(model, tokenizer, accelerator, output_path):
    if not accelerator.is_main_process:
        return
    os.makedirs(output_path, exist_ok=True)
    unwrapped = accelerator.unwrap_model(model)
    torch.save(unwrapped.state_dict(), os.path.join(output_path, 'best.pt'))
    tokenizer.save_pretrained(output_path)
    print(f"Best checkpoint saved to {output_path}")


def main(args):
    set_seed(args.seed)
    kwargs_handlers = [DistributedDataParallelKwargs(find_unused_parameters=True)]
    accelerator = Accelerator(
        kwargs_handlers=kwargs_handlers,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )

    extractor, tokenizer = get_extractor(args)
    model_config = extractor.config
    model = SSCNNPredictor(args, extractor, model_config, tokenizer, args.is_freeze)
    print(f"trainable params: {count_parameters(model):,}")

    train_dataset = SSDataset(args.data_path, tokenizer, args, mode='train')
    val_dataset = SSDataset(args.data_path, tokenizer, args, mode='val')
    test_dataset = SSDataset(args.data_path, tokenizer, args, mode='test')

    collate_fn = Collator(tokenizer)
    train_loader = DataLoader(
        train_dataset, batch_size=args.per_device_train_batch_size,
        shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.per_device_eval_batch_size,
        shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.per_device_eval_batch_size,
        shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    per_steps_one_epoch = (
        len(train_dataset)
        // args.per_device_train_batch_size
        // accelerator.num_processes
        // args.gradient_accumulation_steps
    )
    num_warmup_steps = per_steps_one_epoch * args.warmup_epos
    num_training_steps = per_steps_one_epoch * args.num_epochs

    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    model, optimizer, train_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, lr_scheduler,
    )

    criterion = nn.BCEWithLogitsLoss()

    best_val_f1 = -1.0
    best_test = {}
    best_ckpt_dir = os.path.join(args.output_dir, args.run_name, 'best')
    last_val_f1 = 0.0
    early_stop_flag = 0
    for epoch in range(args.num_epochs):
        model.train()
        start_time = time.time()
        train_loss_list = []

        for data_dict in tqdm(train_loader, desc=f'epoch {epoch}'):
            with accelerator.accumulate(model):
                logits = model(data_dict)[:, 1:-1, 1:-1]
                labels = data_dict['struct']
                label_mask = labels != -1
                loss = criterion(
                    logits[label_mask].reshape(-1, 1),
                    labels[label_mask].reshape(-1, 1),
                )
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                lr_scheduler.step()

            train_loss_list.append(
                accelerator.gather(loss.detach().float()).mean().item()
            )

        print(f"epoch {epoch}:")
        val_metrics = evaluate(model, val_loader, accelerator)

        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_test = evaluate(model, test_loader, accelerator)
            save_checkpoint(model, tokenizer, accelerator, best_ckpt_dir)

        if val_metrics['f1'] > last_val_f1:
            early_stop_flag = 0
        else:
            early_stop_flag += 1
        if early_stop_flag >= args.patience:
            print("Early stopping")
            break
        last_val_f1 = val_metrics['f1']

        if accelerator.is_main_process:
            print(
                f'epoch: {epoch}, lr: {optimizer.param_groups[0]["lr"]}, '
                f'train_loss: {np.mean(train_loss_list):.6f}, '
                f'time: {time.time() - start_time:.2f}s'
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if accelerator.is_main_process:
        results_path = os.path.join(args.output_dir, args.run_name)
        os.makedirs(results_path, exist_ok=True)
        with open(os.path.join(results_path, "test_results.json"), "w") as f:
            json.dump(best_test, f, indent=4)
        print(f"Best test metrics: {best_test}")
        print(f"Results written to {results_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--per_device_train_batch_size', type=int, default=1)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--warmup_epos', type=int, default=1)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=2)
    parser.add_argument('--is_freeze', action='store_true',
                        help='Freeze the pretrained encoder and only train the head.')

    parser.add_argument('--data_path', required=True,
                        help='Directory containing bpRNA.csv and TR0/VL0/TS0 subdirectories.')
    parser.add_argument('--model_name_or_path', required=True,
                        help='Path to a pretrained Nüwa-RNA checkpoint (HF format).')
    parser.add_argument('--output_dir', default='./ckpts/')
    parser.add_argument('--model_max_length', type=int, default=512)
    parser.add_argument('--run_name', type=str, default="run")
    parser.add_argument('--cache_dir', type=str, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--patience', type=int, default=3)
    args = parser.parse_args()
    main(args)
