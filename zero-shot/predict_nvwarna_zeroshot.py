"""
Nuwa-RNA zero-shot secondary structure prediction using attention maps.
Uses only the pretrained model (no fine-tuning).
"""
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM


def constraint_matrix(seq):
    """Generate canonical base pair constraint matrix (AU, GC, GU)."""
    seq_len = len(seq)
    base_map = {'A': 0, 'U': 1, 'C': 2, 'G': 3, 'T': 1}
    onehot = torch.zeros(1, seq_len, 4)
    for i, base in enumerate(seq.upper()):
        if base in base_map:
            onehot[0, i, base_map[base]] = 1

    base_a = onehot[:, :, 0]
    base_u = onehot[:, :, 1]
    base_c = onehot[:, :, 2]
    base_g = onehot[:, :, 3]

    au = torch.matmul(base_a.unsqueeze(-1), base_u.unsqueeze(1))
    au_ua = au + au.transpose(-1, -2)
    cg = torch.matmul(base_c.unsqueeze(-1), base_g.unsqueeze(1))
    cg_gc = cg + cg.transpose(-1, -2)
    ug = torch.matmul(base_u.unsqueeze(-1), base_g.unsqueeze(1))
    ug_gu = ug + ug.transpose(-1, -2)

    return (au_ua + cg_gc + ug_gu).squeeze(0)


def greedy_pairs(contact_matrix, threshold=0.0, min_dist=4, allow_crossing=False):
    """Extract base pairs greedily from a pairing-score matrix.

    If `allow_crossing` is False (the default), candidate pairs that would
    produce a pseudoknot relative to already-accepted pairs are rejected,
    so the output is guaranteed to be a valid nested structure expressible
    in single-level dot-bracket notation. Set `allow_crossing=True` to get
    the raw top-1-per-base assignment.
    """
    seq_len = contact_matrix.shape[0]
    pairs = []
    used = set()

    candidates = []
    for i in range(seq_len):
        for j in range(i + min_dist, seq_len):
            score = contact_matrix[i, j]
            if hasattr(score, 'item'):
                score = score.item()
            if score > threshold:
                candidates.append((score, i, j))

    candidates.sort(reverse=True)

    for _, i, j in candidates:
        if i in used or j in used:
            continue
        if not allow_crossing and _crosses_existing(i, j, pairs):
            continue
        pairs.append((i + 1, j + 1))
        used.add(i)
        used.add(j)

    return sorted(pairs)


def _crosses_existing(i, j, accepted_pairs):
    """Return True if (i, j) would cross any previously accepted pair.

    A pair (a, b) with a < b crosses (i, j) iff exactly one endpoint of
    (a, b) lies strictly inside the open interval (i, j).
    """
    for a_plus1, b_plus1 in accepted_pairs:
        a, b = a_plus1 - 1, b_plus1 - 1
        inside_a = i < a < j
        inside_b = i < b < j
        if inside_a ^ inside_b:
            return True
    return False


def pairs_to_dbn(pairs, seq_len):
    """Convert pairs to dot-bracket notation."""
    dbn = ['.'] * seq_len
    for i, j in pairs:
        dbn[i - 1] = '('
        dbn[j - 1] = ')'
    return ''.join(dbn)


def get_encoder(model):
    """Extract the encoder from a Nuwa-RNA masked LM model."""
    if hasattr(model, 'bert'):
        return model.bert
    elif hasattr(model, 'model'):
        return model.model
    return model


def predict_ss_nvwarna(seq, model, tokenizer, device,
                       layer=None, head=None, threshold=0.0, min_dist=4,
                       allow_crossing=False):
    """
    Predict secondary structure using Nüwa-RNA attention (zero-shot).

    If `layer` and `head` are None, average across all layers and heads.
    Otherwise use the specified single (layer, head).

    With `allow_crossing=False` (the default) the decoded structure is
    nested and therefore round-trips through dot-bracket notation.
    """
    seq = seq.upper().replace('T', 'U')
    seq_len = len(seq)

    # The tokenizer handles any required U/T mapping internally.
    tokens = tokenizer(seq, return_tensors='pt').to(device)

    encoder = get_encoder(model)

    with torch.no_grad():
        outputs = encoder(
            input_ids=tokens['input_ids'],
            attention_mask=tokens.get('attention_mask'),
            output_attentions=True,
            return_dict=True,
        )

    # outputs.attentions: tuple of [1, num_heads, seq_len+2, seq_len+2], one per layer
    attentions = tuple(a[:, :, 1:-1, 1:-1].cpu() for a in outputs.attentions)

    if layer is None or head is None:
        # Stack all layers -> [num_layers, num_heads, L, L]; average over both
        all_attn = torch.stack([a[0] for a in attentions], dim=0)
        attn = all_attn.mean(dim=(0, 1))
    else:
        attn = attentions[layer][0, head]

    # Make symmetric
    attn = (attn + attn.T) / 2

    # Apply canonical constraint
    constraint = constraint_matrix(seq)
    attn = attn * constraint

    # Zero out near-diagonal
    for i in range(seq_len):
        for j in range(max(0, i - min_dist + 1), min(seq_len, i + min_dist)):
            attn[i, j] = 0

    pairs = greedy_pairs(
        attn, threshold=threshold, min_dist=min_dist,
        allow_crossing=allow_crossing,
    )
    dbn = pairs_to_dbn(pairs, seq_len)

    return dbn, pairs


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq', type=str, required=True)
    parser.add_argument('--ckpt', type=str, default='hunterkun/NvwaRNA-650M',
                        help='Hugging Face model ID or local checkpoint directory.')
    parser.add_argument('--layer', type=int, default=None,
                        help='Attention layer index (default: average over all layers)')
    parser.add_argument('--head', type=int, default=None,
                        help='Attention head index (default: average over all heads)')
    parser.add_argument('--threshold', type=float, default=0.0)
    parser.add_argument('--min_dist', type=int, default=4)
    parser.add_argument('--allow_crossing', action='store_true',
                        help='Allow crossing pairs (pseudoknots); the returned '
                             'single-level dot-bracket string may under-represent '
                             'the pair list.')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    tokenizer = AutoTokenizer.from_pretrained(
        args.ckpt,
        trust_remote_code=True,
    )
    model = AutoModelForMaskedLM.from_pretrained(
        args.ckpt,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    print('Nuwa-RNA model loaded (zero-shot)')

    seq = args.seq.upper().replace('T', 'U')
    dbn, pairs = predict_ss_nvwarna(
        seq, model, tokenizer, device,
        layer=args.layer, head=args.head,
        threshold=args.threshold, min_dist=args.min_dist,
        allow_crossing=args.allow_crossing,
    )

    print(f"Sequence:  {seq}")
    print(f"Predicted: {dbn}")
    print(f"Pairs ({len(pairs)}): {pairs}")
    mode = 'avg-all' if args.layer is None or args.head is None else f'L{args.layer}H{args.head}'
    print(f"Mode: {mode}, Threshold: {args.threshold}, MinDist: {args.min_dist}")
