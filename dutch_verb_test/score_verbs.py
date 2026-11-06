"""Score pilot Dutch verb candidates with the notebook's CharacterLSTM.
Only load checkpoints you created yourself: checkpoint loading uses pickle.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_items(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    required = {'item_id', 'lemma', 'verb_type', 'prompt', 'correct', 'present', 'overregularised'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f'CSV must contain {sorted(required)}')
    if len({r['item_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate item IDs')
    for r in rows:
        if not r['prompt'].endswith(' '):
            raise ValueError(f"Prompt must end in a space: {r['item_id']}")
        candidates = [r[k] for k in ('correct', 'present', 'overregularised') if r[k]]
        if len(set(candidates)) != len(candidates):
            raise ValueError(f"Duplicate candidate forms: {r['item_id']}")
        if r['verb_type'] == 'irregular' and not r['overregularised']:
            raise ValueError('Irregular verb needs an overregularised candidate')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--items', type=Path, required=True)
    p.add_argument('--checkpoints', type=Path)
    p.add_argument('--output', type=Path, default=Path('verb_results'))
    p.add_argument('--validate-only', action='store_true')
    p.add_argument('--trust-local-checkpoints', action='store_true')
    args = p.parse_args()
    items = read_items(args.items)
    print(f'Validated {len(items)} items, {len({r["lemma"] for r in items})} verbs.')
    if args.validate_only:
        return
    if not args.checkpoints or not args.trust_local_checkpoints:
        p.error('Supply --checkpoints and --trust-local-checkpoints for your own saved checkpoints.')

    import torch
    from torch import nn

    class CharacterLSTM(nn.Module):
        def __init__(self, vocab_size, embedding_dim=64, hidden_size=256,
                     num_layers=2, dropout=0.2, pad_id=0):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
            self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers,
                               dropout=dropout if num_layers > 1 else 0.0,
                               batch_first=True)
            self.output = nn.Linear(hidden_size, vocab_size)

        def forward(self, inputs):
            outputs, _ = self.lstm(self.embedding(inputs))
            return self.output(outputs)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths = sorted(args.checkpoints.glob('step_*.pt'))
    if not paths:
        raise ValueError('No step_*.pt checkpoints found')
    args.output.mkdir(parents=True, exist_ok=True)
    details, decisions = [], []

    for path in paths:
        # Notebook checkpoints include Python/NumPy RNG states, requiring full loading.
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        stoi = ckpt['stoi']
        config = ckpt['model_config']
        if config['vocab_size'] != len(stoi):
            raise ValueError('Vocabulary/config mismatch')
        model = CharacterLSTM(**config, pad_id=stoi['<PAD>']).to(device)
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        model.eval()

        @torch.no_grad()
        def score(prompt, candidate):
            # Score candidate + trailing space, conditional on BOS + full prompt.
            # Do not include prompt likelihood, EOS, or length normalisation.
            continuation = candidate + ' '
            unknown = sorted(set(prompt + continuation) - set(stoi))
            if unknown:
                raise ValueError(f'Unknown evaluation characters: {unknown}')
            prefix = [stoi['<BOS>']] + [stoi[c] for c in prompt]
            suffix = [stoi[c] for c in continuation]
            sequence = prefix + suffix
            x = torch.tensor([sequence[:-1]], dtype=torch.long, device=device)
            log_probs = model(x).log_softmax(dim=-1)[0]
            positions = torch.arange(len(prefix)-1, len(sequence)-1, device=device)
            targets = torch.tensor(suffix, dtype=torch.long, device=device)
            return log_probs[positions, targets].double().sum().item()

        for item in items:
            labels = [k for k in ('correct', 'present', 'overregularised') if item[k]]
            scores = [score(item['prompt'], item[k]) for k in labels]
            relative = torch.softmax(torch.tensor(scores, dtype=torch.float64), dim=0).tolist()
            best = max(scores)
            winners = [label for label, s in zip(labels, scores) if abs(s-best) <= 1e-8]
            winner = winners[0] if len(winners) == 1 else 'tie'
            base = {'checkpoint': path.name, 'step': ckpt['global_step'],
                    'epoch': ckpt['epoch'], 'item_id': item['item_id'],
                    'lemma': item['lemma'], 'verb_type': item['verb_type']}
            decisions.append({**base, 'winner': winner, 'correct_choice': int(winner == 'correct'),
                              'candidate_count': len(labels)})
            for label, logp, rel in zip(labels, scores, relative):
                details.append({**base, 'prompt': item['prompt'], 'candidate_type': label,
                                'candidate': item[label], 'log_probability': logp,
                                'relative_candidate_probability': rel})
        print(f"Scored {path.name} (epoch {ckpt['epoch']:.3f})")
        del model

    def write_csv(name, rows):
        with open(args.output / name, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv('candidate_scores.csv', details)
    write_csv('item_choices.csv', decisions)
    summaries = []
    for path in paths:
        for kind in ('regular', 'irregular'):
            subset = [r for r in decisions if r['checkpoint'] == path.name and r['verb_type'] == kind]
            if not subset:
                continue
            summaries.append({'checkpoint': path.name, 'step': subset[0]['step'],
                              'epoch': subset[0]['epoch'], 'verb_type': kind,
                              'items': len(subset),
                              'accuracy': sum(r['correct_choice'] for r in subset)/len(subset),
                              'present_rate': sum(r['winner']=='present' for r in subset)/len(subset),
                              'overregularised_rate': sum(r['winner']=='overregularised' for r in subset)/len(subset),
                              'tie_rate': sum(r['winner']=='tie' for r in subset)/len(subset)})
    write_csv('summary.csv', summaries)
    metadata = {'test_sha256': hashlib.sha256(args.items.read_bytes()).hexdigest(),
                'torch_version': str(torch.__version__), 'device': str(device),
                'scoring': 'sum log P(candidate characters + trailing space | BOS + prompt)',
                'status': 'constructed pilot; not a validated final test',
                'checkpoints': [str(p.resolve()) for p in paths]}
    (args.output/'evaluation_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Results saved to', args.output.resolve())


if __name__ == '__main__':
    main()
