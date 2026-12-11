"""Pretrain the mini protein language model.

    python train.py              # encoder: masked language modelling   -> data/encoder.pt
    python train.py --causal     # decoder: next-token prediction       -> data/decoder.pt

Runs on CUDA, Apple MPS or CPU. Needs data/corpus.tsv (see fetch_data.py).
"""
import argparse
import json
import math
import pathlib
import random
import time

import torch
import torch.nn.functional as F

from model import AMINO, CLS, CYTO, MASK, MEMB, PAD, SPECIALS, VOCAB, MiniProteinLM, encode

HERE = pathlib.Path(__file__).parent
TAG = {"cyto": CYTO, "memb": MEMB}


def batch_ids(rows, causal, rng, device):
    seqs = []
    for label, seq in rows:
        # the decoder gets a control tag as its first token (10 % of the time: none)
        first = TAG[label] if causal and rng.random() > 0.1 else CLS
        seqs.append(encode(seq, first))
    T = max(map(len, seqs))
    return torch.tensor([s + [PAD] * (T - len(s)) for s in seqs], device=device)


def mlm_loss(model, ids):
    """Hide 15 % of the residues and ask the model to recover them (BERT recipe)."""
    is_residue = ids >= len(SPECIALS)
    chosen = is_residue & (torch.rand(ids.shape, device=ids.device) < 0.15)
    r = torch.rand(ids.shape, device=ids.device)
    inp = ids.clone()
    inp[chosen & (r < 0.8)] = MASK  # 80 %: <mask>
    swap = chosen & (r >= 0.8) & (r < 0.9)  # 10 %: a random amino acid, 10 %: unchanged
    inp[swap] = torch.randint(len(SPECIALS), len(VOCAB), ids.shape, device=ids.device)[swap]
    logits = model(inp)[0]
    return F.cross_entropy(logits[chosen], ids[chosen])


def causal_loss(model, ids):
    """Predict every token from the tokens on its left."""
    logits = model(ids[:, :-1])[0]
    return F.cross_entropy(logits.reshape(-1, len(VOCAB)), ids[:, 1:].reshape(-1), ignore_index=PAD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows = [line.split("\t") for line in (HERE / "data" / "corpus.tsv").read_text().splitlines()]
    n_val = 2000
    val, train = rows[:n_val], rows[n_val:]

    # reference point: a "model" that only knows how frequent each amino acid is
    counts = torch.tensor([sum(s.count(a) for _, s in train) for a in AMINO], dtype=torch.float)
    p = counts / counts.sum()
    unigram_ppl = math.exp(-(p * p.log()).sum())

    model = MiniProteinLM(causal=args.causal).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    name = "decoder" if args.causal else "encoder"
    print(f"{name}: {n_params:,} parameters on {device}; {len(train):,} training sequences")
    loss_fn = causal_loss if args.causal else mlm_loss
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = 300
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))
    )

    def validate():
        model.eval()
        torch.manual_seed(1234)  # same masks at every validation, so the numbers are comparable
        losses = []
        with torch.no_grad():
            for i in range(0, n_val, 250):
                losses.append(loss_fn(model, batch_ids(val[i : i + 250], args.causal, random.Random(i), device)).item())
        model.train()
        return sum(losses) / len(losses)

    history, t0 = [], time.time()
    for step in range(args.steps + 1):
        if step % 500 == 0:
            v = validate()
            history.append({"step": step, "val_loss": v, "val_ppl": math.exp(v)})
            print(f"step {step:5d}  val loss {v:.3f}  perplexity {math.exp(v):5.2f}  "
                  f"(unigram {unigram_ppl:.2f}, uniform 20.00)  {time.time() - t0:5.0f}s", flush=True)
            torch.manual_seed(args.seed + step + 1)
        if step == args.steps:
            break
        loss = loss_fn(model, batch_ids(rng.sample(train, args.batch), args.causal, rng, device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    torch.save(model.state_dict(), HERE / "data" / f"{name}.pt")
    (HERE / "data" / f"{name}_history.json").write_text(json.dumps(
        {"params": n_params, "steps": args.steps, "batch": args.batch, "train_sequences": len(train),
         "unigram_ppl": unigram_ppl, "history": history, "seconds": time.time() - t0}))
    print("saved", name)


if __name__ == "__main__":
    main()
