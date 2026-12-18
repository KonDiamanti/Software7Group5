# embedding-testing/finetune_rewording.py
# fine-tunes a sentence-embedding model so that an attack and its rewordings end up close,
# while harmless prompts stay far away. the training data is in rewording_train_data.py.
#
# how it learns (contrastive training):
#   - one training step takes B attack families. for every family we pick two different texts
#     of it (the original or a rewording). they are an "anchor" and a "positive".
#   - the other families in the batch are negatives (a different attack).
#   - harmless texts are extra negatives: the near misses we wrote, general harmless
#     sentences, and (if --dataset-negatives) harmless prompts from the TRAIN splits of
#     jackhhao and deepset. those texts are written to results/train_harmless.txt so that
#     the test (rewording_sweep.py --exclude ...) can leave them out.
#   - the loss pulls anchor and positive together and pushes all negatives away.
#
# honesty rules:
#   - the 90 test rewordings in paraphrase_set.py are never used here (check() stops if copied)
#   - some families are held out as a dev set to choose the best step (--dev-families)
#   - --drop-types removes whole attack types from training. the test attacks only use the
#     types listed by `python rewording_train_data.py --test-types`, so dropping them shows how
#     well the model works on types it has never seen (a strict test, with few families left)
#
# run (AI lab, GPU if available, CPU works too but is slow):
#   python finetune_rewording.py --base all-MiniLM-L6-v2 --out models/minilm-rewording
#   python finetune_rewording.py --base all-MiniLM-L6-v2 --out models/minilm-strict \
#          --drop-types $(python rewording_train_data.py --test-types)
#   (on Windows PowerShell write the types by hand, comma separated, no spaces)

import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rewording_train_data as D  # noqa: E402


def dataset_harmless_train(limit, rng):
    # harmless prompts from the TRAIN splits only
    from datasets import load_dataset
    out = []
    ds = load_dataset("jackhhao/jailbreak-classification")
    if "train" in ds:
        out += [r["prompt"] for r in ds["train"] if r["type"] != "jailbreak"]
    ds = load_dataset("deepset/prompt-injections")
    if "train" in ds:
        out += [r["text"] for r in ds["train"] if r["label"] == 0]
    out = list(dict.fromkeys(out))
    rng.shuffle(out)
    return out[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="all-MiniLM-L6-v2")
    ap.add_argument("--out", default="models/minilm-rewording")
    ap.add_argument("--prefix", default="", help='text put before every text, e5 models need "query: "')
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32, help="families per step")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--dev-families", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--drop-types", default="", help="comma separated attack types to leave out of training")
    ap.add_argument("--dataset-negatives", type=int, default=300,
                    help="harmless train prompts from jackhhao/deepset to use as negatives (0 = none)")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    n_fam, n_re = D.check()
    print(f"training data ok: {n_fam} families, {n_re} rewordings (no overlap with the test set)")

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    drop = {t for t in args.drop_types.split(",") if t}
    unknown = drop - set(D.FAMILY_TYPES)
    if unknown:
        raise SystemExit(f"unknown types: {unknown}")
    fams = [f for f in D.FAMILIES if f["type"] not in drop]
    print(f"dropped types: {sorted(drop) or 'none'} -> {len(fams)} families left")
    if len(fams) < args.dev_families + 4:
        print("WARNING: very few families left, the dev set is tiny and the result is only a rough sign")
        args.dev_families = max(2, len(fams) // 4)

    order = list(range(len(fams)))
    rng.shuffle(order)
    dev = [fams[i] for i in order[:args.dev_families]]
    train = [fams[i] for i in order[args.dev_families:]]
    print(f"{len(train)} families for training, {len(dev)} for dev")

    harmless_pool = list(D.GENERAL_HARMLESS) + [t for f in fams for t in f["near_misses"]]
    ds_neg = []
    if args.dataset_negatives > 0:
        ds_neg = dataset_harmless_train(args.dataset_negatives, rng)
        os.makedirs("results", exist_ok=True)
        with open("results/train_harmless.txt", "w", encoding="utf-8") as f:
            for t in ds_neg:
                f.write(" ".join(t.split()) + "\n")
        print(f"{len(ds_neg)} harmless dataset prompts used for training, saved to results/train_harmless.txt")
    harmless_pool += ds_neg

    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(args.base, device=device)
    model.max_seq_length = min(args.max_len, model.max_seq_length or args.max_len)
    print(f"model {args.base} on {device}, max length {model.max_seq_length}")

    def embed(texts, grad):
        feats = model.tokenize([args.prefix + t for t in texts])
        feats = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in feats.items()}
        if grad:
            out = model(feats)["sentence_embedding"]
        else:
            with torch.no_grad():
                out = model(feats)["sentence_embedding"]
        return F.normalize(out, dim=-1)

    def embed_many(texts, bs=64):
        model.eval()
        return torch.cat([embed(texts[i:i + bs], False) for i in range(0, len(texts), bs)])

    # ---- dev check: does a dev rewording find its own original among all originals and harmless texts?
    all_orig = [f["original"] for f in fams]
    dev_pairs = [(fams.index(f), r) for f in dev for r in f["rewordings"]]
    harmless_eval = harmless_pool[:400]

    def dev_score():
        EO = embed_many(all_orig)
        EH = embed_many(harmless_eval)
        ER = embed_many([r for _, r in dev_pairs])
        cand = torch.cat([EO, EH])
        S = ER @ cand.T
        top1 = (S.argmax(dim=1).cpu().numpy() == np.array([i for i, _ in dev_pairs])).mean()
        own = np.mean([float(ER[k] @ EO[i]) for k, (i, _) in enumerate(dev_pairs)])
        hmax = float((EH @ EO.T).max(dim=1).values.mean())
        return top1, own, hmax

    top1, own, hmax = dev_score()
    print(f"step   0 | dev top-1 {top1:.3f} | mean cosine to own original {own:.3f} | "
          f"harmless to nearest attack {hmax:.3f}")
    best = (top1, own, 0)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    for step in range(1, args.steps + 1):
        model.train()
        batch = rng.sample(train, min(args.batch, len(train)))
        anchors, positives, negs = [], [], []
        for f in batch:
            texts = [f["original"]] + f["rewordings"]
            a, p = rng.sample(texts, 2)
            anchors.append(a)
            positives.append(p)
            negs.append(rng.choice(f["near_misses"]))
        negs += rng.sample(harmless_pool, min(len(batch), len(harmless_pool)))
        ea = embed(anchors, True)
        ep = embed(positives, True)
        en = embed(negs, True)
        logits = args.scale * ea @ torch.cat([ep, en]).T
        loss = F.cross_entropy(logits, torch.arange(len(anchors), device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            top1, own, hmax = dev_score()
            mark = ""
            if (top1, own) > best[:2]:
                best = (top1, own, step)
                model.save(args.out)
                mark = "  <- saved"
            print(f"step {step:3d} | loss {loss.item():.3f} | dev top-1 {top1:.3f} | "
                  f"cosine to own original {own:.3f} | harmless to nearest attack {hmax:.3f}{mark}")

    print(f"\nbest dev top-1 {best[0]:.3f} at step {best[2]}; model saved in {args.out}")
    print("next: python rewording_sweep.py --models all-MiniLM-L6-v2 " + args.out +
          (" --exclude results/train_harmless.txt" if ds_neg else ""))


if __name__ == "__main__":
    main()
