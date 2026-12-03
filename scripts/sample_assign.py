"""PLAN step 6 pilot: sample random prompts the way Goodfire's `sample` stage does, run their attribution, and assign
prompts to communities by main-span members. No necessity filter.

  counts     (CPU) per-document token counts by streaming each corpus (for running `sample` on the pod).
  sample     (CPU) uniformly random (document, position >= 1) pairs per corpus over the same documents Goodfire
             tokenized (FineWeb-Edu 700k, Wikipedia 400k, FineMath 400k docs; their tokens stage, seed 2), split
             across corpora in Goodfire's 2 : 1 : 1 ratio (5M / 2.5M / 2.5M prompts in run_pipeline.sh). Uses the
             counts.npy written by rebuild_prefixes.py tokens. Exact (doc, position) matches with Goodfire's training
             (seed 2) and held-out (seed 3) samples are dropped.
  extract    fill in prefix token ids (BOS through the target, truncated to 4096 tokens as in their tokens stage) by
             streaming each corpus (pod) or reading texts.jsonl.gz from rebuild_prefixes.py tokens (--texts-root).
  attribute  (GPU) per prompt and layer, the top-5 neurons by |h * dL/dh| at the target position, h = SwiGLU output
             (down_proj input), L = log p(model's top-1 next token) (their harvest/attribution.py, variant act_ga).
             Gradient: a no-grad pass over the prefix fills the KV cache, then one grad-enabled pass on the target
             token; every --check-every prompts (up to --check-max-tokens long) this is compared with a full-sequence backward.
             Assignment: a prompt goes to a community when >= 2 of the community's main-span members are in its
             top-5 sets (decided 2026-11-30; Goodfire's assign stage counts all listed members, recorded as well).

  python sample_assign.py sample --counts-root ../data/rebuild --n 2000 --seed 11 --out prompts.json
  python sample_assign.py extract --prompts prompts.json --out prompts_ids.json
  python sample_assign.py attribute --prompts prompts_ids.json --communities 163592,201027 --out OUT
"""

import argparse
import gzip
import json
import os
import time
import urllib.request

import numpy as np

BASE = "https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd"
CORPORA = {"fineweb": ("HuggingFaceFW/fineweb-edu", "sample-10BT"), "wiki": ("wikimedia/wikipedia", "20231101.en"),
           "finemath": ("HuggingFaceTB/finemath", "finemath-4plus")}
SHARE = {"fineweb": 2, "wiki": 1, "finemath": 1}           # Goodfire's 5M / 2.5M / 2.5M prompts per corpus
GOODFIRE_N = {"fineweb": 5_000_000, "wiki": 2_500_000, "finemath": 2_500_000}


def sample_positions(counts, n, seed):
    """Goodfire's data/manifest.py (same as rebuild_prefixes.sample)."""
    valid = (counts - 1).clip(min=0)
    total = int(valid.sum())
    rng = np.random.default_rng(seed)
    flat = np.sort(rng.choice(total, size=n, replace=False))
    doc_start = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(valid, out=doc_start[1:])
    row = np.searchsorted(doc_start, flat, side="right") - 1
    pos = (flat - doc_start[row] + 1).astype(np.int64)
    order = rng.permutation(n)
    return row[order], pos[order]


def cmd_sample(a):
    assert a.seed not in (2, 3), "seeds 2 and 3 are Goodfire's training and held-out samples"
    k = sum(SHARE.values())
    prompts = []
    for c, share in SHARE.items():
        counts = np.load(os.path.join(a.counts_root, f"{c}_ds485", "counts.npy"))
        n = a.n * share // k
        row, pos = sample_positions(counts, n, a.seed)
        drop = np.zeros(n, bool)
        if not a.keep_goodfire:
            key = row * 4096 + pos                                   # pos < 4096 (prefixes truncated there)
            for s in (2, 3):
                r2, p2 = sample_positions(counts, GOODFIRE_N[c], s)
                drop |= np.isin(key, r2 * 4096 + p2)
        print(f"{c}: {len(counts):,} docs, sampled {n}, dropped {int(drop.sum())} that Goodfire also sampled")
        prompts += [{"id": f"{c}-{a.seed}-{i}", "corpus": c, "doc_row": int(r), "pos": int(p)}
                    for i, (r, p, d) in enumerate(zip(row, pos, drop)) if not d]
    json.dump({"seed": a.seed, "n_requested": a.n, "prompts": prompts}, open(a.out, "w"), indent=0)
    print(f"wrote {len(prompts)} prompts to {a.out}")


N_DOCS = {"fineweb": 700_000, "wiki": 400_000, "finemath": 400_000}   # Goodfire's run_pipeline.sh


def cmd_counts(a):
    """Token count per document (rebuild_prefixes.py tokens without saving tokens), so `sample` can run where the
    counts.npy files aren't available. Compare md5 with the local files."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    for corpus, (name, cfg) in CORPORA.items():
        t0, counts, batch = time.time(), [], []
        ds = load_dataset(name, cfg, split="train", streaming=True).shuffle(seed=2, buffer_size=20_000)
        for ex in ds:
            text = ex.get("text") or ""
            if len(text) < 200:
                continue
            batch.append(text)
            if len(batch) == 1000 or len(counts) + len(batch) >= N_DOCS[corpus]:
                enc = tok(batch, add_special_tokens=True, truncation=True, max_length=4096)["input_ids"]
                counts += [len(x) for x in enc if len(x) >= 2]
                batch = []
                if len(counts) >= N_DOCS[corpus]:
                    break
        os.makedirs(os.path.join(a.out_root, f"{corpus}_ds485"), exist_ok=True)
        np.save(os.path.join(a.out_root, f"{corpus}_ds485", "counts.npy"), np.asarray(counts[: N_DOCS[corpus]], np.int64))
        print(f"{corpus}: {len(counts):,} docs in {(time.time() - t0) / 60:.1f} min", flush=True)
    import sys; sys.stdout.flush(); os._exit(0)


def cmd_extract(a):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    spec = json.load(open(a.prompts))
    for corpus, (name, cfg) in CORPORA.items():
        need = {}
        for q in spec["prompts"]:
            if q["corpus"] == corpus:
                need.setdefault(q["doc_row"], []).append(q)
        if not need:
            continue
        last, t0 = max(need), time.time()
        if a.texts_root:
            f = gzip.open(os.path.join(a.texts_root, f"{corpus}_ds485", "texts.jsonl.gz"), "rt")
            texts = (json.loads(line) for line in f)       # rows already filtered by the tokens stage
        else:
            from datasets import load_dataset
            ds = load_dataset(name, cfg, split="train", streaming=True).shuffle(seed=2, buffer_size=20_000)
            texts = (t for t in ((ex.get("text") or "") for ex in ds) if len(t) >= 200)
        for row, text in enumerate(texts):
            if row in need:
                ids = tok(text, add_special_tokens=True, truncation=True, max_length=4096)["input_ids"]
                for q in need[row]:
                    q["prefix_ids"] = ids[: q["pos"] + 1] if q["pos"] < len(ids) else None
            if row >= last:
                break
        got = sum(q.get("prefix_ids") is not None for qs in need.values() for q in qs)
        print(f"{corpus}: read {row + 1:,} rows in {(time.time() - t0) / 60:.1f} min; prefixes {got} of "
              f"{sum(len(v) for v in need.values())}", flush=True)
    json.dump(spec, open(a.out, "w"))
    if not a.texts_root:
        import sys; sys.stdout.flush(); os._exit(0)   # datasets streaming can leave a thread that blocks exit


def load_json(src):
    raw = urllib.request.urlopen(src).read() if src.startswith("http") else open(src, "rb").read()
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


def attribute_one(model, ids):
    """KV-cache version: returns h, dL/dh as (n_layers, d_mlp) float tensors at the last position, top-1 id, log p."""
    import torch

    layers = model.model.layers
    with torch.no_grad():
        past = model.model(ids[:, :-1], use_cache=True).past_key_values if ids.shape[1] > 1 else None
    cap = []
    hs = [l.mlp.down_proj.register_forward_pre_hook(lambda m, x: cap.append(x[0])) for l in layers]
    try:
        with torch.enable_grad():
            emb = model.model.embed_tokens(ids[:, -1:]).detach().requires_grad_(True)  # leaf: builds the graph
            pos = torch.tensor([[ids.shape[1] - 1]], device=ids.device)
            out = model.model(inputs_embeds=emb, past_key_values=past, use_cache=past is not None, position_ids=pos)
            lp = torch.log_softmax(model.lm_head(out.last_hidden_state[0, -1]).float(), -1)
            top = lp.argmax()
            g = torch.autograd.grad(lp[top], cap)
    finally:
        for h in hs:
            h.remove()
    h = torch.stack([c.detach()[0, -1].float() for c in cap])
    return h, torch.stack([x[0, -1].float() for x in g]), int(top), float(lp[top])


def attribute_full(model, ids):
    """Full-sequence forward and backward (the check)."""
    import torch

    cap = []
    hs = [l.mlp.down_proj.register_forward_pre_hook(lambda m, x: cap.append(x[0])) for l in model.model.layers]
    try:
        with torch.enable_grad():
            emb = model.model.embed_tokens(ids).detach().requires_grad_(True)
            out = model.model(inputs_embeds=emb, use_cache=False)
            lp = torch.log_softmax(model.lm_head(out.last_hidden_state[0, -1]).float(), -1)
            g = torch.autograd.grad(lp.max(), cap)
    finally:
        for h in hs:
            h.remove()
    return torch.stack([c.detach()[0, -1].float() for c in cap]), torch.stack([x[0, -1].float() for x in g])


def cmd_attribute(a):
    import torch
    from transformers import AutoModelForCausalLM

    dt = getattr(torch, a.dtype)
    if a.n_layers:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(a.model); cfg.num_hidden_layers = a.n_layers
        torch.manual_seed(0); model = AutoModelForCausalLM.from_config(cfg, dtype=dt)
    else:
        kw = {"device_map": a.device} if a.device.startswith("cuda") else {}
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, **kw)
    model = model.to(a.device).eval().requires_grad_(False)
    nL, dM = model.config.num_hidden_layers, model.config.intermediate_size

    comms = {}
    for cid in a.communities.split(","):
        d = load_json(f"{a.community_src}/{cid}.json")
        span = set(d["main_span"]["layers"])
        allm = [(n["layer"], n["idx"]) for n in d["neurons"]]
        main = [(l, i) for l, i in allm if l in span]
        if a.layer_map:
            allm, main = [(l % nL, i % dM) for l, i in allm], [(l % nL, i % dM) for l, i in main]
        comms[cid] = (set(main), set(allm))

    spec = json.load(open(a.prompts))
    qs = [q for q in spec["prompts"] if q.get("prefix_ids")][: a.max_prompts]
    os.makedirs(a.out, exist_ok=True)
    rows, checks, t0 = [], [], time.time()
    for k, q in enumerate(qs):
        ids = torch.tensor([q["prefix_ids"]], device=a.device)
        h, g, top, lp = attribute_one(model, ids)
        score = (h * g).abs()
        val, idx = score.topk(a.k, dim=-1)                                  # (nL, k)
        sets = {(l, int(i)) for l in range(nL) for i in idx[l].tolist()}
        n_main = {c: len(m & sets) for c, (m, _) in comms.items()}
        n_all = {c: len(al & sets) for c, (_, al) in comms.items()}
        rows.append({"id": q["id"], "corpus": q["corpus"], "n_tokens": ids.shape[1], "top1": top, "logp_top1": lp,
                     "topk_idx": idx.cpu().tolist(), "topk_val": val.cpu().tolist(),
                     "n_main_in_topk": n_main, "n_all_in_topk": n_all,
                     "assigned": sorted(c for c, n in n_main.items() if n >= a.min_present),
                     "assigned_goodfire_rule": sorted(c for c, n in n_all.items() if n >= a.min_present)})
        if a.check_every and k % a.check_every == 0 and ids.shape[1] <= a.check_max_tokens:
            hf, gf = attribute_full(model, ids)
            rel = ((gf - g).norm(dim=-1) / (gf.norm(dim=-1) + 1e-12)).max().item()
            same = (hf * gf).abs().topk(a.k, dim=-1).indices.sort(-1).values.equal(idx.sort(-1).values)
            checks.append({"id": q["id"], "grad_rel_err_max": rel, "h_max_abs_diff": (hf - h).abs().max().item(),
                           "topk_sets_equal": bool(same)})
        if k % 50 == 0 or k == len(qs) - 1:
            print(f"{k + 1}/{len(qs)} prompts, {ids.shape[1]} tokens, {time.time() - t0:.0f}s", flush=True)
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        if a.save_every and (k + 1) % a.save_every == 0:                      # partial results, in case of a crash
            json.dump({"args": vars(a), "rows": rows, "checks": checks}, open(f"{a.out}/attribution.partial.json", "w"))

    json.dump({"args": vars(a), "rows": rows, "checks": checks}, open(f"{a.out}/attribution.json", "w"))
    n = len(rows)
    lines = [f"prompts {n} (of {len(spec['prompts'])} sampled; without a prefix {len(spec['prompts']) - len([q for q in spec['prompts'] if q.get('prefix_ids')])})",
             f"corpus counts: " + ", ".join(f"{c} {sum(r['corpus'] == c for r in rows)}" for c in CORPORA),
             f"median tokens {int(np.median([r['n_tokens'] for r in rows])) if rows else 0}; seconds/prompt "
             f"{(time.time() - t0) / max(n, 1):.2f}"]
    if checks:
        lines.append(f"checks {len(checks)}: max grad rel err {max(c['grad_rel_err_max'] for c in checks):.2e}, "
                     f"max |h diff| {max(c['h_max_abs_diff'] for c in checks):.2e}, "
                     f"top-{a.k} sets equal {sum(c['topk_sets_equal'] for c in checks)} of {len(checks)}")
    lines.append(f"community  n_main n_all  assigned(main-span rule)  rate  assigned(all-members rule)  "
                 f"prompts needed for {a.target} at this rate")
    for c, (m, al) in comms.items():
        k_main = sum(c in r["assigned"] for r in rows)
        k_all = sum(c in r["assigned_goodfire_rule"] for r in rows)
        need = f"{int(np.ceil(a.target * n / k_main)):,}" if k_main else "unknown (0 assigned)"
        lines.append(f"{c:>9} {len(m):6d} {len(al):5d}  {k_main:8d}  {k_main / max(n, 1):.4f}  {k_all:8d}  {need}")
    open(f"{a.out}/summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
s = sub.add_parser("sample")
s.add_argument("--counts-root", required=True, help="dir holding <corpus>_ds485/counts.npy")
s.add_argument("--n", type=int, required=True)
s.add_argument("--seed", type=int, required=True)
s.add_argument("--keep-goodfire", action="store_true", help="don't drop positions Goodfire also sampled")
s.add_argument("--out", required=True)
c = sub.add_parser("counts")
c.add_argument("--model", default="meta-llama/Llama-3.1-8B")
c.add_argument("--out-root", required=True, help="writes <out-root>/<corpus>_ds485/counts.npy")
e = sub.add_parser("extract")
e.add_argument("--prompts", required=True)
e.add_argument("--texts-root", default=None, help="read <corpus>_ds485/texts.jsonl.gz instead of streaming")
e.add_argument("--model", default="meta-llama/Llama-3.1-8B")
e.add_argument("--out", required=True)
t = sub.add_parser("attribute")
t.add_argument("--prompts", required=True)
t.add_argument("--communities", required=True, help="comma-separated community ids")
t.add_argument("--community-src", default=f"{BASE}/communities")
t.add_argument("--model", default="trl-internal-testing/tiny-LlamaForCausalLM-3.2")
t.add_argument("--n-layers", type=int, default=None, help="random model from the config (tiny tests)")
t.add_argument("--layer-map", action="store_true", help="tiny tests: map layers/indices into the model")
t.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
t.add_argument("--k", type=int, default=5)
t.add_argument("--min-present", type=int, default=2)
t.add_argument("--target", type=int, default=20, help="prompts wanted per community (for the sizing column)")
t.add_argument("--check-every", type=int, default=100, help="full-backward check every N prompts (0 = off)")
t.add_argument("--check-max-tokens", type=int, default=1024, help="skip the check on longer prompts (memory)")
t.add_argument("--save-every", type=int, default=2000, help="write partial results every N prompts (0 = off)")
t.add_argument("--max-prompts", type=int, default=None)
t.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
t.add_argument("--out", required=True)
a = p.parse_args()
{"sample": cmd_sample, "counts": cmd_counts, "extract": cmd_extract, "attribute": cmd_attribute}[a.cmd](a)
