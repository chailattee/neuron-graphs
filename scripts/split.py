"""Exact input split for one MLP neuron in a Llama model (PLAN step 1).

At position t, neuron i of layer L has pre-activations
  gate_i = W_gate[i] . (w * s * r),  up_i = W_up[i] . (w * s * r)
where r is the residual entering layer L's MLP, w the post-attention RMSNorm weight and
s = rsqrt(mean(r^2) + eps). With s held at its actual value this is linear in r, and
  r = embedding + sum_{l<=L} sum_heads attn_{l,h} + sum_{l<L} sum_j act_{l,j} W_down_l[:, j]
so each pre-activation splits exactly into embedding, per-head attention and per-neuron terms.

Readers: the target's write act_{L,i} W_down_L[:, i] enters each later neuron's gate/up the same
way, with that layer's own RMSNorm scale held fixed (direct residual path only, not via attention).
"""

import argparse
import json
import os
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def capture(model, ids, pos=-1):
    """One forward pass; returns per-layer pieces at position `pos` (batch item 0)."""
    st = {k: {} for k in ["z", "act", "r", "gate", "up"]}
    hs = []

    def put(key, l, x):
        st[key][l] = x[0, pos].clone()

    m = model.model
    hs.append(m.embed_tokens.register_forward_hook(lambda mod, a, o: st.__setitem__("emb", o[0, pos].clone())))
    for l, layer in enumerate(m.layers):
        hs.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda mod, a, l=l: put("z", l, a[0])))
        hs.append(layer.post_attention_layernorm.register_forward_pre_hook(lambda mod, a, l=l: put("r", l, a[0])))
        hs.append(layer.mlp.gate_proj.register_forward_hook(lambda mod, a, o, l=l: put("gate", l, o)))
        hs.append(layer.mlp.up_proj.register_forward_hook(lambda mod, a, o, l=l: put("up", l, o)))
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(lambda mod, a, l=l: put("act", l, a[0])))
    try:
        # keep only the last position's logits: full logits for a 4k-token prefix would be ~2 GB in fp32
        out = model(ids, logits_to_keep=1) if pos == -1 else model(ids)
        st["logits"] = out.logits[0, pos].float()
    finally:
        for h in hs:
            h.remove()
    return st


def read_dir(model, st, L, i, which):
    """Vector v with pre-activation = v . r (RMSNorm scale fixed at its actual value)."""
    layer = model.model.layers[L]
    ln = layer.post_attention_layernorm
    W = getattr(layer.mlp, f"{which}_proj").weight[i]
    r = st["r"][L]
    s = torch.rsqrt(r.pow(2).mean() + ln.variance_epsilon)
    return s * ln.weight * W


@torch.no_grad()
def split_inputs(model, st, L, i, which="gate"):
    """Contributions to neuron (L, i)'s `which` pre-activation.

    Returns emb (scalar), attn [L+1, n_heads], mlp [L, d_mlp], plus total, actual, recomputed.
    """
    cfg = model.config
    nH = cfg.num_attention_heads
    dH = getattr(cfg, "head_dim", None) or cfg.hidden_size // nH
    v = read_dir(model, st, L, i, which)
    emb = st["emb"] @ v
    attn = torch.stack([
        (st["z"][l].view(nH, dH) * (model.model.layers[l].self_attn.o_proj.weight.T @ v).view(nH, dH)).sum(-1)
        for l in range(L + 1)
    ])
    mlp = (torch.stack([st["act"][l] * (model.model.layers[l].mlp.down_proj.weight.T @ v) for l in range(L)])
           if L > 0 else torch.zeros(0, cfg.intermediate_size, dtype=v.dtype, device=v.device))
    total = emb.double() + attn.double().sum() + mlp.double().sum()  # fp64 accumulation over ~400k terms on 8B
    return {
        "emb": emb, "attn": attn, "mlp": mlp, "total": total,
        "actual": st[which][L][i],          # model's own gate_proj/up_proj output
        "recomputed": st["r"][L] @ v,       # v . r from the captured residual
        "resid_err": (st["emb"] + sum(model.model.layers[l].self_attn.o_proj.weight @ st["z"][l] for l in range(L + 1))
                      + sum(model.model.layers[l].mlp.down_proj.weight @ st["act"][l] for l in range(L))
                      - st["r"][L]).abs().max(),
    }


@torch.no_grad()
def readers(model, st, L, i, which="gate"):
    """First-order effect of neuron (L, i)'s write on every later neuron's `which` pre-activation: {l: [d_mlp]}."""
    write = st["act"][L][i] * model.model.layers[L].mlp.down_proj.weight[:, i]
    out = {}
    for l in range(L + 1, model.config.num_hidden_layers):
        layer = model.model.layers[l]
        ln = layer.post_attention_layernorm
        s = torch.rsqrt(st["r"][l].pow(2).mean() + ln.variance_epsilon)
        out[l] = getattr(layer.mlp, f"{which}_proj").weight @ (s * ln.weight * write)
    return out


def top_contributors(parts, k):
    """Top-k by |value| across embedding, heads and neurons, as (kind, layer, index, value)."""
    items = [("emb", -1, -1, parts["emb"].item())]
    a, m = parts["attn"], parts["mlp"]
    flat_a = a.flatten()
    for idx in torch.topk(flat_a.abs(), min(k, flat_a.numel())).indices.tolist():
        items.append(("head", idx // a.shape[1], idx % a.shape[1], flat_a[idx].item()))
    if m.numel():
        flat_m = m.flatten()
        for idx in torch.topk(flat_m.abs(), min(k, flat_m.numel())).indices.tolist():
            items.append(("neuron", idx // m.shape[1], idx % m.shape[1], flat_m[idx].item()))
    return sorted(items, key=lambda x: -abs(x[3]))[:k]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="trl-internal-testing/tiny-LlamaForCausalLM-3.2")
    p.add_argument("--n-layers", type=int, default=None,
                   help="build a randomly initialized model from the config with this many layers (seed 0)")
    p.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32")
    p.add_argument("--targets", default="random:8", help="'L.i,L.i,...' or 'random:N' (layers >= 1)")
    p.add_argument("--prompt", default="The quick brown fox jumps over the lazy dog because")
    p.add_argument("--targets-file", default=None, help="JSON from pick_targets.py; overrides --targets/--prompt")
    p.add_argument("--max-targets", type=int, default=None)
    p.add_argument("--n-prompts", type=int, default=5)
    p.add_argument("--pos", type=int, default=-1)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    dtype = {"fp32": torch.float32, "fp64": torch.float64}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.n_layers is not None:
        cfg = AutoConfig.from_pretrained(args.model)
        cfg.num_hidden_layers = args.n_layers
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
        # HF inits RMSNorm weights to 1; randomize so the check covers the weight term
        for mod in model.modules():
            if mod.__class__.__name__.endswith("RMSNorm"):
                mod.weight.data.uniform_(0.5, 1.5)
    else:
        # load straight onto the GPU so fp32 8B doesn't need ~32 GB of host RAM
        kw = {"device_map": args.device} if args.device.startswith("cuda") else {}
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, **kw)
    model = model.to(args.device).eval()
    cfg = model.config
    nL, dM = cfg.num_hidden_layers, cfg.intermediate_size

    jobs = []  # (label, prompt text, [(L, i), ...])
    if args.targets_file:
        spec = json.load(open(args.targets_file))
        for c in spec["communities"][:args.max_targets]:
            for q in c["prompts"][:args.n_prompts]:
                # full prefixes from rebuild_prefixes.py extract, when present (several if the text was ambiguous)
                cands = [w["prefix_ids"] for w in q.get("where", []) if w.get("tail_ok")]
                jobs.append({"community": c["community"], "prompt_id": q["id"], "text": q["text"],
                             "cands": cands, "b": q.get("b"), "targets": [tuple(c["target"])]})
    else:
        if args.targets.startswith("random:"):
            g = torch.Generator().manual_seed(0)
            n = int(args.targets.split(":")[1])
            targets = [(int(torch.randint(1, nL, (1,), generator=g)), int(torch.randint(0, dM, (1,), generator=g)))
                       for _ in range(n)]
        else:
            targets = [tuple(int(x) for x in t.split(".")) for t in args.targets.split(",")]
        jobs.append({"text": args.prompt, "targets": targets})

    res = {"model": args.model, "n_layers": nL, "dtype": args.dtype, "pos": args.pos, "runs": []}
    worst = {"sum_vs_actual_rel": 0.0, "sum_vs_recomputed_rel": 0.0, "resid_err": 0.0, "reader_consistency": 0.0}
    t0 = time.time()
    for job in jobs:
        run = {k: v for k, v in job.items() if k not in ("text", "targets", "cands", "b")}
        if job.get("cands"):
            want = job["b"][0][0] if job.get("b") else None
            chosen = None
            for ci, cand in enumerate(job["cands"]):
                ids = torch.tensor([cand], device=args.device)
                st = capture(model, ids, args.pos)
                top1 = tok.decode(int(st["logits"].argmax()))
                if chosen is None or top1 == want:
                    chosen = (ci, ids, st, top1)
                if top1 == want:
                    break
            ci, ids, st, top1 = chosen
            run.update(prefix="full", n_candidates=len(job["cands"]), chosen_candidate=ci)
        else:
            ids = tok(job["text"], return_tensors="pt").input_ids.to(args.device)
            st = capture(model, ids, args.pos)
            top1 = tok.decode(int(st["logits"].argmax()))
            run.update(prefix="released_text")
        probs = torch.softmax(st["logits"], -1)
        run.update(top1=top1, top1_p=probs.max().item())
        if job.get("b"):
            run.update(b_top1=job["b"][0][0], b_top1_p=job["b"][0][1], top1_matches_b=top1 == job["b"][0][0])
        run.update(n_tokens=ids.shape[1], last_token=tok.decode(ids[0, args.pos]), targets=[])
        for L, i in job["targets"]:
            entry = {"layer": L, "idx": i, "act": st["act"][L][i].item()}
            for which in ["gate", "up"]:
                parts = split_inputs(model, st, L, i, which)
                scale = parts["actual"].abs().item() + 1e-12
                e_act = (parts["total"] - parts["actual"]).abs().item()
                e_rec = (parts["total"] - parts["recomputed"]).abs().item()
                worst["sum_vs_actual_rel"] = max(worst["sum_vs_actual_rel"], e_act / scale)
                worst["sum_vs_recomputed_rel"] = max(worst["sum_vs_recomputed_rel"], e_rec / scale)
                worst["resid_err"] = max(worst["resid_err"], parts["resid_err"].item())
                rd = readers(model, st, L, i, which)
                # consistency: target's term in each reader's own input split equals the reader effect
                for l, vec in rd.items():
                    j = int(vec.abs().argmax())
                    own = split_inputs(model, st, l, j, which)["mlp"][L, i]
                    worst["reader_consistency"] = max(worst["reader_consistency"], (own - vec[j]).abs().item())
                reader_items = sorted(((l, j, vec[j].item()) for l, vec in rd.items()
                                       for j in torch.topk(vec.abs(), min(args.topk, dM)).indices.tolist()),
                                      key=lambda x: -abs(x[2]))[:args.topk]
                entry[which] = {
                    "actual": parts["actual"].item(), "sum": parts["total"].item(),
                    "abs_err_vs_actual": e_act, "abs_err_vs_recomputed": e_rec,
                    "by_source": {"emb": parts["emb"].item(),
                                  "attn_per_layer": parts["attn"].sum(-1).tolist(),
                                  "mlp_per_layer": parts["mlp"].sum(-1).tolist()},
                    "top_inputs": top_contributors(parts, args.topk),
                    "top_readers": reader_items,
                }
            run["targets"].append(entry)
        res["runs"].append(run)
    res["worst"] = worst
    res["seconds"] = time.time() - t0

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    m = [r["top1_matches_b"] for r in res["runs"] if "top1_matches_b" in r]
    worst["top1_matches_b"] = f"{sum(m)} of {len(m)}"
    print(json.dumps({"model": args.model, "n_layers": nL, "dtype": args.dtype, "n_prompts": len(jobs),
                      "seconds": round(res["seconds"], 2), **worst}))


if __name__ == "__main__":
    main()
