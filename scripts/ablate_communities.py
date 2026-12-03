"""PLAN step 5: ablate a Goodfire community (its main-span members) and measure how much of the effect on the clean
top-1 token's logit comes back, and from where.

Per (community, prompt), at the target (last) position only, as in Goodfire's span-local necessity test:
  1. Clean pass. t = our clean top-1 token. With the final RMSNorm scale s, logit_t = s * u . r, u = g * W_U[t], and
     the final residual r = embedding + sum of head outputs + sum of neuron outputs, so logit_t splits exactly into
     one term per source.
  2. Set the main-span members' activations to zero / their mean over the run's prompts / their value on another
     prompt, rerun.
  3. direct = change in logit_t if only the ablated members' outputs changed (everything else and s at clean values).
     came_back_frac = (logit_abl - (logit_clean + direct)) / (-direct): 0 = nothing comes back, 1 = all of it.
     The actual change splits exactly into: ablated members, community members outside the main span (labelled
     first, whatever their rank), other neurons inside / outside the clean top-N by |contribution|, heads, embedding.
     Each group's change splits into a scale part, (ratio - 1) * c0, and a content part, c1 - ratio * c0.
  4. Also reported: KL(clean || ablated) over the full vocabulary (Goodfire's necessity, here per mode) and the
     ablated top-1 token.
"""

import argparse
import gzip
import json
import os
import time
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd"


def load_json(src):
    raw = urllib.request.urlopen(src).read() if src.startswith("http") else open(src, "rb").read()
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


def ablation_hooks(model, sets, pos):
    """sets: {layer: (idx tensor, values tensor)} -> forward pre-hooks on down_proj that overwrite those acts."""
    hs = []
    for l, (idx, val) in sets.items():
        def pre(mod, a, idx=idx, val=val):
            x = a[0].clone()
            x[0, pos, idx] = val.to(x.dtype)
            return (x,)
        hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre))
    return hs


@torch.no_grad()
def capture(model, ids, hooks=()):
    """Last-position pieces: embedding, per-layer head inputs to o_proj (z) and neuron acts, final residual, logits."""
    st = {"z": {}, "act": {}}
    m = model.model
    hs = list(hooks)
    hs.append(m.embed_tokens.register_forward_hook(lambda mod, a, o: st.__setitem__("emb", o[0, -1].float().clone())))
    for l, layer in enumerate(m.layers):
        hs.append(layer.self_attn.o_proj.register_forward_pre_hook(
            lambda mod, a, l=l: st["z"].__setitem__(l, a[0][0, -1].float().clone())))
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(
            lambda mod, a, l=l: st["act"].__setitem__(l, a[0][0, -1].float().clone())))
    hs.append(m.norm.register_forward_pre_hook(lambda mod, a: st.__setitem__("resid", a[0][0, -1].float().clone())))
    try:
        st["logits"] = model(ids, use_cache=False).logits[0, -1].float().clone()  # clone: don't keep all positions
    finally:
        for h in hs:
            h.remove()
    return st


def contributions(model, st, t):
    """Exact split of logit_t: emb (scalar), heads [L, H], neurons [L, d_mlp], plus scale s and recomputed total."""
    cfg = model.config
    nH = cfg.num_attention_heads
    dH = getattr(cfg, "head_dim", None) or cfg.hidden_size // nH
    norm = model.model.norm
    s = torch.rsqrt(st["resid"].pow(2).mean() + norm.variance_epsilon)
    u = s * norm.weight.float() * model.lm_head.weight[t].float()
    heads, neurons = [], []
    for l, layer in enumerate(model.model.layers):
        wo = layer.self_attn.o_proj.weight.float().T @ u           # [H * dH]
        heads.append((wo * st["z"][l]).view(nH, dH).sum(-1))
        neurons.append((layer.mlp.down_proj.weight.float().T @ u) * st["act"][l])
    out = {"emb": u @ st["emb"], "heads": torch.stack(heads), "neurons": torch.stack(neurons), "s": s.item()}
    out["total"] = out["emb"] + out["heads"].sum() + out["neurons"].sum()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="trl-internal-testing/tiny-LlamaForCausalLM-3.2")
    p.add_argument("--n-layers", type=int, default=None, help="random model from the config (tiny tests)")
    p.add_argument("--targets-file", required=True, help="targets_step2 with prefix ids (rebuild_prefixes extract)")
    p.add_argument("--community-src", default=f"{BASE}/communities", help="dir or URL holding <id>.json")
    p.add_argument("--layer-map", action="store_true", help="tiny tests: map layers/indices into the model")
    p.add_argument("--max-targets", type=int, default=None)
    p.add_argument("--n-prompts", type=int, default=5)
    p.add_argument("--modes", default="zero,mean,resample")
    p.add_argument("--topn", default="20,100")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    modes, topn = a.modes.split(","), [int(x) for x in a.topn.split(",")]

    if a.n_layers:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(a.model); cfg.num_hidden_layers = a.n_layers
        torch.manual_seed(0); model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    else:
        kw = {"device_map": a.device} if a.device.startswith("cuda") else {}
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, **kw)
    model = model.to(a.device).eval()
    tok = AutoTokenizer.from_pretrained(a.model)
    nL, dM = model.config.num_hidden_layers, model.config.intermediate_size
    dec = lambda i: tok.decode(int(i))
    W_down = [layer.mlp.down_proj.weight.float() for layer in model.model.layers]

    spec = json.load(open(a.targets_file))
    jobs = []
    for c in spec["communities"][:a.max_targets]:
        d = load_json(f"{a.community_src}/{c['community']}.json")
        span = set(d["main_span"]["layers"])
        allm = [(n["layer"], n["idx"]) for n in d["neurons"]]
        if a.layer_map:
            allm = [(l % nL, i % dM) for l, i in allm]
            span = {l % nL for l in span}
        inside = sorted({x for x in allm if x[0] in span})
        outside = sorted({x for x in allm if x[0] not in span} - set(inside))
        for q in c["prompts"][:a.n_prompts]:
            cands = [w["prefix_ids"] for w in q["where"] if w.get("tail_ok")]
            if not cands:
                continue
            ids = None
            for cand in cands:  # ambiguous texts: first candidate whose top-1 matches Goodfire's `b`
                t_ = torch.tensor([cand], device=a.device)
                st = capture(model, t_)
                ids = t_ if ids is None else ids
                if dec(st["logits"].argmax()) == q["b"][0][0]:
                    ids = t_
                    break
            jobs.append({"community": c["community"], "prompt_id": q["id"], "their_n": q["n"], "ids": ids,
                         "inside": inside, "outside": outside})
    print(f"{len(jobs)} jobs", flush=True)

    t0 = time.time()
    clean = [capture(model, j["ids"]) for j in jobs]
    mean_act = {l: torch.stack([st["act"][l] for st in clean]).mean(0) for l in range(nL)}
    g = torch.Generator().manual_seed(0)

    res = []
    for n, (job, st0) in enumerate(zip(jobs, clean)):
        t = int(st0["logits"].argmax())
        c0 = contributions(model, st0, t)
        S, O = job["inside"], job["outside"]
        mS = torch.zeros(nL, dM, dtype=torch.bool, device=a.device)
        mO = torch.zeros_like(mS)
        for l, j in S:
            mS[l, j] = True
        for l, j in O:
            mO[l, j] = True
        other = (n + 1 + int(torch.randint(0, max(1, len(jobs) - 1), (1,), generator=g))) % len(jobs)
        row = {"community": job["community"], "prompt_id": job["prompt_id"], "their_n": job["their_n"],
               "n_tokens": job["ids"].shape[1], "n_inside": len(S), "n_outside": len(O),
               "top1": dec(t), "logit_clean": st0["logits"][t].item(), "logit_recomputed": c0["total"].item(),
               "resample_from": jobs[other]["prompt_id"], "runs": []}
        absc = c0["neurons"].abs().masked_fill(mS | mO, -1.0).flatten()
        rank0 = torch.argsort(absc, descending=True)
        pos_in_clean = torch.empty_like(rank0)
        pos_in_clean[rank0] = torch.arange(len(rank0), device=rank0.device)
        tops = {}
        for N in topn:
            m = torch.zeros(nL * dM, dtype=torch.bool, device=a.device)
            m[rank0[:N]] = True
            tops[N] = m.view(nL, dM) & ~mS & ~mO
        for mode in modes:
            if mode == "zero":
                vals = [torch.zeros((), device=a.device) for _ in S]
            elif mode == "mean":
                vals = [mean_act[l][j] for l, j in S]
            else:
                vals = [clean[other]["act"][l][j] for l, j in S]
            sets = {}
            for (l, j), v in zip(S, vals):
                sets.setdefault(l, ([], []))
                sets[l][0].append(j); sets[l][1].append(v)
            sets = {l: (torch.tensor(ix, device=a.device), torch.stack(v)) for l, (ix, v) in sets.items()}
            st1 = capture(model, job["ids"], ablation_hooks(model, sets, -1))
            c1 = contributions(model, st1, t)
            # direct: only the ablated members' outputs change, clean scale
            u0 = c0["s"] * model.model.norm.weight.float() * model.lm_head.weight[t].float()
            direct = sum(((v - st0["act"][l][j]) * (W_down[l][:, j] @ u0)).item() for (l, j), v in zip(S, vals))
            ratio = c1["s"] / c0["s"]
            nr0, nr1 = c0["neurons"].double(), c1["neurons"].double()
            groups = {"ablated_members": mS, "community_outside_span": mO}
            for N in topn:
                groups[f"neurons_in_clean_top{N}"] = tops[N]
                groups[f"neurons_outside_clean_top{N}"] = ~tops[N] & ~mS & ~mO
            srcs = {k: (nr0[m].sum(), nr1[m].sum()) for k, m in groups.items()}
            srcs["heads"] = (c0["heads"].double().sum(), c1["heads"].double().sum())
            srcs["emb"] = (c0["emb"].double(), c1["emb"].double())
            l_abl = st1["logits"][t].item()
            change = l_abl - row["logit_clean"]
            lp0, lp1 = torch.log_softmax(st0["logits"], -1), torch.log_softmax(st1["logits"], -1)
            sign = 1.0 if direct < 0 else -1.0
            mov = ((nr1 - nr0) * sign).masked_fill(mS | mO, float("-inf")).flatten()
            row["runs"].append({
                "mode": mode, "logit_ablated": l_abl, "logit_ablated_recomputed": c1["total"].item(),
                "direct": direct, "actual_change": change, "came_back": direct - change,
                "came_back_frac": (change - direct) / (-direct) if abs(direct) > 1e-9 else None,
                "scale_ratio": ratio, "kl": (lp0.exp() * (lp0 - lp1)).sum().item(),
                "top1_ablated": dec(st1["logits"].argmax()),
                "change_by_source": {k: (y - x).item() for k, (x, y) in srcs.items()},
                "scale_part_by_source": {k: ((ratio - 1) * x).item() for k, (x, y) in srcs.items()},
                "content_part_by_source": {k: (y - ratio * x).item() for k, (x, y) in srcs.items()},
                # biggest compensating non-community neurons: layer, idx, change, clean contribution, clean rank
                "top_movers": [[int(ix // dM), int(ix % dM), (nr1 - nr0).flatten()[ix].item(),
                                nr0.flatten()[ix].item(), int(pos_in_clean[ix])]
                               for ix in torch.topk(mov, 5).indices.tolist()],
            })
        res.append(row)
        r = row["runs"][0]
        print(f"[{n + 1}/{len(jobs)}] {job['community']} {job['prompt_id']} {r['mode']}: logit {row['logit_clean']:.2f}"
              f" -> {r['logit_ablated']:.2f} (direct {r['direct']:.2f}), came_back_frac {r['came_back_frac']}, "
              f"kl {r['kl']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"args": vars(a), "seconds": time.time() - t0, "rows": res}, open(f"{a.out}/results.json", "w"))
    print(f"done: {len(res)} rows in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
