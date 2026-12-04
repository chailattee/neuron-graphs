"""PLAN step 6: ablate communities on prompts that were assigned without a necessity filter (sample_assign.py).

  means   per-neuron mean activation at the target (last) position over all sampled prompts (the mean-ablation
          values). Every neuron's mean is saved, not only community members'.
  ablate  per (community, assigned prompt), at the target position only, as in step 5 (ablate_communities.py):
          1. Clean pass. t = clean top-1 token; logit_t splits exactly into embedding, heads and neurons.
          2. Readers = neurons (not community members) ranked by the first-order effect of the main-span members'
             clean writes on their activation a = silu(g) * u (step 3's definition, summed over the members in
             earlier layers, each layer's RMSNorm scale at its clean value). Top --reader-n are readers.
          3. Set the main-span members' activations to zero / their mean from `means` / their value on another
             assigned prompt of the same community (resample), rerun.
          4. direct = change in logit_t if only the members' outputs changed. The actual change splits exactly into:
             ablated members, community members outside the main span, readers, non-readers inside / outside the
             clean top-N by |contribution| (already active vs. not), heads, embedding; each into an RMSNorm-scale
             part and a content part.
          5. KL(clean || ablated) per mode; necessity_pass = KL under zero ablation >= 0.7 (Goodfire's threshold).
          Each row also carries the prompt's number of main-span members in its top-5 sets (assigned.tsv).

  python ablate_step6.py means --prompts prompts_ids.json --out means.pt
  python ablate_step6.py ablate --prompts prompts_ids.json --assigned assigned.tsv --means means.pt --out OUT
"""

import argparse
import gzip
import json
import os
import time
import urllib.request

import torch
import torch.nn.functional as F

BASE = "https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd"
STEP6 = ("163592,201027,225483,225364,180900,228409,183515,216325,122510,205227,228771,89170,227186,206202,197918,"
         "194624,225930,162431")


def load_json(src):
    raw = urllib.request.urlopen(src).read() if src.startswith("http") else open(src, "rb").read()
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


def load_model(a, dtype=torch.float32):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    if a.n_layers:
        cfg = AutoConfig.from_pretrained(a.model); cfg.num_hidden_layers = a.n_layers
        torch.manual_seed(0); model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    else:
        kw = {"device_map": a.device} if a.device.startswith("cuda") else {}
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, **kw)
    return model.to(a.device).eval().requires_grad_(False), AutoTokenizer.from_pretrained(a.model)


def prompts_with_ids(path, max_prompts=None):
    qs = [q for q in json.load(open(path))["prompts"] if q.get("prefix_ids")]
    return qs[:max_prompts]


# ---------------------------------------------------------------------------------------------------------- means
@torch.no_grad()
def cmd_means(a):
    model, _ = load_model(a, getattr(torch, a.dtype))
    nL, dM = model.config.num_hidden_layers, model.config.intermediate_size
    acc = torch.zeros(nL, dM, dtype=torch.float64, device=a.device)
    cap = {}
    hs = [l.mlp.down_proj.register_forward_pre_hook(lambda m, x, l=k: cap.__setitem__(l, x[0][0, -1]))
          for k, l in enumerate(model.model.layers)]
    qs = prompts_with_ids(a.prompts, a.max_prompts)
    t0 = time.time()
    for k, q in enumerate(qs):
        model.model(torch.tensor([q["prefix_ids"]], device=a.device), use_cache=False)
        acc += torch.stack([cap[l] for l in range(nL)]).double()
        if k % 200 == 0 or k == len(qs) - 1:
            print(f"{k + 1}/{len(qs)} prompts, {len(q['prefix_ids'])} tokens, {time.time() - t0:.0f}s", flush=True)
        if a.save_every and (k + 1) % a.save_every == 0:
            torch.save({"sum": acc.cpu(), "n": k + 1, "dtype": a.dtype}, a.out + ".partial")
    for h in hs:
        h.remove()
    torch.save({"mean": (acc / len(qs)).float().cpu(), "n": len(qs), "dtype": a.dtype,
                "seconds": time.time() - t0}, a.out)
    print(f"done: {len(qs)} prompts in {time.time() - t0:.0f}s ({(time.time() - t0) / len(qs):.3f} s/prompt)")


# --------------------------------------------------------------------------------------------------------- ablate
def ablation_hooks(model, sets):
    hs = []
    for l, (idx, val) in sets.items():
        def pre(mod, x, idx=idx, val=val):
            y = x[0].clone()
            y[0, -1, idx] = val.to(y.dtype)
            return (y,)
        hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre))
    return hs


@torch.no_grad()
def capture(model, ids, hooks=()):
    """Last position: embedding, per-layer o_proj inputs (z), MLP inputs (r), gate, up, acts, final residual, logits."""
    st = {k: {} for k in ["z", "r", "gate", "up", "act"]}
    put = lambda key, l, x: st[key].__setitem__(l, x[0, -1].float().clone())
    m, hs = model.model, list(hooks)
    hs.append(m.embed_tokens.register_forward_hook(lambda mod, x, o: st.__setitem__("emb", o[0, -1].float().clone())))
    for l, layer in enumerate(m.layers):
        hs.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda mod, x, l=l: put("z", l, x[0])))
        hs.append(layer.post_attention_layernorm.register_forward_pre_hook(lambda mod, x, l=l: put("r", l, x[0])))
        hs.append(layer.mlp.gate_proj.register_forward_hook(lambda mod, x, o, l=l: put("gate", l, o)))
        hs.append(layer.mlp.up_proj.register_forward_hook(lambda mod, x, o, l=l: put("up", l, o)))
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(lambda mod, x, l=l: put("act", l, x[0])))
    hs.append(m.norm.register_forward_pre_hook(lambda mod, x: st.__setitem__("resid", x[0][0, -1].float().clone())))
    try:
        st["logits"] = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float().clone()
    finally:
        for h in hs:
            h.remove()
    for k in ["z", "r", "gate", "up", "act"]:
        st[k] = torch.stack([st[k][l] for l in range(len(m.layers))])
    return st


def to(st, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in st.items()}


def contributions(model, st, t):
    """Exact split of logit_t: emb (scalar), heads [L, H], neurons [L, d_mlp], scale s, recomputed total."""
    cfg = model.config
    nH = cfg.num_attention_heads
    dH = getattr(cfg, "head_dim", None) or cfg.hidden_size // nH
    norm = model.model.norm
    s = torch.rsqrt(st["resid"].pow(2).mean() + norm.variance_epsilon)
    u = s * norm.weight.float() * model.lm_head.weight[t].float()
    heads, neurons = [], []
    for l, layer in enumerate(model.model.layers):
        heads.append(((layer.self_attn.o_proj.weight.float().T @ u) * st["z"][l]).view(nH, dH).sum(-1))
        neurons.append((layer.mlp.down_proj.weight.float().T @ u) * st["act"][l])
    out = {"emb": u @ st["emb"], "heads": torch.stack(heads), "neurons": torch.stack(neurons), "s": s.item(), "u": u}
    out["total"] = out["emb"] + out["heads"].sum() + out["neurons"].sum()
    return out


def reader_effect(model, st, members):
    """First-order effect of the members' clean writes on every neuron's activation, [L, d_mlp] (0 where no member
    is in an earlier layer). Per later layer l: silu'(g) u * (W_gate r) + silu(g) * (W_up r), r = RMSNorm-scaled
    sum of the writes of members in layers < l, scale held at its clean value."""
    nL = model.config.num_hidden_layers
    eff = torch.zeros(nL, model.config.intermediate_size, device=st["act"].device)
    write = torch.zeros(model.config.hidden_size, device=st["act"].device)
    by_layer = {}
    for l, j in members:
        by_layer.setdefault(l, []).append(j)
    for l in range(nL):
        if write.abs().sum() > 0:
            layer = model.model.layers[l]
            ln = layer.post_attention_layernorm
            r = torch.rsqrt(st["r"][l].pow(2).mean() + ln.variance_epsilon) * ln.weight.float() * write
            g, u = st["gate"][l], st["up"][l]
            sg = torch.sigmoid(g)
            eff[l] = sg * (1 + g * (1 - sg)) * u * (layer.mlp.gate_proj.weight.float() @ r) \
                + F.silu(g) * (layer.mlp.up_proj.weight.float() @ r)
        if l in by_layer:
            ix = torch.tensor(by_layer[l], device=write.device)
            write = write + model.model.layers[l].mlp.down_proj.weight.float()[:, ix] @ st["act"][l][ix]
    return eff


def read_assigned(path, min_present):
    """assigned.tsv: id, 'c:k,c:k' main-span counts, 'c:k' all-member counts -> {community: {id: (n_main, n_all)}}"""
    out = {}
    for k, line in enumerate(open(path)):
        if k == 0:
            continue
        pid, main, allm = (line.rstrip("\n").split("\t") + ["", ""])[:3]
        mains = dict(x.split(":") for x in main.split(",") if x)
        alls = dict(x.split(":") for x in allm.split(",") if x)
        for c, n in mains.items():
            if int(n) >= min_present:
                out.setdefault(c, {})[pid] = (int(n), int(alls.get(c, n)))
    return out


def cmd_ablate(a):
    model, tok = load_model(a)
    nL, dM = model.config.num_hidden_layers, model.config.intermediate_size
    dev = a.device
    modes, topn, reader_n = a.modes.split(","), [int(x) for x in a.topn.split(",")], [int(x) for x in a.reader_n.split(",")]
    dec = lambda i: tok.decode(int(i))
    W_down = [layer.mlp.down_proj.weight.float() for layer in model.model.layers]
    means = torch.load(a.means)["mean"].to(dev) if "mean" in modes else None
    assigned = read_assigned(a.assigned, a.min_present)
    qs = {q["id"]: q for q in prompts_with_ids(a.prompts)}
    g = torch.Generator().manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    rows, t0, n_done = [], time.time(), 0

    for cid in a.communities.split(","):
        d = load_json(f"{a.community_src}/{cid}.json")
        span = set(d["main_span"]["layers"])
        allm = [(n["layer"], n["idx"]) for n in d["neurons"]]
        if a.layer_map:
            allm, span = [(l % nL, i % dM) for l, i in allm], {l % nL for l in span}
        S = sorted({x for x in allm if x[0] in span})
        O = sorted({x for x in allm if x[0] not in span} - set(S))
        pids = [p for p in assigned.get(cid, {}) if p in qs][: a.max_per_community]
        if not pids:
            print(f"{cid}: no assigned prompts, skipped", flush=True)
            continue
        mS = torch.zeros(nL, dM, dtype=torch.bool, device=dev)
        mO = torch.zeros_like(mS)
        for l, j in S:
            mS[l, j] = True
        for l, j in O:
            mO[l, j] = True
        clean = {p: to(capture(model, torch.tensor([qs[p]["prefix_ids"]], device=dev)), "cpu") for p in pids}
        for p in pids:
            ids = torch.tensor([qs[p]["prefix_ids"]], device=dev)
            st0 = to(clean[p], dev)
            t = int(st0["logits"].argmax())
            c0 = contributions(model, st0, t)
            others = [x for x in pids if x != p]
            partner = others[int(torch.randint(0, len(others), (1,), generator=g))] if others else None
            n_main, n_all = assigned[cid][p]
            row = {"community": cid, "prompt_id": p, "corpus": qs[p]["corpus"], "n_tokens": ids.shape[1],
                   "n_main_in_top5": n_main, "n_all_in_top5": n_all, "n_inside": len(S), "n_outside": len(O),
                   "top1": dec(t), "logit_clean": st0["logits"][t].item(), "logit_recomputed": c0["total"].item(),
                   "resample_from": partner, "runs": []}

            # readers (fixed per prompt, from clean writes), excluding all listed community members
            eff = reader_effect(model, st0, S).masked_fill(mS | mO, 0.0)
            rrank = torch.argsort(eff.abs().flatten(), descending=True)
            reader_pos = torch.empty_like(rrank)
            reader_pos[rrank] = torch.arange(len(rrank), device=dev)
            readers = {}
            for R in reader_n:
                m = torch.zeros(nL * dM, dtype=torch.bool, device=dev)
                m[rrank[:R]] = True
                readers[R] = m.view(nL, dM) & (eff != 0)
            row["reader_effect_top"] = [[int(ix // dM), int(ix % dM), eff.flatten()[ix].item()]
                                        for ix in rrank[:10].tolist()]
            row["reader_effect_sum_abs_top"] = {R: eff.abs().flatten()[rrank[:R]].sum().item() for R in reader_n}
            # clean |contribution| ranks (already active vs. not), excluding community members
            absc = c0["neurons"].abs().masked_fill(mS | mO, -1.0).flatten()
            crank = torch.argsort(absc, descending=True)
            clean_pos = torch.empty_like(crank)
            clean_pos[crank] = torch.arange(len(crank), device=dev)
            tops = {}
            for N in topn:
                m = torch.zeros(nL * dM, dtype=torch.bool, device=dev)
                m[crank[:N]] = True
                tops[N] = m.view(nL, dM) & ~mS & ~mO
            groups = {"ablated_members": mS, "community_outside_span": mO}
            for R in reader_n:
                groups[f"readers_top{R}"] = readers[R]
                nonr = ~readers[R] & ~mS & ~mO
                groups[f"non_readers_top{R}"] = nonr
                for N in topn:
                    groups[f"non_readers_top{R}_in_clean_top{N}"] = nonr & tops[N]
                    groups[f"non_readers_top{R}_outside_clean_top{N}"] = nonr & ~tops[N]

            for mode in modes:
                if mode == "resample" and partner is None:
                    row["runs"].append({"mode": mode, "skipped": "only one assigned prompt"})
                    continue
                if mode == "zero":
                    vals = [torch.zeros((), device=dev) for _ in S]
                elif mode == "mean":
                    vals = [means[l, j] for l, j in S]
                else:
                    pa = clean[partner]["act"]
                    vals = [pa[l, j].to(dev) for l, j in S]
                sets = {}
                for (l, j), v in zip(S, vals):
                    sets.setdefault(l, ([], []))
                    sets[l][0].append(j); sets[l][1].append(v)
                sets = {l: (torch.tensor(ix, device=dev), torch.stack(v)) for l, (ix, v) in sets.items()}
                st1 = capture(model, ids, ablation_hooks(model, sets))
                c1 = contributions(model, st1, t)
                direct = sum(((v - st0["act"][l][j]) * (W_down[l][:, j] @ c0["u"])).item()
                             for (l, j), v in zip(S, vals))
                ratio = c1["s"] / c0["s"]
                nr0, nr1 = c0["neurons"].double(), c1["neurons"].double()
                srcs = {k: (nr0[m].sum(), nr1[m].sum()) for k, m in groups.items()}
                srcs["heads"] = (c0["heads"].double().sum(), c1["heads"].double().sum())
                srcs["emb"] = (c0["emb"].double(), c1["emb"].double())
                l_abl = st1["logits"][t].item()
                change = l_abl - row["logit_clean"]
                lp0, lp1 = torch.log_softmax(st0["logits"], -1), torch.log_softmax(st1["logits"], -1)
                kl = (lp0.exp() * (lp0 - lp1)).sum().item()
                sign = 1.0 if direct < 0 else -1.0                 # positive = toward the clean logit
                mov = ((nr1 - nr0) * sign).masked_fill(mS | mO, float("-inf")).flatten()
                R0 = reader_n[0]
                run = {
                    "mode": mode, "logit_ablated": l_abl, "logit_ablated_recomputed": c1["total"].item(),
                    "direct": direct, "actual_change": change, "came_back": direct - change,
                    "came_back_frac": (change - direct) / (-direct) if abs(direct) > 1e-9 else None,
                    "scale_ratio": ratio, "kl": kl, "top1_ablated": dec(st1["logits"].argmax()),
                    "change_by_source": {k: (y - x).item() for k, (x, y) in srcs.items()},
                    "scale_part_by_source": {k: ((ratio - 1) * x).item() for k, (x, y) in srcs.items()},
                    "content_part_by_source": {k: (y - ratio * x).item() for k, (x, y) in srcs.items()},
                    # biggest movers toward clean, outside the community: layer, idx, change, clean contribution,
                    # clean rank, reader rank, reader effect
                    "top_movers": [[int(ix // dM), int(ix % dM), (nr1 - nr0).flatten()[ix].item(),
                                    nr0.flatten()[ix].item(), int(clean_pos[ix]), int(reader_pos[ix]),
                                    eff.flatten()[ix].item()] for ix in torch.topk(mov, 10).indices.tolist()],
                }
                if mode == "zero":
                    row["necessity_kl_zero"] = kl
                    row["necessity_pass"] = kl >= a.necessity_kl
                run["checks"] = {
                    "logit_split_err": abs(run["logit_ablated_recomputed"] - l_abl),
                    "groups_sum_err": abs(sum(run["change_by_source"][k] for k in
                                              ["ablated_members", "community_outside_span", f"readers_top{R0}",
                                               f"non_readers_top{R0}", "heads", "emb"]) - (c1["total"] - c0["total"]).item()),
                }
                row["runs"].append(run)
            rows.append(row)
            n_done += 1
            r = row["runs"][0]
            print(f"[{n_done}] {cid} {p} n_main {n_main} {r['mode']}: logit {row['logit_clean']:.2f} -> "
                  f"{r.get('logit_ablated', float('nan')):.2f} (direct {r.get('direct', float('nan')):.2f}), "
                  f"kl {r.get('kl', float('nan')):.2f} ({time.time() - t0:.0f}s)", flush=True)
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
        del clean
        json.dump({"args": vars(a), "rows": rows}, open(f"{a.out}/results.partial.json", "w"))
    json.dump({"args": vars(a), "seconds": time.time() - t0, "rows": rows}, open(f"{a.out}/results.json", "w"))
    print(f"done: {len(rows)} rows in {time.time() - t0:.1f} s")


p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
for name in ["means", "ablate"]:
    s = sub.add_parser(name)
    s.add_argument("--prompts", required=True, help="prompts with prefix_ids (sample_assign.py extract)")
    s.add_argument("--model", default="trl-internal-testing/tiny-LlamaForCausalLM-3.2")
    s.add_argument("--n-layers", type=int, default=None, help="random model from the config (tiny tests)")
    s.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    s.add_argument("--out", required=True)
    if name == "means":
        s.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
        s.add_argument("--max-prompts", type=int, default=None)
        s.add_argument("--save-every", type=int, default=2000)
    else:
        s.add_argument("--assigned", required=True, help="assigned.tsv from the assignment run")
        s.add_argument("--means", required=True, help="output of `means`")
        s.add_argument("--communities", default=STEP6)
        s.add_argument("--community-src", default=f"{BASE}/communities")
        s.add_argument("--layer-map", action="store_true", help="tiny tests: map layers/indices into the model")
        s.add_argument("--min-present", type=int, default=2)
        s.add_argument("--max-per-community", type=int, default=None)
        s.add_argument("--modes", default="zero,mean,resample")
        s.add_argument("--topn", default="20,100")
        s.add_argument("--reader-n", default="100")
        s.add_argument("--necessity-kl", type=float, default=0.7)
a = p.parse_args()
{"means": cmd_means, "ablate": cmd_ablate}[a.cmd](a)
