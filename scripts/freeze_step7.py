"""PLAN step 7: does step 6's recovery run through the readers / attention heads? Freeze them and see.

Per (community, assigned prompt) from assigned.tsv, at the target (last) position only:
  1. Clean pass (as ablate_step6.py). t = clean top-1 token; direct = change in logit_t if only the main-span
     members' outputs went to zero (clean RMSNorm scale). Pairs with |direct| < --min-direct are skipped.
  2. Readers = top --reader-n non-community neurons by |first-order effect of the members' clean writes on their
     activation| (step 3/6 definition). Non-readers are split by the clean top --topn by |contribution|.
  3. Zero the main-span members and rerun under each condition:
       plain          nothing else held
       readers        readers' activations held at their clean values
       heads          every layer's attention output (o_proj input) at the target position held at clean
       readers_heads  both
  4. Exact split of the logit change into members, out-of-span members, readers, non-readers (in / outside clean
     top-N), heads, embedding, each with RMSNorm-scale and content parts (as step 6). KL(clean || ablated).
Writes OUT/results.json (all fields), OUT/pairs.csv (compact per pair x condition) and OUT/summary.txt.

  python freeze_step7.py --prompts prompts_ids.json --assigned assigned.tsv --out OUT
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
STEP7 = ("163592,201027,225483,180900,228409,183515,216325,122510,205227,228771,89170,227186,206202,197918,194624,"
         "225930,162431")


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


def patch_hooks(model, act_sets, z_clean=None):
    """act_sets {layer: (idx, values)}: set down_proj inputs at the last position. z_clean [L, d]: hold every
    layer's o_proj input at the last position at these values."""
    hs = []
    for l, (idx, val) in act_sets.items():
        def pre(mod, x, idx=idx, val=val):
            y = x[0].clone()
            y[0, -1, idx] = val.to(y.dtype)
            return (y,)
        hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre))
    if z_clean is not None:
        for l, layer in enumerate(model.model.layers):
            def prez(mod, x, l=l):
                y = x[0].clone()
                y[0, -1] = z_clean[l].to(y.dtype)
                return (y,)
            hs.append(layer.self_attn.o_proj.register_forward_pre_hook(prez))
    return hs


GROUPS = ["ablated_members", "community_outside_span", "readers", "non_readers_in_clean_top", "non_readers_outside_clean_top"]


@torch.no_grad()
def cmd_run(a):
    model, tok = load_model(a)
    nL, dM = model.config.num_hidden_layers, model.config.intermediate_size
    dev, conds = a.device, a.conditions.split(",")
    dec = lambda i: tok.decode(int(i))
    W_down = [layer.mlp.down_proj.weight.float() for layer in model.model.layers]
    assigned = read_assigned(a.assigned, a.min_present)
    qs = {q["id"]: q for q in prompts_with_ids(a.prompts)}
    os.makedirs(a.out, exist_ok=True)
    rows, t0, n_skip = [], time.time(), 0
    for cid in a.communities.split(","):
        d = load_json(f"{a.community_src}/{cid}.json")
        span = set(d["main_span"]["layers"])
        allm = [(n["layer"], n["idx"]) for n in d["neurons"]]
        if a.layer_map:
            allm, span = [(l % nL, i % dM) for l, i in allm], {l % nL for l in span}
        S = sorted({x for x in allm if x[0] in span})
        O = sorted({x for x in allm if x[0] not in span} - set(S))
        mS = torch.zeros(nL, dM, dtype=torch.bool, device=dev)
        mO = torch.zeros_like(mS)
        for l, j in S:
            mS[l, j] = True
        for l, j in O:
            mO[l, j] = True
        for p in [p for p in assigned.get(cid, {}) if p in qs][: a.max_per_community]:
            ids = torch.tensor([qs[p]["prefix_ids"]], device=dev)
            st0 = capture(model, ids)
            t = int(st0["logits"].argmax())
            c0 = contributions(model, st0, t)
            direct = sum((-st0["act"][l][j] * (W_down[l][:, j] @ c0["u"])).item() for l, j in S)
            if abs(direct) < a.min_direct:
                n_skip += 1
                continue
            eff = reader_effect(model, st0, S).masked_fill(mS | mO, 0.0)
            rrank = torch.argsort(eff.abs().flatten(), descending=True)
            readers = torch.zeros(nL * dM, dtype=torch.bool, device=dev)
            readers[rrank[: a.reader_n]] = True
            readers = readers.view(nL, dM) & (eff != 0)
            absc = c0["neurons"].abs().masked_fill(mS | mO, -1.0).flatten()
            top = torch.zeros(nL * dM, dtype=torch.bool, device=dev)
            top[torch.argsort(absc, descending=True)[: a.topn]] = True
            top = top.view(nL, dM)
            nonr = ~readers & ~mS & ~mO
            groups = {"ablated_members": mS, "community_outside_span": mO, "readers": readers,
                      "non_readers_in_clean_top": nonr & top, "non_readers_outside_clean_top": nonr & ~top}
            n_main, n_all = assigned[cid][p]
            row = {"community": cid, "prompt_id": p, "n_tokens": ids.shape[1], "n_main_in_top5": n_main,
                   "n_all_in_top5": n_all, "top1": dec(t), "logit_clean": st0["logits"][t].item(), "direct": direct,
                   "n_readers": int(readers.sum()), "reader_layers": sorted({int(l) for l in readers.nonzero()[:, 0]}),
                   "runs": []}
            for cond in conds:
                sets = {}
                for l, j in S:
                    sets.setdefault(l, ([], []))
                    sets[l][0].append(j); sets[l][1].append(torch.zeros((), device=dev))
                if "readers" in cond:
                    for l, j in readers.nonzero().tolist():
                        sets.setdefault(l, ([], []))
                        sets[l][0].append(j); sets[l][1].append(st0["act"][l][j])
                sets = {l: (torch.tensor(ix, device=dev), torch.stack(v)) for l, (ix, v) in sets.items()}
                z = st0["z"] if "heads" in cond else None
                st1 = capture(model, ids, patch_hooks(model, sets, z))
                c1 = contributions(model, st1, t)
                ratio = c1["s"] / c0["s"]
                nr0, nr1 = c0["neurons"].double(), c1["neurons"].double()
                srcs = {k: (nr0[m].sum(), nr1[m].sum()) for k, m in groups.items()}
                srcs["heads"] = (c0["heads"].double().sum(), c1["heads"].double().sum())
                srcs["emb"] = (c0["emb"].double(), c1["emb"].double())
                l_abl = st1["logits"][t].item()
                change = l_abl - row["logit_clean"]
                lp0, lp1 = torch.log_softmax(st0["logits"], -1), torch.log_softmax(st1["logits"], -1)
                run = {"condition": cond, "logit_ablated": l_abl, "actual_change": change,
                       "came_back_frac": (change - direct) / (-direct), "scale_ratio": ratio,
                       "kl": (lp0.exp() * (lp0 - lp1)).sum().item(), "top1_changed": int(st1["logits"].argmax()) != t,
                       "change_by_source": {k: (y - x).item() for k, (x, y) in srcs.items()},
                       "scale_part_by_source": {k: ((ratio - 1) * x).item() for k, (x, y) in srcs.items()},
                       "content_part_by_source": {k: (y - ratio * x).item() for k, (x, y) in srcs.items()}}
                run["checks"] = {
                    "logit_split_err": abs(c1["total"].item() - l_abl),
                    "groups_sum_err": abs(sum(run["change_by_source"].values()) - (c1["total"] - c0["total"]).item()),
                    "frozen_content_max": max([abs(run["content_part_by_source"]["readers"])] * ("readers" in cond)
                                              + [abs(run["content_part_by_source"]["heads"])] * ("heads" in cond) + [0.0]),
                }
                row["runs"].append(run)
            rows.append(row)
            print(f"[{len(rows)}] {cid} {p} direct {direct:.2f} | " + " ".join(
                f"{r['condition']} {r['came_back_frac']:.2f}" for r in row["runs"]) + f" ({time.time() - t0:.0f}s)",
                flush=True)
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
        json.dump({"args": vars(a), "rows": rows}, open(f"{a.out}/results.partial.json", "w"))
    json.dump({"args": vars(a), "seconds": time.time() - t0, "n_skipped": n_skip, "rows": rows},
              open(f"{a.out}/results.json", "w"))
    write_outputs(rows, n_skip, a.out)
    print(f"done: {len(rows)} pairs kept, {n_skip} skipped, {time.time() - t0:.1f} s")


def write_outputs(rows, n_skip, out):
    srcs = GROUPS + ["heads", "emb"]
    with open(f"{out}/pairs.csv", "w") as f:
        f.write("community,prompt_id,n_main,direct,condition,change,kl," + ",".join(srcs) + "\n")
        for row in rows:
            for r in row["runs"]:
                f.write(f"{row['community']},{row['prompt_id']},{row['n_main_in_top5']},{row['direct']:.3f},"
                        f"{r['condition']},{r['actual_change']:.3f},{r['kl']:.3f},"
                        + ",".join(f"{r['change_by_source'][k]:.3f}" for k in srcs) + "\n")
    sg = lambda row: 1.0 if row["direct"] < 0 else -1.0

    def pooled(pairs, fn):
        den = sum(abs(row["direct"]) for row, _ in pairs)
        return sum(sg(row) * fn(row, r) for row, r in pairs) / den if den else float("nan")

    total = lambda row, r: r["actual_change"] - row["direct"]
    share = lambda k: (lambda row, r: r["change_by_source"][k] - (row["direct"] if k == "ablated_members" else 0.0))
    conds = [r["condition"] for r in rows[0]["runs"]] if rows else []
    L = []
    errs = [r["checks"] for row in rows for r in row["runs"]]
    L.append(f"pairs kept {len(rows)}, skipped (|direct| < min) {n_skip}")
    if errs:
        L.append(f"checks: max logit_split_err {max(e['logit_split_err'] for e in errs):.2e}, max groups_sum_err "
                 f"{max(e['groups_sum_err'] for e in errs):.2e}, max frozen group content part "
                 f"{max(e['frozen_content_max'] for e in errs):.2e}")
    L.append("Pooled over pairs: sum(signed amount) / sum|direct|; positive = back toward the clean logit. "
             "'came back' = change - direct; group shares sum to it.")
    for title, sel in [("all pairs", lambda row: True)] + [
            (f"community {c}", lambda row, c=c: row["community"] == c) for c in sorted({r["community"] for r in rows})]:
        pr = [row for row in rows if sel(row)]
        L.append(f"\n== {title} (n={len(pr)}) ==")
        L.append(f"{'condition':14s} {'came_back':>9s} " + " ".join(f"{k[:14]:>14s}" for k in srcs)
                 + "  med_frac  medKL top1_chg")
        for ci, cond in enumerate(conds):
            pairs = [(row, row["runs"][ci]) for row in pr]
            fr = sorted(r["came_back_frac"] for _, r in pairs)
            kl = sorted(r["kl"] for _, r in pairs)
            L.append(f"{cond:14s} {pooled(pairs, total):9.3f} " + " ".join(f"{pooled(pairs, share(k)):14.3f}" for k in srcs)
                     + f"  {fr[len(fr) // 2]:8.3f} {kl[len(kl) // 2]:6.3f} {sum(r['top1_changed'] for _, r in pairs):4d}")
    open(f"{out}/summary.txt", "w").write("\n".join(L) + "\n")


p = argparse.ArgumentParser()
p.add_argument("--prompts", required=True, help="prompts with prefix_ids (sample_assign.py extract)")
p.add_argument("--assigned", required=True, help="assigned.tsv from the assignment run")
p.add_argument("--model", default="trl-internal-testing/tiny-LlamaForCausalLM-3.2")
p.add_argument("--n-layers", type=int, default=None, help="random model from the config (tiny tests)")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--out", required=True)
p.add_argument("--communities", default=STEP7)
p.add_argument("--community-src", default=f"{BASE}/communities")
p.add_argument("--layer-map", action="store_true", help="tiny tests: map layers/indices into the model")
p.add_argument("--min-present", type=int, default=2)
p.add_argument("--max-per-community", type=int, default=None)
p.add_argument("--min-direct", type=float, default=0.5)
p.add_argument("--reader-n", type=int, default=100)
p.add_argument("--topn", type=int, default=100)
p.add_argument("--conditions", default="plain,readers,heads")
a = p.parse_args()
cmd_run(a)
