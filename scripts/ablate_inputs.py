"""PLAN step 2: ablate a target neuron's top-k upstream neurons and measure what comes back, and from where.

For each (target neuron, prompt):
  1. Clean pass: exact split of the target's gate and up pre-activations (split.py).
  2. Rank earlier-layer neurons by their first-order effect on the target's activation a = silu(g) * u:
     effect_j = silu'(g) * u * c_gate[j] + silu(g) * c_up[j].
  3. For each k and ablation mode, set those k neurons' activations at the target position only (as Goodfire's
     necessity test does) to zero / their mean over the run's prompts / their value on another prompt, rerun.
  4. Compare. "direct" = the change if only the ablated terms moved (everything else and the RMSNorm scale fixed).
     "came back" = direct - actual change. The actual change splits exactly (each run with its own RMSNorm scale)
     into: the ablated set, other neurons inside the clean top-N by |contribution|, other neurons outside it,
     attention heads, embedding. Reported per projection and for the activation. Each source's change also splits
     exactly into a part from the RMSNorm scale moving and a part from its content moving (see summarize).
  5. Control (--control-draws): the same for a matched random set (same count, same layers, |first-order effect|
     within 0.5x-2x of each ablated neuron's); runs carry control_draw and n_fallback (ablated neurons with no
     such peer, replaced by the nearest one by |effect|).
  6. Size-matched control (--size-control-draws): random neurons from ranks --size-band by |first-order effect|,
     any earlier layer, added in random order while they bring the exact direct change in the target's activation
     closer to the real set's, until within --size-tol of it. Unmatched draws are recorded (matched false) and not run.
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from split import capture, read_dir, split_inputs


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


def act_of(g, u):
    return F.silu(g) * u


def first_order(g, u):
    s = torch.sigmoid(g)
    return s * (1 + g * (1 - s)) * u, F.silu(g)  # d a / d g, d a / d u


def scale_at(model, st, L):
    ln = model.model.layers[L].post_attention_layernorm
    return torch.rsqrt(st["r"][L].pow(2).mean() + ln.variance_epsilon).item()


def summarize(model, st0, st1, L, i, S, vals, which, topn_list):
    """Change in `which` pre-activation of (L, i) between clean st0 and ablated st1, split by source."""
    p0, p1 = split_inputs(model, st0, L, i, which), split_inputs(model, st1, L, i, which)
    v0 = read_dir(model, st0, L, i, which)
    # direct: only the ablated terms change, clean scale
    direct = 0.0
    for (l, j), v in zip(S, vals):
        direct += ((v - st0["act"][l][j]) * (model.model.layers[l].mlp.down_proj.weight[:, j] @ v0)).item()
    d_mlp = (p1["mlp"] - p0["mlp"]).double()
    mask_S = torch.zeros_like(d_mlp, dtype=torch.bool)
    for l, j in S:
        mask_S[l, j] = True
    ratio = scale_at(model, st1, L) / scale_at(model, st0, L)
    # each term is s * x (s = RMSNorm scale at L, x = raw input). Its change s1 x1 - s0 x0 splits exactly into
    # (s1 - s0) x0 (scale moved, content fixed) + s1 (x1 - x0) (content moved, at the ablated scale), i.e.
    # scale part = (ratio - 1) * c0 and content part = c1 - ratio * c0, with c = that term's contribution.
    srcs = {"ablated_set": (p0["mlp"].double()[mask_S].sum(), p1["mlp"].double()[mask_S].sum()),
            "heads": (p0["attn"].double().sum(), p1["attn"].double().sum()),
            "emb": (p0["emb"].double(), p1["emb"].double())}
    absc = p0["mlp"].abs().flatten()
    for N in topn_list:
        top = torch.zeros_like(absc, dtype=torch.bool)
        top[torch.topk(absc, min(N, absc.numel())).indices] = True
        top = top.view_as(mask_S) & ~mask_S
        for name, m in [(f"neurons_in_clean_top{N}", top), (f"neurons_outside_clean_top{N}", ~top & ~mask_S)]:
            srcs[name] = (p0["mlp"].double()[m].sum(), p1["mlp"].double()[m].sum())
    out = {"clean": p0["actual"].item(), "ablated": p1["actual"].item(), "direct": direct,
           "actual_change": (p1["actual"] - p0["actual"]).item(),
           "came_back": direct - (p1["actual"] - p0["actual"]).item(),
           "scale_ratio": ratio,
           "change_by_source": {k: (c1 - c0).item() for k, (c0, c1) in srcs.items()},
           "scale_part_by_source": {k: ((ratio - 1) * c0).item() for k, (c0, c1) in srcs.items()},
           "content_part_by_source": {k: (c1 - ratio * c0).item() for k, (c0, c1) in srcs.items()}}
    # biggest movers among the other neurons, signed so that positive = toward the clean value
    sign = 1.0 if direct < 0 else -1.0
    mov = (d_mlp * sign).masked_fill(mask_S, float("-inf")).flatten()
    rank0 = torch.argsort(absc, descending=True)
    pos_in_clean = torch.empty_like(rank0)
    pos_in_clean[rank0] = torch.arange(len(rank0), device=rank0.device)
    out["top_movers"] = [[int(ix // d_mlp.shape[1]), int(ix % d_mlp.shape[1]), d_mlp.flatten()[ix].item(),
                          p0["mlp"].flatten()[ix].item(), int(pos_in_clean[ix])]
                         for ix in torch.topk(mov, 5).indices.tolist()]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="trl-internal-testing/tiny-LlamaForCausalLM-3.2")
    p.add_argument("--n-layers", type=int, default=None, help="random model from the config (tiny tests)")
    p.add_argument("--targets-file", required=True, help="targets_step2 with prefix ids (rebuild_prefixes extract)")
    p.add_argument("--layer-map", action="store_true", help="tiny tests: map target layers/indices into the model")
    p.add_argument("--max-targets", type=int, default=None)
    p.add_argument("--n-prompts", type=int, default=5)
    p.add_argument("--ks", default="5,20")
    p.add_argument("--modes", default="zero,mean,resample")
    p.add_argument("--topn", default="20,100")
    p.add_argument("--control-draws", type=int, default=0, help="matched random control sets per (prompt, k)")
    p.add_argument("--control-modes", default="zero,mean", help="ablation modes for the control")
    p.add_argument("--size-control-draws", type=int, default=0,
                   help="random sets matched on the size of the direct change in the target's activation")
    p.add_argument("--size-band", default="21,500", help="ranks (1-based, by |first-order effect|) to draw from")
    p.add_argument("--size-tol", type=float, default=0.1, help="match within this fraction of the real direct change")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    ks, modes, topn = [int(x) for x in a.ks.split(",")], a.modes.split(","), [int(x) for x in a.topn.split(",")]
    control_modes = a.control_modes.split(",")
    band = [int(x) for x in a.size_band.split(",")]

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

    spec = json.load(open(a.targets_file))
    jobs = []
    for c in spec["communities"][:a.max_targets]:
        L, i = c["target"]
        if a.layer_map:
            L, i = max(1, L % nL), i % dM
        for q in c["prompts"][:a.n_prompts]:
            cands = [w["prefix_ids"] for w in q["where"] if w.get("tail_ok")]
            if not cands:
                continue
            # ambiguous texts: take the candidate whose top-1 next token matches Goodfire's (as split.py does)
            ids = None
            for cand in cands:
                t = torch.tensor([cand], device=a.device)
                st = capture(model, t, -1)
                ids = t if ids is None else ids
                if tok.decode(int(st["logits"].argmax())) == q["b"][0][0]:
                    ids = t
                    break
            jobs.append({"community": c["community"], "prompt_id": q["id"], "L": L, "i": i, "ids": ids})
    print(f"{len(jobs)} jobs", flush=True)

    t0 = time.time()
    clean = [capture(model, j["ids"], -1) for j in jobs]
    mean_act = {l: torch.stack([st["act"][l] for st in clean]).mean(0) for l in range(nL)}
    g = torch.Generator().manual_seed(0)
    g_ctrl = torch.Generator().manual_seed(1)  # separate, so resample partners match runs without the control

    res = []
    for n, (job, st0) in enumerate(zip(jobs, clean)):
        L, i = job["L"], job["i"]
        g0, u0 = st0["gate"][L][i], st0["up"][L][i]
        dg, du = first_order(g0, u0)
        cg, cu = split_inputs(model, st0, L, i, "gate")["mlp"], split_inputs(model, st0, L, i, "up")["mlp"]
        eff = dg * cg + du * cu  # [L, d_mlp]
        # per-unit-activation reads of each earlier neuron's write by the target's gate and up (clean scale)
        vg, vu = read_dir(model, st0, L, i, "gate"), read_dir(model, st0, L, i, "up")
        wg = torch.stack([model.model.layers[l].mlp.down_proj.weight.T @ vg for l in range(L)])
        wu = torch.stack([model.model.layers[l].mlp.down_proj.weight.T @ vu for l in range(L)])
        act0 = torch.stack([st0["act"][l] for l in range(L)])
        a0 = act_of(g0, u0).item()

        def mode_vals(mode):  # [L, d_mlp] ablation value per neuron
            if mode == "zero":
                return torch.zeros_like(act0)
            if mode == "mean":
                return torch.stack([mean_act[l] for l in range(L)])
            return torch.stack([clean[other]["act"][l] for l in range(L)])

        def direct_change(mask, mode):
            """Exact change in the target's activation if only the masked terms moved (clean RMSNorm scale)."""
            d = (mode_vals(mode) - act0) * mask
            return act_of(g0 + (d * wg).sum(), u0 + (d * wu).sum()).item() - a0
        order = torch.argsort(eff.abs().flatten(), descending=True)
        other = (n + 1 + int(torch.randint(0, max(1, len(jobs) - 1), (1,), generator=g))) % len(jobs)
        row = {"community": job["community"], "prompt_id": job["prompt_id"], "target": [L, i],
               "n_tokens": job["ids"].shape[1], "act": act_of(g0, u0).item(), "gate": g0.item(), "up": u0.item(),
               "runs": []}
        def run_set(S, mode):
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
            hs = ablation_hooks(model, sets, -1)
            try:
                st1 = capture(model, job["ids"], -1)
            finally:
                for h in hs:
                    h.remove()
            gate = summarize(model, st0, st1, L, i, S, vals, "gate", topn)
            up = summarize(model, st0, st1, L, i, S, vals, "up", topn)
            a_clean = act_of(g0, u0).item()
            a_abl = st1["act"][L][i].item()
            a_direct = act_of(g0 + gate["direct"], u0 + up["direct"]).item()
            return {"mode": mode, "ablated": S, "clean_effect_sum": sum(eff[l, j].item() for l, j in S),
                    "act": {"clean": a_clean, "ablated": a_abl, "direct": a_direct,
                            "came_back_frac": (a_abl - a_direct) / (a_clean - a_direct)
                            if abs(a_clean - a_direct) > 1e-9 else None},
                    "top1_clean": tok.decode(int(st0["logits"].argmax())),
                    "top1_ablated": tok.decode(int(st1["logits"].argmax())),
                    "gate": gate, "up": up}

        abs_eff = eff.abs()
        for k in ks:
            S = [(int(ix // dM), int(ix % dM)) for ix in order[:k].tolist()]
            for mode in modes:
                row["runs"].append({"k": k, **run_set(S, mode)})
            # matched random control: per ablated neuron, a random neuron in the same layer, outside the top-k and
            # not already drawn, with |first-order effect| in [0.5x, 2x] of the ablated one's; else the nearest one
            for draw in range(a.control_draws):
                taken = torch.zeros_like(abs_eff, dtype=torch.bool)
                for l, j in S:
                    taken[l, j] = True
                C, n_fallback = [], 0
                for l, j in S:
                    e = abs_eff[l, j]
                    ok = (~taken[l]) & (abs_eff[l] >= 0.5 * e) & (abs_eff[l] <= 2 * e)
                    cand = ok.nonzero().flatten()
                    if len(cand):
                        jj = int(cand[int(torch.randint(0, len(cand), (1,), generator=g_ctrl))])
                    else:
                        n_fallback += 1
                        jj = int((abs_eff[l] - e).abs().masked_fill(taken[l], float("inf")).argmin())
                    taken[l, jj] = True
                    C.append((l, jj))
                for mode in control_modes:
                    row["runs"].append({"k": k, "control_draw": draw, "n_fallback": n_fallback, **run_set(C, mode)})
            # size-matched control: random neurons from ranks band[0]..band[1] (any earlier layer), added in random
            # order when they bring the exact direct change closer to the real set's, until within size_tol of it
            mS = torch.zeros_like(act0)
            for l, j in S:
                mS[l, j] = 1.0
            pool = order[band[0] - 1:band[1]]
            for draw in range(a.size_control_draws):
                perm = pool[torch.randperm(len(pool), generator=g_ctrl).to(pool.device)]
                for mode in control_modes:
                    target = direct_change(mS, mode)
                    m = torch.zeros_like(act0)
                    cur = 0.0
                    for ix in perm.tolist():
                        if abs(cur - target) <= a.size_tol * abs(target):
                            break
                        l, j = ix // dM, ix % dM
                        m[l, j] = 1.0
                        new = direct_change(m, mode)
                        if abs(new - target) < abs(cur - target):
                            cur = new
                        else:
                            m[l, j] = 0.0
                    matched = abs(cur - target) <= a.size_tol * abs(target)
                    C = [(int(l), int(j)) for l, j in m.nonzero().tolist()]
                    info = {"k": k, "size_control_draw": draw, "mode": mode, "matched": matched,
                            "target_direct_change": target, "control_direct_change": cur, "n_neurons": len(C)}
                    if matched:
                        info.update(run_set(C, mode))
                    row["runs"].append(info)
        res.append(row)
        if n == 0 or (n + 1) % 10 == 0:
            r = row["runs"][0]
            print(f"[{n + 1}/{len(jobs)}] {job['community']} {job['prompt_id']} k={r['k']} {r['mode']}: act "
                  f"{r['act']['clean']:.3f} -> {r['act']['ablated']:.3f} (direct {r['act']['direct']:.3f}), "
                  f"came_back_frac {r['act']['came_back_frac']}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"model": a.model, "ks": ks, "modes": modes, "topn": topn, "control_draws": a.control_draws,
               "control_modes": control_modes,
               "size_control_draws": a.size_control_draws, "size_band": band, "size_tol": a.size_tol, "seconds": time.time() - t0, "rows": res},
              open(os.path.join(a.out, "results.json"), "w"))
    print(f"done: {len(res)} rows in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
