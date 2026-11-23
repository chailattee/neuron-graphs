"""PLAN step 3: ablate a target neuron and measure, for its top readers, how much of their lost activation comes back,
and from where.

For each (target neuron, prompt):
  1. Clean pass. Readers = later-layer neurons at the same position, ranked by the first-order effect of the target's
     write on the reader's activation a = silu(g) * u: silu'(g) * u * r_gate + silu(g) * r_up, where r_gate, r_up are
     the target's terms in the reader's exact gate/up split (split.readers). Keep the top --n-readers by |effect|.
  2. For each ablation mode, set the target's activation at the target position only (as in step 2) to zero / its
     mean over the run's prompts / its value on another prompt, rerun.
  3. Per reader, as in step 2 (ablate_inputs.summarize with the ablated set = the target): "direct" = the reader's
     change if only the target's term moved (RMSNorm scale fixed); came_back_frac on the reader's activation; the
     actual change split by source (target, heads, embedding, other neurons inside / outside the reader's clean top-N
     by |contribution|), each source split into an RMSNorm-scale part and a content part.
"""

import argparse
import json
import os
import time

import torch

from ablate_inputs import ablation_hooks, act_of, first_order, summarize
from split import capture, readers


def load_model(name, n_layers, device):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    if n_layers:
        cfg = AutoConfig.from_pretrained(name); cfg.num_hidden_layers = n_layers
        torch.manual_seed(0); model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    else:
        kw = {"device_map": device} if device.startswith("cuda") else {}
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, **kw)
    return model.to(device).eval(), AutoTokenizer.from_pretrained(name)


def load_jobs(model, tok, spec, max_targets, n_prompts, layer_map, device):
    """Same job list as ablate_inputs.py (same targets, prompts and prefix choice)."""
    nL, dM = model.config.num_hidden_layers, model.config.intermediate_size
    jobs = []
    for c in spec["communities"][:max_targets]:
        L, i = c["target"]
        if layer_map:
            L, i = max(1, L % (nL - 1)), i % dM  # tiny tests: keep at least one later layer for readers
        for q in c["prompts"][:n_prompts]:
            cands = [w["prefix_ids"] for w in q["where"] if w.get("tail_ok")]
            if not cands:
                continue
            # ambiguous texts: take the candidate whose top-1 next token matches Goodfire's (as split.py does)
            ids = None
            for cand in cands:
                t = torch.tensor([cand], device=device)
                st = capture(model, t, -1)
                ids = t if ids is None else ids
                if tok.decode(int(st["logits"].argmax())) == q["b"][0][0]:
                    ids = t
                    break
            jobs.append({"community": c["community"], "prompt_id": q["id"], "L": L, "i": i, "ids": ids})
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="trl-internal-testing/tiny-LlamaForCausalLM-3.2")
    p.add_argument("--n-layers", type=int, default=None, help="random model from the config (tiny tests)")
    p.add_argument("--targets-file", required=True, help="targets_step2 with prefix ids (rebuild_prefixes extract)")
    p.add_argument("--layer-map", action="store_true", help="tiny tests: map target layers/indices into the model")
    p.add_argument("--max-targets", type=int, default=None)
    p.add_argument("--n-prompts", type=int, default=5)
    p.add_argument("--n-readers", type=int, default=5)
    p.add_argument("--modes", default="zero,mean,resample")
    p.add_argument("--topn", default="20,100")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    modes, topn = a.modes.split(","), [int(x) for x in a.topn.split(",")]

    model, tok = load_model(a.model, a.n_layers, a.device)
    nL, dM = model.config.num_hidden_layers, model.config.intermediate_size
    jobs = load_jobs(model, tok, json.load(open(a.targets_file)), a.max_targets, a.n_prompts, a.layer_map, a.device)
    print(f"{len(jobs)} jobs", flush=True)

    t0 = time.time()
    clean = [capture(model, j["ids"], -1) for j in jobs]
    mean_act = {l: torch.stack([st["act"][l] for st in clean]).mean(0) for l in range(nL)}
    g = torch.Generator().manual_seed(0)  # same draws as ablate_inputs.py, so resample partners match step 2

    res = []
    for n, (job, st0) in enumerate(zip(jobs, clean)):
        L, i = job["L"], job["i"]
        other = (n + 1 + int(torch.randint(0, max(1, len(jobs) - 1), (1,), generator=g))) % len(jobs)
        rg, ru = readers(model, st0, L, i, "gate"), readers(model, st0, L, i, "up")
        eff = torch.stack([first_order(st0["gate"][l], st0["up"][l])[0] * rg[l]
                           + first_order(st0["gate"][l], st0["up"][l])[1] * ru[l] for l in range(L + 1, nL)])
        order = torch.argsort(eff.abs().flatten(), descending=True)[:a.n_readers].tolist()
        R = [(L + 1 + ix // dM, ix % dM) for ix in order]
        row = {"community": job["community"], "prompt_id": job["prompt_id"], "target": [L, i],
               "n_tokens": job["ids"].shape[1], "target_act": st0["act"][L][i].item(),
               "readers": [{"reader": [l, j], "rank": r, "clean_effect": eff[l - L - 1, j].item(),
                            "act": act_of(st0["gate"][l][j], st0["up"][l][j]).item()}
                           for r, (l, j) in enumerate(R)],
               "runs": []}
        for mode in modes:
            v = {"zero": torch.zeros((), device=a.device), "mean": mean_act[L][i],
                 "resample": clean[other]["act"][L][i]}[mode]
            hs = ablation_hooks(model, {L: (torch.tensor([i], device=a.device), v.reshape(1))}, -1)
            try:
                st1 = capture(model, job["ids"], -1)
            finally:
                for h in hs:
                    h.remove()
            run = {"mode": mode, "target_value": v.item(), "target_act_check": st1["act"][L][i].item(),
                   "top1_clean": tok.decode(int(st0["logits"].argmax())),
                   "top1_ablated": tok.decode(int(st1["logits"].argmax())), "readers": []}
            for l, j in R:
                gate = summarize(model, st0, st1, l, j, [(L, i)], [v], "gate", topn)
                up = summarize(model, st0, st1, l, j, [(L, i)], [v], "up", topn)
                g0, u0 = st0["gate"][l][j], st0["up"][l][j]
                a_clean, a_abl = act_of(g0, u0).item(), st1["act"][l][j].item()
                a_direct = act_of(g0 + gate["direct"], u0 + up["direct"]).item()
                run["readers"].append({"reader": [l, j], "act": {
                    "clean": a_clean, "ablated": a_abl, "direct": a_direct,
                    "came_back_frac": (a_abl - a_direct) / (a_clean - a_direct)
                    if abs(a_clean - a_direct) > 1e-9 else None}, "gate": gate, "up": up})
            row["runs"].append(run)
        res.append(row)
        if n == 0 or (n + 1) % 10 == 0:
            r0 = row["runs"][0]["readers"][0]
            print(f"[{n + 1}/{len(jobs)}] {job['community']} {job['prompt_id']} target {L},{i} "
                  f"{row['runs'][0]['mode']}: reader {r0['reader']} act {r0['act']['clean']:.3f} -> "
                  f"{r0['act']['ablated']:.3f} (direct {r0['act']['direct']:.3f}), "
                  f"came_back_frac {r0['act']['came_back_frac']}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"model": a.model, "modes": modes, "topn": topn, "n_readers": a.n_readers,
               "seconds": time.time() - t0, "rows": res}, open(os.path.join(a.out, "results.json"), "w"))
    print(f"done: {len(res)} rows in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
