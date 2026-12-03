"""PLAN step 4: check that zero-ablating a Goodfire community reproduces their per-prompt necessity score.

Goodfire's necessity (neuron_communities/eval/necessity.py): KL(clean || ablated) over the full vocabulary at the
target position, with every neuron of the community (the file's `neurons`, all layers, not only the main span;
always-on neurons are not in it) zeroed at the target position only. They ran the model in bf16.

--neuron-set main_span zeroes only the members in the file's main_span layers, as Goodfire's span-local necessity
(eval/span_local.py) does for a certified span.

Per (community, prompt): clean and ablated forward on the full prefix, our KL vs their `n`, our top-3 next tokens
clean vs their `b` and ablated vs their `a`.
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


def ablation_hooks(model, sets, pos):
    """sets: {layer: (idx tensor, values tensor)} -> forward pre-hooks on down_proj that overwrite those acts
    (same as ablate_inputs.py; copied so this script runs on its own)."""
    hs = []
    for l, (idx, val) in sets.items():
        def pre(mod, a, idx=idx, val=val):
            x = a[0].clone()
            x[0, pos, idx] = val.to(x.dtype)
            return (x,)
        hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre))
    return hs


def load_json(src):
    raw = urllib.request.urlopen(src).read() if src.startswith("http") else open(src, "rb").read()
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


@torch.no_grad()
def last_logits(model, ids, hooks=()):
    try:
        return model(ids).logits[0, -1].float()
    finally:
        for h in hooks:
            h.remove()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="trl-internal-testing/tiny-LlamaForCausalLM-3.2")
    p.add_argument("--n-layers", type=int, default=None, help="random model from the config (tiny tests)")
    p.add_argument("--targets-file", required=True, help="targets_step2 with prefix ids (rebuild_prefixes extract)")
    p.add_argument("--community-src", default=f"{BASE}/communities", help="dir or URL holding <id>.json")
    p.add_argument("--layer-map", action="store_true", help="tiny tests: map layers/indices into the model")
    p.add_argument("--max-targets", type=int, default=None)
    p.add_argument("--n-prompts", type=int, default=5)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--neuron-set", default="all", choices=["all", "main_span"],
                   help="all: every neuron in the file (necessity.py); main_span: only those in main_span layers (span_local.py)")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    dt = getattr(torch, a.dtype)

    if a.n_layers:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(a.model); cfg.num_hidden_layers = a.n_layers
        torch.manual_seed(0); model = AutoModelForCausalLM.from_config(cfg, dtype=dt)
    else:
        kw = {"device_map": a.device} if a.device.startswith("cuda") else {}
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, **kw)
    model = model.to(a.device).eval()
    tok = AutoTokenizer.from_pretrained(a.model)
    nL, dM = model.config.num_hidden_layers, model.config.intermediate_size
    dec = lambda t: tok.decode(int(t))

    spec = json.load(open(a.targets_file))
    rows, t0 = [], time.time()
    for c in spec["communities"][:a.max_targets]:
        d = load_json(f"{a.community_src}/{c['community']}.json")
        neurons = [(n["layer"], n["idx"]) for n in d["neurons"]
                   if a.neuron_set == "all" or n["layer"] in d["main_span"]["layers"]]
        if a.layer_map:
            neurons = [(l % nL, i % dM) for l, i in neurons]
        by_layer = {}
        for l, i in neurons:
            by_layer.setdefault(l, set()).add(i)
        sets = {l: (torch.tensor(sorted(ix), device=a.device), torch.zeros(len(ix), device=a.device))
                for l, ix in by_layer.items()}
        for q in c["prompts"][:a.n_prompts]:
            cands = [w["prefix_ids"] for w in q["where"] if w.get("tail_ok")]
            if not cands:
                continue
            # ambiguous texts: take the first candidate whose top-1 matches Goodfire's `b` (as ablate_inputs.py does)
            ids, lc = None, None
            for cand in cands:
                t = torch.tensor([cand], device=a.device)
                lg = last_logits(model, t)
                if ids is None:
                    ids, lc = t, lg
                if dec(lg.argmax()) == q["b"][0][0]:
                    ids, lc = t, lg
                    break
            la = last_logits(model, ids, ablation_hooks(model, sets, -1))
            lp0, lp1 = torch.log_softmax(lc, -1), torch.log_softmax(la, -1)
            kl = (lp0.exp() * (lp0 - lp1)).sum().item()
            top0, top1 = lp0.topk(3), lp1.topk(3)
            rows.append({
                "community": c["community"], "class": d.get("class"), "n_neurons": len(neurons),
                "n_layers": len(by_layer), "prompt_id": q["id"], "n_tokens": ids.shape[1], "n_candidates": len(cands),
                "kl": kl, "their_n": q["n"],
                "clean_top3": [[dec(i), round(v, 4)] for v, i in zip(top0.values.exp().tolist(), top0.indices)],
                "abl_top3": [[dec(i), round(v, 4)] for v, i in zip(top1.values.exp().tolist(), top1.indices)],
                "their_b": q["b"], "their_a": q["a"],
                "clean_top1_match": dec(top0.indices[0]) == q["b"][0][0],
                "abl_top1_match": dec(top1.indices[0]) == q["a"][0][0],
            })
        print(f"{c['community']}: {len(neurons)} neurons in {len(by_layer)} layers, "
              f"{sum(r['community'] == c['community'] for r in rows)} prompts ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(a.out, exist_ok=True)
    json.dump({"args": vars(a), "rows": rows}, open(f"{a.out}/results.json", "w"), indent=1)

    if rows:
        ratio = torch.tensor([r["kl"] / r["their_n"] for r in rows])
        q = ratio.quantile(torch.tensor([0.1, 0.5, 0.9])).tolist()
        print(f"{len(rows)} prompts; our KL / their n: median {q[1]:.3f} (q10 {q[0]:.3f}, q90 {q[2]:.3f}); "
              f"within 10%: {int(((ratio - 1).abs() <= 0.1).sum())}; our KL >= 0.7: {sum(r['kl'] >= 0.7 for r in rows)}; "
              f"clean top-1 = their b: {sum(r['clean_top1_match'] for r in rows)}; "
              f"ablated top-1 = their a: {sum(r['abl_top1_match'] for r in rows)}")


if __name__ == "__main__":
    main()
