"""Pick target neurons from Goodfire's Llama-3.1-8B communities (PLAN steps 1-2).

Keeps communities whose median scores pass Goodfire's tests (nec >= 0.7, suff <= 0.2), spreads picks
over the 6 classes and three main-span size bins, and takes as target the main-span neuron in the
highest layer (most upstream inputs). Saves the first --n-prompts prompts of each community.
"""

import argparse
import gzip
import json
import os
import random
import urllib.request

BASE = "https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd"


def load(path_or_url):
    raw = urllib.request.urlopen(path_or_url).read() if path_or_url.startswith("http") else open(path_or_url, "rb").read()
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


p = argparse.ArgumentParser()
p.add_argument("--index", default="data/goodfire/index.json")
p.add_argument("--per-bin", type=int, default=1)
p.add_argument("--extra", type=int, default=2, help="extra random picks to reach ~20")
p.add_argument("--n-prompts", type=int, default=5)
p.add_argument("--out", default="data/targets_step1.json")
args = p.parse_args()

idx = load(args.index)
ok = [c for c in idx["communities"] if c["nec_med"] >= 0.7 and c["suff_med"] <= 0.2]
bins = {"2-4": (2, 4), "5-10": (5, 10), "11-40": (11, 40)}
rng = random.Random(0)
picked = []
for cls in [c["id"] for c in idx["classes"]]:
    for name, (lo, hi) in bins.items():
        pool = [c for c in ok if c["class"] == cls and lo <= c["n_neurons"] <= hi and c not in picked]
        picked += rng.sample(pool, min(args.per_bin, len(pool)))
rest = [c for c in ok if c not in picked and c["n_neurons"] <= 40]
picked += rng.sample(rest, args.extra)

out = []
for c in picked:
    d = load(f"{BASE}/communities/{c['id']}.json")
    span = set(d["main_span"]["layers"])
    members = [(n["layer"], n["idx"]) for n in d["neurons"] if n["layer"] in span]
    L, i = max(members)
    out.append({"community": c["id"], "name": c["name"], "class": c["class"], "n_main_span": len(members),
                "main_span": sorted(span), "nec_med": c["nec_med"], "suff_med": c["suff_med"],
                "target": [L, i], "members": members,
                "prompts": [{"id": q["id"], "text": q["t"], "nec": q.get("n")} for q in d["prompts"][:args.n_prompts]]})
    print(c["id"], c["class"], len(members), "target", L, i, "|", c["name"][:60])

os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump({"source": BASE, "communities": out}, open(args.out, "w"), indent=1)
print(f"{len(out)} targets, {len(ok)} of {len(idx['communities'])} communities pass the median tests")
