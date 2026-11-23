"""Build the step-2 targets file: step-1 targets, each prompt with its location in the rebuilt corpora.

Adds, per prompt: Goodfire's per-prompt scores (n = necessity KL, s = sufficiency KL), the corpus next token x,
their clean top-3 next tokens (b) and community-ablated top-3 (a), and where the full prefix is
(corpus, doc_row, pos; several candidates when the released text occurs more than once). Token ids are filled
in on the pod by `rebuild_prefixes.py extract`, which re-streams the corpora.
"""

import argparse
import gzip
import json
import urllib.request

BASE = "https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd"
CORPUS = {"fineweb_ds485": "fineweb", "wiki_ds485": "wiki", "finemath_ds485": "finemath"}

p = argparse.ArgumentParser()
p.add_argument("--targets", default="data/targets_step1.json")
p.add_argument("--located", nargs="+", required=True, help="locate outputs; later files override earlier ones")
p.add_argument("--replace", nargs="*", default=[], help="old_id:new_id pairs")
p.add_argument("--out", default="data/targets_step2.json")
a = p.parse_args()

loc = {}
for f in a.located:
    for line in open(f):
        r = json.loads(line)
        if "pos" in r:
            cands = r.get("candidates") or [r]
            loc[r["id"]] = [{"corpus": CORPUS[c["corpus_dir"].rstrip("/").split("/")[-1]], "doc_row": c["doc_row"],
                             "pos": c["pos"]} for c in cands]
repl = dict(x.split(":") for x in a.replace)

spec = json.load(open(a.targets))
out = []
for c in spec["communities"]:
    raw = urllib.request.urlopen(f"{BASE}/communities/{c['community']}.json").read()
    d = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    by_id = {q["id"]: q for q in d["prompts"]}
    top = lambda lst: [[d["tokens"][i], pr] for i, pr in lst]
    prompts = []
    for q in c["prompts"]:
        pid = repl.get(q["id"], q["id"])
        g = by_id[pid]
        if pid not in loc:
            print("not located, dropped:", pid)
            continue
        prompts.append({"id": pid, "text": g["t"], "n": g["n"], "s": g["s"], "x": g["x"],
                        "b": top(g["b"]), "a": top(g["a"]), "where": loc[pid]})
    out.append({k: c[k] for k in ("community", "name", "class", "target", "members", "main_span", "n_main_span")}
               | {"prompts": prompts})
json.dump({"source": BASE, "communities": out}, open(a.out, "w"), indent=1)
n = sum(len(c["prompts"]) for c in out)
print(f"{len(out)} communities, {n} prompts, {sum(len(q['where']) > 1 for c in out for q in c['prompts'])} ambiguous")
