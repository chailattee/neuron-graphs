"""Rebuild Goodfire's full prompt prefixes for one corpus and check them against the released 200-character text.

Their released prompt text is (we infer) the last 200 characters of the document prefix the model saw. Their
pipeline is seeded, so we redo it:
  tokens: stream the HF dataset, ds.shuffle(seed, buffer_size=20000), skip texts < 200 chars, tokenize with BOS,
          truncate to 4096 tokens, keep the first n_docs  (their data/tokens.py)
  sample: rng = default_rng(seed); choose n positions uniformly without replacement over all positions >= 1 of
          every doc, sort, map to (row, pos), then permute  (their data/manifest.py)
  ids:    the held-out world lays fineweb, wiki, finemath manifests end to end (their data/combine.py); we assume a
          prompt id 'p<k>' is index k into that combined manifest.

  python rebuild_prefixes.py tokens --hf-dataset wikimedia/wikipedia --hf-config 20231101.en --n-docs 400000 --out ../data/rebuild/wiki
  python rebuild_prefixes.py match  --dir ../data/rebuild/wiki --n-prompts 2500000 --seed 3 --id-offset 5000000 --prompts ../data/targets_step1.json
"""

import argparse
import gzip
import json
import os
import time

import numpy as np


def cmd_tokens(a):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    ds = load_dataset(a.hf_dataset, a.hf_config, split="train", streaming=True)
    ds = ds.shuffle(seed=a.seed, buffer_size=a.shuffle_buffer)
    counts, n, t0 = [], 0, time.time()
    ftok = open(os.path.join(a.out, "tokens.int32"), "wb")
    ftxt = gzip.open(os.path.join(a.out, "texts.jsonl.gz"), "wt", compresslevel=3)
    batch = []

    def flush(batch):
        nonlocal n
        enc = tok([t for t in batch], add_special_tokens=True, truncation=True, max_length=a.max_length)["input_ids"]
        for text, ids in zip(batch, enc):
            if len(ids) < 2 or n >= a.n_docs:
                continue
            ftok.write(np.asarray(ids, dtype=np.int32).tobytes())
            ftxt.write(json.dumps(text) + "\n")
            counts.append(len(ids))
            n += 1

    for ex in ds:
        text = ex.get("text") or ""
        if len(text) < a.min_chars:
            continue
        batch.append(text)
        if len(batch) >= 1000:
            flush(batch); batch = []
            if n % 20000 == 0:
                print(f"{n:,} docs, {sum(counts):,} tokens, {(time.time() - t0) / 60:.1f} min", flush=True)
            if n >= a.n_docs:
                break
    if batch and n < a.n_docs:
        flush(batch)
    ftok.close(); ftxt.close()
    np.save(os.path.join(a.out, "counts.npy"), np.asarray(counts, dtype=np.int64))
    json.dump({"hf_dataset": a.hf_dataset, "hf_config": a.hf_config, "seed": a.seed, "n_docs": n,
               "shuffle_buffer": a.shuffle_buffer, "min_chars": a.min_chars, "max_length": a.max_length,
               "tokens": int(sum(counts)), "minutes": (time.time() - t0) / 60},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"done: {n:,} docs, {sum(counts):,} tokens")


def sample(counts, n, seed):
    """Their data/manifest.py, line for line."""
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


def load_prompts(paths):
    out = {}
    for p in paths:
        raw = open(p, "rb").read()
        d = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        if "communities" in d:  # targets file from pick_targets.py
            for c in d["communities"]:
                for q in c["prompts"]:
                    out[q["id"]] = q["text"]
        else:  # a Goodfire community file
            for q in d["prompts"]:
                out[q["id"]] = q["t"]
    return out


def cmd_match(a):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    counts = np.load(os.path.join(a.dir, "counts.npy"))
    starts = np.concatenate([[0], np.cumsum(counts)])
    toks = np.memmap(os.path.join(a.dir, "tokens.int32"), dtype=np.int32, mode="r")
    prompts = load_prompts(a.prompts)
    mine = {pid: t for pid, t in prompts.items() if a.id_offset <= int(pid[1:]) < a.id_offset + a.n_prompts}
    print(f"{len(counts):,} docs; {len(mine)} of {len(prompts)} prompts have ids in this corpus's range")
    row, pos = sample(counts, a.n_prompts, a.seed)
    res = []
    for pid, t in sorted(mine.items()):
        k = int(pid[1:]) - a.id_offset
        r, p = int(row[k]), int(pos[k])
        ids = toks[starts[r]: starts[r] + p + 1]
        text = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        res.append({"id": pid, "row": r, "pos": p, "n_prefix_tokens": p + 1, "match": text.endswith(t),
                    "released_tail": t[-60:], "rebuilt_tail": text[-60:]})
    n_match = sum(x["match"] for x in res)
    print(f"sampling match: {n_match} of {len(res)} prompts (rebuilt prefix ends with the released text)")
    found = None
    if a.search_texts:
        # independent of the sampling: is each released snippet inside any rebuilt document?
        want = {x["id"]: mine[x["id"]] for x in res}
        found = {pid: None for pid in want}
        with gzip.open(os.path.join(a.dir, "texts.jsonl.gz"), "rt") as f:
            for i, line in enumerate(f):
                text = json.loads(line)
                for pid, t in want.items():
                    if found[pid] is None and t[-120:] in text:
                        found[pid] = i
        for x in res:
            x["snippet_in_doc"] = found[x["id"]]
        print(f"snippet found in some rebuilt doc: {sum(v is not None for v in found.values())} of {len(found)}")
    os.makedirs(a.out, exist_ok=True)
    json.dump({"dir": a.dir, "seed": a.seed, "n_prompts": a.n_prompts, "id_offset": a.id_offset,
               "numpy": np.__version__, "n_checked": len(res), "n_match": n_match, "prompts": res},
              open(os.path.join(a.out, f"match_seed{a.seed}.json"), "w"), indent=1)


def cmd_locate(a):
    """Find each released prompt text inside the rebuilt documents and recover its full prefix token ids.

    Independent of the sampling and of how prompt ids map to manifest rows: the released text ends at the target
    token, so its end in the document text gives the target's character offset, and the tokenizer's offset mapping
    gives the target's token position. Writes one JSON line per prompt with the prefix ids (BOS through target)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = load_prompts(a.prompts)
    # drop the first few characters: a 200-character cut can start inside a character the decoder rendered oddly
    keys = {pid: t[5:] if len(t) >= 200 else t for pid, t in prompts.items()}
    hits = {pid: [] for pid in prompts}
    for d in a.dirs:
        with gzip.open(os.path.join(d, "texts.jsonl.gz"), "rt") as f:
            for row, line in enumerate(f):
                text = json.loads(line)
                for pid, k in keys.items():
                    i = text.find(k)
                    while i != -1:
                        hits[pid].append((d, row, i + len(k), text))
                        i = text.find(k, i + 1)
    out, n_ok = [], 0
    for pid, t in sorted(prompts.items()):
        rec = {"id": pid, "released_len": len(t), "n_hits": len(hits[pid])}
        cands = []
        for d, row, cend, text in hits[pid]:
            enc = tok(text, add_special_tokens=True, truncation=True, max_length=4096, return_offsets_mapping=True)
            ends = [j for j, (s, e) in enumerate(enc["offset_mapping"]) if e == cend and e > 0]
            for j in ends:
                ids = enc["input_ids"][: j + 1]
                dec = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                cands.append({"corpus_dir": d, "doc_row": row, "pos": j, "n_prefix_tokens": j + 1,
                              "decoded_tail_matches": dec.endswith(t) or dec.endswith(keys[pid]), "prefix_ids": ids})
        good = [c for c in cands if c["decoded_tail_matches"]]
        rec["n_candidates"] = len(good)
        if len(good) >= 1:
            rec.update(good[0]); n_ok += 1
        if len(good) > 1:  # resolved later by comparing each candidate's top-1 next token with Goodfire's
            rec["candidates"] = [{k: c[k] for k in ("corpus_dir", "doc_row", "pos", "prefix_ids")} for c in good]
        out.append(rec)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    lens = sorted(r["n_prefix_tokens"] for r in out if "n_prefix_tokens" in r)
    print(f"located {n_ok} of {len(out)} prompts; ambiguous (>1 candidate): {sum(r['n_candidates'] > 1 for r in out)}")
    if lens:
        print(f"prefix tokens: min {lens[0]}, median {lens[len(lens) // 2]}, max {lens[-1]}")


CORPORA = {"fineweb": ("HuggingFaceFW/fineweb-edu", "sample-10BT"), "wiki": ("wikimedia/wikipedia", "20231101.en"),
           "finemath": ("HuggingFaceTB/finemath", "finemath-4plus")}


def cmd_extract(a):
    """Fill in prefix token ids for a targets file from prep_targets.py by re-streaming each corpus.

    Row numbering follows the tokens stage: a text counts as a row when it has >= min_chars characters (every such
    text tokenizes to >= 2 ids, so the tokens stage's other filter never fires). Only the needed rows are tokenized,
    and streaming stops after the highest needed row. Each prefix is checked against the released text."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    spec = json.load(open(a.targets))
    wheres = [(q, w) for c in spec["communities"] for q in c["prompts"] for w in q["where"]]
    for corpus, (name, cfg) in CORPORA.items():
        need = {}
        for q, w in wheres:
            if w["corpus"] == corpus:
                need.setdefault(w["doc_row"], []).append((q, w))
        if not need:
            continue
        last, t0 = max(need), time.time()
        ds = load_dataset(name, cfg, split="train", streaming=True).shuffle(seed=a.seed, buffer_size=a.shuffle_buffer)
        row = -1
        for ex in ds:
            text = ex.get("text") or ""
            if len(text) < a.min_chars:
                continue
            row += 1
            if row in need:
                ids = tok(text, add_special_tokens=True, truncation=True, max_length=a.max_length)["input_ids"]
                for q, w in need[row]:
                    w["prefix_ids"] = ids[: w["pos"] + 1]
                    dec = tok.decode(w["prefix_ids"], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    w["tail_ok"] = dec.endswith(q["text"]) or dec.endswith(q["text"][5:])
            if row >= last:
                break
        ok = sum(w.get("tail_ok", False) for ws in need.values() for _, w in ws)
        print(f"{corpus}: streamed {row + 1:,} rows in {(time.time() - t0) / 60:.1f} min; tail matches {ok} of "
              f"{sum(len(v) for v in need.values())}", flush=True)
    json.dump(spec, open(a.out, "w"))
    bad = [q["id"] for q, w in wheres if not w.get("tail_ok")]
    print(f"prompts with a failed or missing prefix: {sorted(set(bad))}")


p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
x = sub.add_parser("extract")
x.add_argument("--targets", required=True)
x.add_argument("--seed", type=int, default=2)
x.add_argument("--shuffle-buffer", type=int, default=20_000)
x.add_argument("--min-chars", type=int, default=200)
x.add_argument("--max-length", type=int, default=4096)
x.add_argument("--model", default="meta-llama/Llama-3.1-8B")
x.add_argument("--out", required=True)
l = sub.add_parser("locate")
l.add_argument("--dirs", nargs="+", required=True)
l.add_argument("--prompts", nargs="+", required=True)
l.add_argument("--model", default="meta-llama/Llama-3.1-8B")
l.add_argument("--out", required=True)
t = sub.add_parser("tokens")
t.add_argument("--hf-dataset", required=True)
t.add_argument("--hf-config", default=None)
t.add_argument("--n-docs", type=int, required=True)
t.add_argument("--seed", type=int, default=2)
t.add_argument("--shuffle-buffer", type=int, default=20_000)
t.add_argument("--min-chars", type=int, default=200)
t.add_argument("--max-length", type=int, default=4096)
t.add_argument("--model", default="meta-llama/Llama-3.1-8B")
t.add_argument("--out", required=True)
m = sub.add_parser("match")
m.add_argument("--dir", required=True)
m.add_argument("--n-prompts", type=int, required=True)
m.add_argument("--seed", type=int, default=3)
m.add_argument("--id-offset", type=int, required=True)
m.add_argument("--prompts", nargs="+", required=True)
m.add_argument("--search-texts", action="store_true")
m.add_argument("--model", default="meta-llama/Llama-3.1-8B")
m.add_argument("--out", required=True)
a = p.parse_args()
{"tokens": cmd_tokens, "match": cmd_match, "locate": cmd_locate, "extract": cmd_extract}[a.cmd](a)
import sys; sys.stdout.flush(); sys.stderr.flush()
os._exit(0)  # datasets streaming can leave a thread that blocks normal exit
