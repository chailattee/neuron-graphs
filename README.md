# Recovery in Goodfire's neuron communities

see [results.md](results.md)

When MLP neurons in Llama-3.1-8B are ablated, how much of their effect comes back, and is it carried by neurons that were absent before or by neurons already contributing that got stronger? Asked for single target neurons (their inputs and readers) and for released neuron communities.

Method: split a target neuron's gate and up pre-activations exactly into embedding, per-head and per-neuron terms (RMSNorm scale held at its actual value), on the clean and the ablated forward pass, and compare term by term. Ablations are zero, mean and resample, each with a matched random control.

## Scripts

- `split.py`: exact input split for target neurons; checks the terms sum to the model's pre-activation.
- `pick_targets.py`, `prep_targets.py`: choose target neurons from the communities and build the targets files in `data/`.
- `rebuild_prefixes.py`: rebuild the full document prefixes behind the released prompt text.
- `ablate_inputs.py`: ablate a target's top-k inputs and split what comes back by source (step 2).
- `ablate_target.py`: ablate the target and follow its top readers (step 3).
- `pilot_a.py`, `decompose.py`, `ioi.py`: IOI self-repair pilot on Llama-3.2-1B (finished, no longer used).

Runs are in `runs/` (see `runs/README.md`). The plan, results index and write-ups are kept outside this repo.
