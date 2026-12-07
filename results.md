# Do other neurons take over when a neuron community is ablated?

**Short answer: no.** When we switch off one of Goodfire's neuron communities in Llama-3.1-8B, part of the lost effect on the next-token logit often comes back. But it comes back through neurons that *read* the switched-off neurons, plus attention heads, not through other neurons stepping in. When we also hold those readers fixed, the recovery mostly disappears and nothing else replaces it. In 3 of 13 communities the opposite happens: the logit falls 3.4–3.8 times as much as the community's own direct effect.

## Background

**Goodfire's communities.** Goodfire found thousands of neuron communities in Llama-3.1-8B: small groups of neurons that repeatedly work together on one behaviour, such as grammatical agreement, arithmetic, in-context copying and text formatting ([Shilov et al. 2026](https://www.goodfire.com/research/neuron-communities)). They tested each community by switching it off and checking that the next-token distribution changes a lot. They released the neurons, the layers where each community acts, and 100 test prompts for each. Their tests show a community is needed on those prompts, but not what the rest of the model does once it is gone.

**Recovery after ablation.** Language models are known to partly "self-repair" when components are removed:
- In the indirect-object-identification (IOI) task in GPT-2 small, backup name-mover heads take over when the main name-mover heads are ablated ([Wang et al. 2022](https://arxiv.org/abs/2211.00593)).
- Ablating one attention layer makes later layers compensate, the "Hydra effect" ([McGrath et al. 2023](https://arxiv.org/abs/2307.15771)).
- Part of the repair comes from final-LayerNorm rescaling and a few "anti-erasure" neurons ([Rushing and Nanda 2024](https://arxiv.org/abs/2402.15390)).
- [Ahmad et al. 2026](https://arxiv.org/abs/2610.02173) argue that most of this "compensation" is coupling already present in the clean model, not something switched on by the ablation.
- Our own pilot on Llama-3.2-1B IOI ablated the IOI heads from [Haider et al. 2026](https://arxiv.org/abs/2512.10903). The logit difference came back almost fully, carried mainly by MLP layers 14–15 (about 0.6 of the heads' 0.7 direct effect).

Almost all of this work is at the level of attention heads or whole layers. We asked the same question for individual neurons, using Goodfire's communities as the thing removed.

## What we did

- **Model and communities.** Llama-3.1-8B base (fp32), with the neuron communities Goodfire released for it. For each community we ablate only its *main-span* members, the set Goodfire certified as necessary, at the last token position.
- **Prompts not selected for the effect.** Goodfire's own prompts were all chosen because ablating the community matters (KL ≥ 0.7), which filters out cases where the model compensates. So we sampled 19,660 random prompts from the same three corpora. A prompt counts for a community when at least 2 of its main-span members are among the top-5 neurons at their layer by attribution to the predicted token. That gave 882 (prompt, community) pairs across 17 communities.
- **Exact accounting.** The top-1 logit splits exactly into embedding + attention heads + individual neurons. The members' **direct effect** is how much the logit would drop if only their own outputs changed. After ablation we split the actual change by source:
  - **readers**: the 100 neurons whose activation depends most on the members' outputs, by a first-order score;
  - other neurons, split by whether they were already among the top-100 contributors;
  - attention heads;
  - community members outside the main span.
  
  Every split is checked: the parts add up to the model's logit within 5e-5.
- **Ablate the members** (zero, mean, or resample) and see how much of the direct effect "comes back", and from which source.
- **Hold either all readers or all attention outputs at the last position constant at their clean values** and repeat ablation. This tests causally whether they carry what comes back.

Headline numbers below are pooled over the 212 pairs where the direct effect is at least 0.5 logits. "Share that comes back" = (actual change − direct effect) / |direct effect|. Positive means the logit falls less than the direct effect, and 1 means full recovery. Negative means it falls more.

## Results

### 1. On most random prompts the community barely matters

The median direct effect is 0.13 logits and the median KL is 0.001. Only 75 of 882 pairs (8.5%) pass Goodfire's necessity test, and 54 of those belong to a single community (228771). This holds even though every pair was chosen because the members rank among the top-5 by attribution.

### 2. Communities fall into two groups

In 8 of the 13 communities with enough pairs, the logit falls by only 20–60% of the direct effect: 38–81% comes back. In 3 communities (205227, 225483, 228771) it falls 3.4–3.8× the direct effect. Zero and mean ablation agree; resample differs mainly for 225483 and 228771.

![Step 6 per community](figures/2026-12-04_step6_by_community.png)

Prompts that pass the necessity test sit mostly in the second group. They drop about 3× the direct effect, as on Goodfire's own prompts, where the drop was about 4×. Prompts that fail the test have a median of 56% coming back.

![Step 6 by subset](figures/2026-12-04_step6_subsets.png)

### 3. What comes back runs through readers and heads, not other neurons

In the 8 communities where the logit falls less, the top-100 readers supply 0.23–0.70 of the direct effect and heads up to 0.34. Neurons that don't read the members contribute at most about ±0.1. In two communities, members outside the main span also help (0.25 and 0.40).

![Step 6 sources](figures/2026-12-04_step6_sources.png)

The neurons that move most toward the clean logit were already big contributors. 76% are among the top-100 clean contributors, and only 6% rank 1,000th or lower. Newly recruited neurons are rare.

![Step 6 movers](figures/2026-12-04_step6_movers.png)

### 4. Holding the readers fixed removes the recovery, and nothing replaces it

| 8 communities that fall less (90 pairs) | share that comes back |
|---|---|
| nothing held | 0.68 |
| top-100 readers held at clean | 0.24 |
| attention held at clean | 0.56 |

![Step 7 per community](figures/2026-12-04_freeze-step7_by_community.png)

Holding the readers cuts what comes back by about two thirds. The rest is heads (0.19) and out-of-span members (0.10), and neither changes. Non-readers stay within ±0.06 in every condition: blocking the main route does not reveal a backup.

![Step 7 sources](figures/2026-12-04_freeze-step7_sources.png)

Pair by pair, holding the readers lowers recovery on 90 of 96 pairs; the median goes from 0.66 to 0.19.

![Step 7 per pair](figures/2026-12-04_freeze-step7_per_pair.png)

In the 3 communities where the logit falls further, holding the readers barely helps (−2.70 → −2.41). Holding attention cuts the extra drop by about half in 228771 and by 80% in 205227. In 225483 it runs through neurons outside both the reader set and the clean top-100.

## What it means

- **No takeover.** Other neurons do not take over a community's role. What looks like recovery is the community's own downstream neurons pushing against the loss: once the members are gone, their readers stop doing whatever partly offset them. No other neurons step in, even when that route is blocked. This fits Ahmad et al.'s view that compensation runs through couplings already present in the clean model, not through new paths.
- **Two kinds of community.** Most communities' effects are partly cancelled downstream. A few are amplified downstream, through heads and through neurons that read them only indirectly. Whether the effect is cancelled or amplified differs by community.
- **The necessity filter picks the amplified cases.** Prompts chosen because ablation matters are mostly the ones where the effect grows downstream. Results measured only on such prompts (step 5, about 4× the direct effect) would overstate how much a community matters on typical text.
- **Same picture at the single-neuron level.** Earlier, for single target neurons:
  - about 13% of a neuron's lost input came back when its top inputs were removed, and readers of an ablated neuron kept about 4% of their lost input;
  - both were no more than for random neurons with a similar effect.

**How much of this follows from how communities are defined?** Goodfire build communities from neurons that rank in the same per-layer top-5 by attribution to the predicted token, then keep groups whose ablation changes the output (KL ≥ 0.7). Three of our results follow from that:
- Most random prompts depend little on the community, because a layer's top-5 need not be large. Goodfire report communities pass their tests on 10.3% of held-out prompts; our necessity pass rate is 8.5%.
- Prompts that pass the necessity test show the effect amplified downstream. That is a selection effect.
- Some backup lives inside the community: neurons doing the same job are attributed together, so they get grouped. Goodfire call this "redundant voting". We see it in out-of-span members recovering 0.25 and 0.40 of the direct effect in two communities.

Clustering sees only the clean model, so a backup that switches on only after the community is removed would never be grouped with it. Such backups are allowed by the definition; we found none, even with the readers held fixed. Readers also carry most of what comes back, or which communities cancel and which amplify. The attribution score already includes linearized downstream effects, so readers pushing back may come from ablation acting nonlinearly. 

## Caveats

- **Readers are a first-order label.** It misses neurons that read the members only through other neurons, which is likely what drives 225483. That part is inferred, not checked.
- **Thin data for some communities.** Several have only 2–14 pairs. Per-community numbers for 162431, 194624, 216325 and 227186 are noisy.
- **Last position only.** Ablations are at the last token only, on one model.
- **No random control.** We did not run one, because non-readers showed no recovery to compare against.