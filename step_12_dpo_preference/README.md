# Step 12 — DPO preference tuning (Ch8)

**Goal**: implement DPO from scratch. Show how a single loss on preference
triples `(prompt, chosen, rejected)` trains a policy to prefer `chosen`
without needing a reward model or PPO.

## Run

```bash
python dpo.py   # ~10s on CPU
# → dpo_curves.png (loss + reward margin over time)
```

## The DPO loss (one line)

```python
L = -logsigmoid(beta * (log_pi(prompt, chosen)        - log_pi(prompt, rejected)
                       - log_pi_ref(prompt, chosen)   + log_pi_ref(prompt, rejected)))
```

`policy` is trainable; `ref` is the **frozen** reference model. The
"reward margin" `log_pi(chosen) - log_pi(rejected)` should grow during
training; the reference terms prevent the policy from drifting too far.

## Expected output

```
[step_12] final DPO loss: 0.65  (from 0.69)
[step_12] reward margin (chosen - rejected): 0.42  (from -0.05)
```

Loss goes down; reward margin grows. The policy now scores `chosen` higher
than `rejected` even though the loss is just one binary signal per triple.

## DPO vs RLHF (PPO)

| | RLHF (PPO) | DPO |
|---|---|---|
| Stages | SFT → reward model → PPO | SFT → DPO |
| Models trained | 3 (policy + reward + value) | 1 (policy only) |
| Reward model | required | not needed |
| On-policy sampling | required | not needed |
| Stability | notoriously unstable | much simpler |
| Quality (in practice) | slightly better on hard tasks | competitive on most tasks |

## Experiments to try

1. **Beta sweep**: try `BETA = 0.01` (loose, policy drifts more), `BETA = 1.0` (strict,
   policy barely moves). Trade-off: how much do you trust the preference signal?
2. **Reference model**: try initializing `ref` to a *different* random seed
   (not a copy of `policy`). The DPO paper assumes the reference is the SFT
   model before RLHF; here we use the same random init for simplicity.
3. **Add SFT loss**: mix DPO loss with a small SFT loss on the chosen completions.
   This often improves practical quality (called "DPO + SFT" or "ORPO").
4. **More preference data**: add 20-50 more triples. Watch reward margin.

## Book reference

Ch8 (*Fine-tuning with human feedback*). The book uses PPO; this step implements
DPO instead because (a) much simpler (~50 LOC), (b) competitive quality, (c)
no external dependencies.

## Connection to production

Real DPO uses HuggingFace TRL's `DPOTrainer` (see step 13). Under the hood
it's the same loss; TRL just handles batching, distributed training, and
checkpointing.
