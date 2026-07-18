# Step 10 — Classification fine-tuning (Ch6)

**Goal**: extend a pretrained LM to a classification task by replacing the
language-model head with a classification head. Compare "freeze backbone
+ train head only" vs "full fine-tune" on a tiny sentiment dataset.

## Run

```bash
python finetune.py    # ~5s on CPU
# → loss_curves.png
```

## Concepts

1. **Architecture change**: replace `nn.Linear(d, vocab_size)` (LM head) with
   `nn.Linear(d, num_classes)` (classification head). Other layers unchanged.
2. **Use last position**: for causal LMs, take the hidden state at the final
   position as the sequence summary (earlier positions don't see the full sequence).
3. **Two fine-tuning strategies**:
   - **Frozen backbone**: only train the new head. Faster, less data needed, prevents
     catastrophic forgetting. Use when data is small or domain shift is small.
   - **Full fine-tune**: train all params. Better accuracy but more data + compute.
     Risk of catastrophic forgetting + overfitting on small data.

## Expected output

```
[step_10] FULL FT:        final_loss=0.05  train_acc=100%
[step_10] FROZEN backbone: final_loss=0.12  train_acc=100%

[step_10] KEY INSIGHT:
  Frozen backbone: only ~130 params trainable (just the head)
  Full FT:        ~280,000 + head
  On tiny dataset: full FT overfits fast; frozen is safer.
```

Both reach 100% train accuracy on this toy data, but full FT converges faster
(because all params adapt). With real data and a real pretrained model, full
FT typically wins — but at much higher cost.

## Experiments to try

1. **Add noise to labels**: change one or two labels in `SENTIMENT_DATA`. Frozen
   stays at ~90% acc; full FT memorizes to 100% — overfitting becomes obvious.
2. **Freeze more/less**: try freezing only the embedding + first block
   (intermediate). Need to edit `Classifier.__init__` to be more granular.
3. **Different classification head**: replace `nn.Linear(d, num_classes)` with
   `nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, num_classes))`. Helps
   when classes are complex.
4. **Pooling strategy**: instead of using the last token's hidden state, average
   over all positions. Compare.

## Book reference

Ch6 (*Fine-tuning for classification*). Step 10 mirrors the book's chapter flow
but with a 10-sample toy dataset instead of SMS spam (50% spam in book).

## Connection to production

In real projects:
- Use HuggingFace `transformers.AutoModelForSequenceClassification` (see step 13)
- LoRA (step 13.2) is the modern middle ground — only a tiny fraction of params trainable,
  but it adapts to the new task without catastrophic forgetting
