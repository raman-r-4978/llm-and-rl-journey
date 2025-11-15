# Reward Modeling

## Overview

A **reward model** (RM) is a learned function that predicts human preferences:

```
RM(prompt, response) → scalar score
```

**Purpose**: Convert subjective human judgments into an automatic signal for RL.

**Key Insight**: You're not predicting "true quality"—you're predicting **relative preferences** from your specific annotator pool.

## The Preference Data Pipeline

### 1. Generate Responses

Given a prompt, sample multiple responses:

```python
prompt = "Explain quantum entanglement to a 10-year-old"

responses = []
for _ in range(K):  # K = 4-8 typically
    response = model.generate(prompt, temperature=1.0)
    responses.append(response)
```

**Why multiple?** You need variation to learn preferences. Identical responses teach nothing.

### 2. Collect Pairwise Preferences

Humans compare pairs and pick the better one:

```
Response A: [Technical explanation with jargon]
Response B: [Simple analogy-based explanation]

Which is better? → B
```

**Data format**:
```python
{
    "prompt": "...",
    "chosen": "Response B",
    "rejected": "Response A"
}
```

### 3. How Many Comparisons?

**Minimum viable**: 1,000 comparisons
**Good performance**: 10,000-50,000 comparisons
**Production scale**: 100,000+ comparisons

**Key insight**: Quality > quantity. Noisy preferences destroy RM quality.

## The Bradley-Terry Model

Most RMs use the Bradley-Terry framework:

```
P(response_i > response_j) = σ(RM(i) - RM(j))
```

Where σ is the sigmoid function.

**Intuition**: The probability that response i is preferred over response j is a sigmoid of their reward difference.

### Training Objective

```python
def reward_model_loss(prompt, chosen, rejected):
    r_chosen = reward_model(prompt, chosen)
    r_rejected = reward_model(prompt, rejected)

    # Bradley-Terry loss
    loss = -log_sigmoid(r_chosen - r_rejected)

    return loss
```

**What this does**: Pushes chosen responses to have higher rewards than rejected ones.

## Model Architecture

### Approach 1: Sequence Classification Head

Start with your base LLM, add a scalar head:

```python
class RewardModel(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        self.reward_head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.base_model(
            input_ids,
            attention_mask,
            output_hidden_states=True
        )

        # Get last token's hidden state
        last_hidden = outputs.hidden_states[-1][:, -1, :]

        # Scalar reward
        reward = self.reward_head(last_hidden)
        return reward
```

**Why last token?** It has seen the entire sequence via causal attention.

### Approach 2: Pooling Strategies

Alternative: Pool over all tokens instead of just the last:

```python
# Mean pooling
hidden_states = outputs.hidden_states[-1]
pooled = hidden_states.mean(dim=1)
reward = self.reward_head(pooled)
```

**Empirical finding**: Last token works best for autoregressive models. Mean pooling works for encoder models (BERT-style).

## Training Details

### Learning Rate

```python
learning_rate = {
    "Full fine-tuning": 1e-5 to 3e-5,
    "LoRA": 1e-4 to 3e-4,
}
```

**Tip**: Start with 1e-5 and increase if training is too slow.

### Epochs

```python
num_epochs = 1  # Usually just 1 epoch!
```

**Why?** RMs overfit quickly. One pass is usually enough.

**Exception**: If you have <5,000 comparisons, try 2-3 epochs.

### Batch Size

```python
# Batch size in terms of comparisons
batch_size = 32-64
```

Larger is better for stability, but diminishing returns beyond 64.

### Data Augmentation

Flip the pairs to double your data:

```python
# Original
(prompt, chosen, rejected)

# Augmented
(prompt, rejected, chosen)  # Loss should be negative
```

**Result**: 2x data for free, but be careful—this assumes symmetry.

## Handling Disagreement

Annotators disagree ~20-40% of the time. How to handle?

### Strategy 1: Majority Vote

```python
# Collect 3-5 annotations per pair
# Use majority preference
if votes_for_A > votes_for_B:
    chosen = A
```

**Pros**: Simple, robust
**Cons**: Throws away information about confidence

### Strategy 2: Weighted by Agreement

```python
# If 5/5 annotators agree: weight = 1.0
# If 3/5 annotators agree: weight = 0.6
weight = agreement_ratio
loss = weight * loss_fn(chosen, rejected)
```

**Pros**: Captures uncertainty
**Cons**: Requires multiple annotations (expensive)

### Strategy 3: Discard High-Disagreement

```python
if agreement_ratio < 0.6:
    skip_example()
```

**Pros**: Clean signal
**Cons**: Wastes data, might create blind spots

**Best practice**: Use Strategy 2 if budget allows, else Strategy 1.

## Calibration & OOD Detection

**Critical problem**: RMs are confident on out-of-distribution inputs.

### Calibration Check

```python
# Group predictions into bins
bins = [0-0.5, 0.5-0.6, ..., 0.9-1.0]

for bin in bins:
    predicted_prob = bin.mean()
    actual_accuracy = bin.accuracy()

    # Ideally: predicted_prob ≈ actual_accuracy
    calibration_error = abs(predicted_prob - actual_accuracy)
```

**Well-calibrated**: If RM says 70% confident, it should be right 70% of the time.

### Improving Calibration

1. **Temperature scaling**:
```python
# After training, tune temperature T
calibrated_prob = sigmoid((r_chosen - r_rejected) / T)
```

2. **Ensembling**:
```python
# Train 3-5 RMs with different seeds
reward = mean([rm1(x), rm2(x), rm3(x)])
uncertainty = std([rm1(x), rm2(x), rm3(x)])
```

High uncertainty = don't trust this reward.

### OOD Detection

Detect when the RM is evaluated on unfamiliar inputs:

```python
# Compute embedding distance to training data
dist_to_train = nearest_neighbor_distance(embedding, train_embeddings)

if dist_to_train > threshold:
    # This is OOD, reward is unreliable
    flag_for_human_review()
```

## Evaluation

### Hold-Out Accuracy

Standard metric:

```python
correct = 0
total = 0

for (prompt, chosen, rejected) in val_set:
    if RM(prompt, chosen) > RM(prompt, rejected):
        correct += 1
    total += 1

accuracy = correct / total
```

**Good accuracy**: 60-70% (random is 50%)
**Great accuracy**: 70-80%
**SOTA accuracy**: 80-85%

**Reality check**: Even 70% accuracy can work well for RL if the RM is well-calibrated.

### Agreement with Held-Out Annotators

The gold standard: How often does the RM agree with new human annotators?

```python
# Collect fresh annotations on val set
human_pref = get_human_preference(prompt, response_A, response_B)
model_pref = RM(prompt, response_A) > RM(prompt, response_B)

agreement_rate = (human_pref == model_pref).mean()
```

**Target**: >70% agreement.

### Reward Distribution Analysis

Plot the distribution of rewards:

```python
rewards = [RM(prompt, response) for (prompt, response) in dataset]

plt.hist(rewards, bins=50)
plt.xlabel("Reward")
plt.ylabel("Count")
plt.show()
```

**Healthy distribution**: Roughly Gaussian, centered around 0
**Unhealthy**: Bimodal, extreme outliers, collapsed to a single value

---

## ✅ Tricks & Insights

### Data Collection Tricks

1. **"The sampling temperature matters"**:
   - Sample responses at T=1.0 or higher for diversity
   - Don't use greedy decoding—you'll get identical responses

2. **"Annotate diverse model outputs, not cherry-picked"**:
   - Include bad responses, mediocre responses, great responses
   - If you only annotate good vs. great, RM won't learn to penalize bad

3. **"Length controls are essential"**:
   - Without controls, RM learns "longer = better"
   - Either: control length during sampling, or explicitly annotate for conciseness

4. **"Domain coverage > example count"**:
   - 10K comparisons covering 20 domains > 50K comparisons from 3 domains

### Training Tricks

5. **"Normalize rewards during training"**:
```python
# Per-batch normalization
rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
```
   - Prevents reward scale from drifting
   - Stabilizes training

6. **"Regularize the reward scale"**:
```python
loss = bce_loss + λ * (rewards ** 2).mean()
```
   - Prevents reward explosion
   - Typical λ = 0.001 - 0.01

7. **"Use dropout even during RM training"**:
```python
reward_head = nn.Sequential(
    nn.Linear(hidden_size, hidden_size),
    nn.ReLU(),
    nn.Dropout(0.1),  # Prevents overfitting
    nn.Linear(hidden_size, 1)
)
```

8. **"Ensemble RMs trained on different subsets"**:
   - Split data into 3 parts, train 3 RMs
   - Average their predictions
   - Dramatically improves robustness

### Debugging Tricks

9. **"Check for degenerate solutions"**:
   - If RM always outputs the same score → collapsed
   - If RM perfectly separates chosen/rejected → overfit

10. **"Measure length correlation"**:
```python
correlation(response_length, RM_score)
# Should be <0.3 ideally
# >0.7 = severe length bias
```

11. **"Test on adversarial examples"**:
    - Repetitive text: "Hello. Hello. Hello. ..."
    - Nonsense: "asdfjkl zxcvbnm qwerty"
    - If RM gives these high scores → broken

---

## 🧠 Deep Intuitions

### Intuition 1: RMs Learn Annotator Heuristics

RMs don't learn "true quality." They learn whatever heuristics your annotators use:
- If annotators prefer longer responses → RM learns "longer = better"
- If annotators prefer formal language → RM learns "formal = better"
- If annotators have a bias → RM learns that bias

**Implication**: Your RM quality is capped by annotator quality. Invest in annotator training.

### Intuition 2: RMs are Overconfident Extrapolators

Bradley-Terry models have no notion of uncertainty. They'll confidently assign scores to:
- Nonsense text
- Adversarially crafted inputs
- Distribution shifts

**Implication**: Always assume RMs are unreliable at the tails. Use ensembles or explicit uncertainty quantification.

### Intuition 3: The Relative vs. Absolute Challenge

RMs are trained on **relative** comparisons (A > B) but used to output **absolute** scores.

**Problem**: The absolute scale is arbitrary and uncalibrated.

**Example**:
- RM(good_response) = 5.2
- RM(bad_response) = 5.1

The difference is tiny, but the RM is confident that one is better.

**Implication**: Don't rely on absolute reward magnitudes. Use reward differences and margins.

### Intuition 4: The RM is a Compressed Human

Think of the RM as a **learned approximation** of your annotator pool:
- It captures their average preferences
- It misses their nuanced reasoning
- It exaggerates their biases

**Implication**: RMs are useful tools but imperfect proxies. Human-in-the-loop validation is essential.

---

## ⚠️ Common Pitfalls

### Pitfall 1: Length Bias

**Symptom**: RM always prefers longer responses.

**Cause**: Annotators prefer longer responses, so the RM learns this.

**Fix**:
- Instruct annotators to prefer conciseness when appropriate
- Control response lengths during data collection
- Add explicit length penalty: `reward = RM(x) - α * length(x)`

### Pitfall 2: Reward Hacking During RL

**Symptom**: Policy generates responses that score high on RM but are obviously bad.

**Cause**: RM has blind spots; policy exploits them.

**Fix**:
- Use KL penalty to limit exploitation
- Ensemble multiple RMs
- Iteratively collect data on policy outputs and retrain RM

### Pitfall 3: Overfitting to Training Prompts

**Symptom**: High validation accuracy, but poor performance on new prompts.

**Cause**: RM memorizes specific prompts, not general preferences.

**Fix**:
- Ensure prompt diversity in training
- Regularize (dropout, weight decay)
- Evaluate on truly held-out prompts

### Pitfall 4: Ignoring Annotator Disagreement

**Symptom**: RM is overconfident, doesn't reflect human uncertainty.

**Cause**: Training on hard labels (chosen/rejected) without modeling uncertainty.

**Fix**:
- Weight examples by annotator agreement
- Train an ensemble to capture uncertainty
- Use soft labels: P(A > B) based on annotator votes

### Pitfall 5: Not Validating on Policy Outputs

**Symptom**: RM works on SFT outputs but fails on RL policy outputs.

**Cause**: Distribution shift—RL policy generates different text than SFT.

**Fix**:
- Iteratively collect preferences on policy outputs
- Retrain RM on new data
- This is called "RM refreshing" or "iterative RLHF"

---

## 📊 Empirical Findings

1. **70% accuracy is enough**:
   - You don't need 90% RM accuracy for good RL results
   - 65-75% accuracy works well with proper KL penalties

2. **Ensembling is the easiest gain**:
   - 3 RMs trained on different random seeds → +5-10% robustness
   - Minimal extra cost during RL (just 3 forward passes)

3. **RMs overfit faster than SFT models**:
   - 1 epoch is usually optimal
   - 2+ epochs often hurt generalization

4. **LoRA works well for RMs**:
   - Same quality as full fine-tuning
   - Much faster to train

5. **Temperature scaling is free calibration**:
   - Tune temperature on val set in 5 minutes
   - Often improves reliability significantly

---

## Code Example

See [`code/reward_model.py`](../code/reward_model.py) for a full implementation with all tricks.

---

## Next Steps

Now you have a reward model. Time to use it for RL: **[RLHF and PPO](04_rlhf.md)**.
