# DPO: Direct Preference Optimization

## Overview

DPO is a revolutionary alternative to RLHF that:
- **Eliminates the reward model**
- **Eliminates the RL loop**
- **Directly optimizes preferences** with simple supervised learning

**Key Insight**: You can optimize for preferences without explicitly learning a reward function.

**Result**: Simpler, more stable, cheaper than PPO-based RLHF.

## The Core Idea

### RLHF Pipeline

```
Preferences → Reward Model → RL (PPO) → Aligned Model
```

**Problems**:
- Two-stage training (RM, then RL)
- 4 models in memory
- Complex, unstable RL
- Reward hacking

### DPO Pipeline

```
Preferences → DPO Training → Aligned Model
```

**Benefits**:
- Single-stage training
- 2 models in memory (policy + reference)
- Stable supervised learning
- No reward hacking

## The Mathematical Foundation

### Reparameterization Trick

The key insight: **Express the reward as a function of the policy.**

Start with the RLHF objective:

```
π* = argmax E[r(x,y)] - β KL(π || π_ref)
```

**Analytical solution** (with some math):

```
π*(y|x) = π_ref(y|x) * exp(r(x,y) / β) / Z(x)
```

Where Z(x) is a normalization constant.

**Rearrange to solve for reward**:

```
r(x,y) = β log(π*(y|x) / π_ref(y|x)) + β log Z(x)
```

**Key insight**: The reward is determined by the ratio of optimal policy to reference policy!

### The DPO Objective

Using the Bradley-Terry model for preferences:

```
P(y_w > y_l | x) = σ(r(x, y_w) - r(x, y_l))
```

Substitute the reparameterized reward:

```
P(y_w > y_l | x) = σ(β log(π_θ(y_w|x)/π_ref(y_w|x)) - β log(π_θ(y_l|x)/π_ref(y_l|x)))
```

**Final DPO loss**:

```python
L_DPO(θ) = -E[log σ(
    β log(π_θ(y_w|x)/π_ref(y_w|x)) - β log(π_θ(y_l|x)/π_ref(y_l|x))
)]
```

**In plain English**:
- Increase probability of chosen response relative to reference
- Decrease probability of rejected response relative to reference
- Weighted by β (the temperature)

## Implementation

### The DPO Loss Function

```python
def dpo_loss(
    policy_chosen_logps,
    policy_rejected_logps,
    reference_chosen_logps,
    reference_rejected_logps,
    beta=0.1
):
    """
    DPO loss from preference data

    Args:
        policy_chosen_logps: log π_θ(y_chosen | x)
        policy_rejected_logps: log π_θ(y_rejected | x)
        reference_chosen_logps: log π_ref(y_chosen | x)
        reference_rejected_logps: log π_ref(y_rejected | x)
        beta: Temperature parameter
    """
    # Log ratios
    policy_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps

    # DPO loss
    logits = beta * (policy_logratios - ref_logratios)
    loss = -F.logsigmoid(logits).mean()

    # Metrics
    implicit_rewards_chosen = beta * (policy_chosen_logps - reference_chosen_logps)
    implicit_rewards_rejected = beta * (policy_rejected_logps - reference_rejected_logps)

    return loss, {
        "rewards_chosen": implicit_rewards_chosen.mean(),
        "rewards_rejected": implicit_rewards_rejected.mean(),
        "reward_margin": (implicit_rewards_chosen - implicit_rewards_rejected).mean(),
    }
```

### Full Training Loop

```python
def dpo_training_step(
    policy_model,
    reference_model,
    batch,
    optimizer,
    beta=0.1
):
    """
    Single DPO training step
    """
    prompts = batch["prompt"]
    chosen = batch["chosen"]
    rejected = batch["rejected"]

    # Concatenate for efficient batching
    inputs_chosen = [p + c for p, c in zip(prompts, chosen)]
    inputs_rejected = [p + r for p, r in zip(prompts, rejected)]

    # Policy log probs
    policy_chosen_logps = policy_model.compute_logprobs(inputs_chosen)
    policy_rejected_logps = policy_model.compute_logprobs(inputs_rejected)

    # Reference log probs (no gradient)
    with torch.no_grad():
        ref_chosen_logps = reference_model.compute_logprobs(inputs_chosen)
        ref_rejected_logps = reference_model.compute_logprobs(inputs_rejected)

    # DPO loss
    loss, metrics = dpo_loss(
        policy_chosen_logps,
        policy_rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
        beta=beta
    )

    # Backprop
    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=1.0)

    optimizer.step()
    optimizer.zero_grad()

    return loss.item(), metrics
```

### Computing Log Probabilities

```python
def compute_sequence_logprobs(model, input_ids, attention_mask):
    """
    Compute log probability of a sequence

    Returns sum of log probs for all tokens
    """
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=input_ids  # Teacher forcing
    )

    logits = outputs.logits
    log_probs = F.log_softmax(logits, dim=-1)

    # Gather log probs of actual tokens
    token_log_probs = torch.gather(
        log_probs[:, :-1, :],  # Shift logits
        dim=-1,
        index=input_ids[:, 1:].unsqueeze(-1)  # Shift labels
    ).squeeze(-1)

    # Mask padding
    mask = attention_mask[:, 1:].float()
    sequence_log_prob = (token_log_probs * mask).sum(dim=-1)

    return sequence_log_prob
```

## Hyperparameters

### The β Parameter (Temperature)

**Most critical hyperparameter for DPO.**

```python
beta = {
    "Too low (< 0.01)": "Model changes too much, unstable",
    "Sweet spot (0.1 - 0.5)": "Good balance",
    "Too high (> 1.0)": "Model barely changes, slow learning",
}
```

**Intuition**: β controls the strength of the KL constraint.
- Low β: Aggressive updates
- High β: Conservative updates

**Typical values**: 0.1 (common), 0.5 (conservative)

### Learning Rate

```python
learning_rate = {
    "Full fine-tuning": 5e-7 to 1e-6,
    "LoRA": 1e-5 to 5e-5,
}
```

**Much lower than SFT**, similar to or lower than PPO.

### Batch Size

```python
batch_size = {
    "Minimum": 16,
    "Recommended": 32-64,
    "Large scale": 128+,
}
```

DPO is less sensitive to batch size than PPO, but larger is still better.

### Number of Epochs

```python
num_epochs = 1-3
```

**Overfitting risk**: DPO can overfit to training preferences.

**Best practice**: Use validation set to choose checkpoint.

## Reference Model Selection

**Critical choice**: What model to use as π_ref?

### Option 1: SFT Model (Standard)

```python
reference_model = sft_model.copy()
policy_model = sft_model  # Will be trained
```

**Pros**: Natural starting point, SFT model is already aligned
**Cons**: Limited exploration space

### Option 2: Base Pre-trained Model

```python
reference_model = pretrained_model.copy()
policy_model = sft_model  # Start from SFT, reference is base
```

**Pros**: Larger exploration space
**Cons**: Policy might drift too far

### Option 3: Intermediate Checkpoint

```python
reference_model = sft_checkpoint_epoch_1.copy()
policy_model = sft_checkpoint_epoch_2.copy()
```

**Pros**: Balanced exploration
**Cons**: Requires careful checkpoint selection

**Best practice**: Use SFT model as reference for most applications.

## DPO vs. RLHF

### Advantages of DPO

1. **Simpler**: No reward model, no RL loop
2. **More stable**: Supervised learning, no high-variance RL
3. **More efficient**: 2 models vs. 4 models in memory
4. **No reward hacking**: No explicit reward to exploit
5. **Faster**: Fewer training steps needed

### Disadvantages of DPO

1. **Less flexible**: Can't optimize complex rewards (e.g., compositional)
2. **No iterative refinement**: Can't easily update with new preferences
3. **β tuning is critical**: Small changes in β have large effects
4. **Limited to pairwise preferences**: No easy way to handle rankings

### When to Use Each

**Use DPO when**:
- You have pairwise preference data
- You want simplicity and stability
- You're fine-tuning for general alignment
- Budget is limited

**Use RLHF when**:
- You have complex, compositional rewards
- You need iterative refinement
- You want to optimize non-preference metrics (e.g., task success)
- You have significant compute budget

---

## ✅ Tricks & Insights

### Data Quality Tricks

1. **"DPO is even more sensitive to data quality than RLHF"**:
   - No reward model to smooth over noise
   - Bad preferences → bad policy directly
   - Invest heavily in data curation

2. **"Balance your preference margins"**:
   - Don't only include easy comparisons (obvious winner)
   - Don't only include hard comparisons (coin flip)
   - Mix: 50% clear preferences, 50% subtle differences

3. **"Length-control is critical"**:
```python
# Filter pairs with large length differences
if abs(len(chosen) - len(rejected)) > 100:
    skip()
```
   - Prevents learning "longer = better"

### Training Tricks

4. **"β sweep is essential"**:
   - Try β ∈ {0.1, 0.2, 0.5}
   - Validate on held-out preferences
   - Small changes have big effects

5. **"Use reference model in fp16/int8"**:
```python
reference_model = reference_model.half()  # fp16
```
   - Never updated, can quantize
   - Saves memory, speeds up training

6. **"Monitor reward margins"**:
```python
reward_margin = r(x, y_chosen) - r(x, y_rejected)
```
   - Should increase during training
   - Plateau → convergence or overfitting
   - Decrease → something is broken

7. **"Regularize with SFT loss"**:
```python
loss = dpo_loss + 0.1 * sft_loss
```
   - Mix DPO with supervised learning on chosen responses
   - Prevents drift from good responses
   - Improves stability

### Debugging Tricks

8. **"Check for mode collapse"**:
   - Sample responses, check diversity
   - If all responses are similar → β too low or overfitting

9. **"Validate on SFT model outputs"**:
   - Compare DPO policy to SFT baseline
   - DPO should improve, not regress

10. **"Test implicit reward function"**:
```python
# Sanity check: chosen should have higher reward
assert r(x, y_chosen) > r(x, y_rejected)
```
    - If this fails frequently → training is broken

---

## 🧠 Deep Intuitions

### Intuition 1: DPO is Implicit Reward Modeling

DPO doesn't eliminate the reward—it just makes it implicit:

```
r(x,y) = β log(π_θ(y|x) / π_ref(y|x))
```

**You can extract the reward at any time** by computing this ratio.

**Implication**: DPO and RLHF are more similar than they appear. DPO is RLHF with the reward "baked into" the policy.

### Intuition 2: β as a "Trust in Preferences"

Low β:
- "I strongly trust these preferences"
- Large policy updates
- Risk: Overfitting to noise

High β:
- "These preferences are noisy"
- Small, conservative updates
- Risk: Underfitting, slow learning

**Tuning β is like asking**: "How much should I trust this preference data?"

### Intuition 3: DPO Directly Shapes Log-Odds

DPO increases log-odds of chosen responses and decreases log-odds of rejected ones:

```
log(π_θ(y_chosen|x)) ↑
log(π_θ(y_rejected|x)) ↓
```

**Why this works**: Log-odds are directly related to cross-entropy loss, which LLMs are trained with.

**Implication**: DPO is a natural extension of language model training.

### Intuition 4: No Reward Hacking Because No Reward

RLHF's reward hacking problem:
```
Policy adversarially optimizes → Finds RM blind spots → Generates nonsense with high reward
```

DPO:
```
Policy optimizes relative probabilities → Constrained by reference model → Can't drift far
```

**Key difference**: DPO's constraint is built-in via the log ratio, not added separately.

---

## ⚠️ Common Pitfalls

### Pitfall 1: Wrong β

**Symptom**: Model doesn't improve (β too high) or collapses (β too low).

**Cause**: β not tuned for your data.

**Fix**: Grid search β ∈ {0.05, 0.1, 0.2, 0.5, 1.0} on validation set.

### Pitfall 2: Length Bias in Data

**Symptom**: Model always generates longer responses.

**Cause**: Chosen responses are systematically longer than rejected.

**Fix**:
- Control response lengths during data collection
- Filter out pairs with large length differences
- Explicitly annotate for conciseness

### Pitfall 3: Overfitting to Training Preferences

**Symptom**: Training loss decreases, validation loss increases.

**Cause**: Too many epochs or data memorization.

**Fix**:
- Use 1-2 epochs
- Early stopping on validation loss
- Regularize with SFT loss

### Pitfall 4: Poor Reference Model

**Symptom**: DPO barely improves over reference.

**Cause**: Reference model is already near-optimal for your preferences.

**Fix**: Ensure SFT model has room for improvement on your criteria.

### Pitfall 5: Noisy Preference Data

**Symptom**: High training loss, poor validation performance.

**Cause**: Inconsistent or low-quality preferences.

**Fix**:
- Curate data more carefully
- Use majority voting (3+ annotators)
- Filter high-disagreement pairs

---

## 📊 Empirical Findings

1. **β = 0.1 works well across tasks**:
   - Rarely need values outside [0.05, 0.5]
   - Start with 0.1

2. **DPO is faster than RLHF**:
   - Typically 2-5× faster to train
   - Fewer steps to convergence

3. **DPO matches RLHF quality on alignment tasks**:
   - For general helpfulness/harmlessness
   - RLHF better for complex compositional rewards

4. **LoRA works excellently for DPO**:
   - 95%+ of full fine-tuning quality
   - Much faster and cheaper

5. **1-2 epochs is optimal**:
   - More epochs → overfitting
   - Diminishing returns beyond epoch 2

6. **SFT regularization helps**:
   - Mix 10% SFT loss
   - Improves stability and quality

---

## Code Example

See [`code/dpo_trainer.py`](../code/dpo_trainer.py) for a complete implementation.

---

## Advanced Topics

### DPO Variants

**IPO (Identity Preference Optimization)**:
- Uses squared loss instead of log-sigmoid
- More stable in some settings

**CPO (Contrastive Preference Optimization)**:
- Multiple negatives per positive
- Better sample efficiency

**KTO (Kahneman-Tversky Optimization)**:
- Binary feedback instead of preferences
- "Good" vs. "bad" labels

See [Advanced Techniques](09_advanced_techniques.md) for details.

---

## Next Steps

DPO is powerful and simple, but there are more modern variants:

- **[GRPO: Group Relative Policy Optimization](07_grpo.md)** - Combines benefits of DPO and PPO
- **[RLVR: Reinforcement Learning with Verifiable Rewards](08_rlvr.md)** - For domains with verifiable correctness
