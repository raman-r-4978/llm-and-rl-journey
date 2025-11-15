# RLHF: Reinforcement Learning from Human Feedback

## Overview

RLHF is the process of using RL to optimize a language model according to a learned reward function.

**The Core Loop**:
1. Sample responses from policy
2. Score with reward model
3. Compute advantage/gradient
4. Update policy to increase reward
5. **Constrain** to stay close to reference model

That last step is **critical**—without it, the policy drifts into nonsense.

## The RLHF Pipeline

```
┌─────────────┐
│  Prompts    │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│  Policy Model   │ (learnable)
│  π_θ            │
└──────┬──────────┘
       │ samples
       ▼
   Responses
       │
       ├──────┬──────┬──────┐
       │      │      │      │
       ▼      ▼      ▼      ▼
   ┌──────────────────────┐
   │   Reward Model       │
   │   RM(prompt, resp)   │
   └──────┬───────────────┘
          │ rewards
          ▼
   ┌──────────────────────┐
   │ Compute Advantages   │
   └──────┬───────────────┘
          │
          ▼
   ┌──────────────────────┐
   │ PPO Update           │
   │ (with KL penalty)    │
   └──────┬───────────────┘
          │
          ▼
   Updated Policy π_θ
```

## The Objective Function

The standard RLHF objective:

```
J(θ) = E[RM(x, y) - β * KL(π_θ || π_ref)]

where:
- x = prompt
- y = response from π_θ
- RM = reward model
- π_ref = reference model (frozen)
- β = KL penalty coefficient
```

**Intuition**: Maximize reward while staying close to the reference distribution.

### Why KL Divergence?

Without KL penalty:
```
Policy optimizes reward → finds adversarial examples → nonsense outputs
```

With KL penalty:
```
Policy optimizes reward → constrained by KL → sensible outputs
```

**The KL term is not optional.** It's the difference between success and failure.

## Models in Memory

RLHF requires up to **4 models** simultaneously:

1. **Policy Model (π_θ)**: The model being trained
2. **Reference Model (π_ref)**: Frozen copy of initial policy
3. **Reward Model (RM)**: Scores responses
4. **Value Model (V)**: Estimates expected rewards (for PPO)

**Memory**: 4 × model_size in the worst case.

**Optimization tricks**:
- Share layers between policy and value
- Quantize reference and reward models
- Use gradient checkpointing

## KL Divergence Computation

The KL between policy and reference:

```python
def kl_divergence(logits_policy, logits_ref, mask):
    """
    KL(π_θ || π_ref) at the token level
    """
    log_prob_policy = F.log_softmax(logits_policy, dim=-1)
    log_prob_ref = F.log_softmax(logits_ref, dim=-1)
    prob_policy = F.softmax(logits_policy, dim=-1)

    # KL = sum_i p(i) * log(p(i) / q(i))
    kl = (prob_policy * (log_prob_policy - log_prob_ref)).sum(dim=-1)

    # Mask padding tokens
    kl = (kl * mask).sum() / mask.sum()

    return kl
```

**Key detail**: Compute KL at every token, then average over the sequence.

### Adaptive KL Penalty

Fixed β can be too aggressive or too lenient. Use adaptive KL:

```python
# Target KL divergence
target_kl = 0.01  # Heuristic: 0.01-0.02

# Adjust β based on actual KL
if kl > 1.5 * target_kl:
    β *= 1.5  # Increase penalty
elif kl < 0.5 * target_kl:
    β *= 0.5  # Decrease penalty
```

**Why adaptive?** Keeps policy in the "Goldilocks zone" of exploration.

## Advantages and Returns

PPO requires advantage estimates:

```python
advantage = reward + γ * V(next_state) - V(state)
```

For language models:
```python
# Episode is one sequence generation
# reward is received at the end

# Monte Carlo return
returns = reward  # No bootstrapping for simplicity

# Advantage
advantage = returns - value_estimate

# Normalize advantages (critical for stability)
advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
```

**Why normalize?** Prevents gradient explosion from high-variance advantages.

## The PPO Update

See [PPO guide](05_ppo.md) for full details. Quick version:

```python
def ppo_loss(old_log_probs, new_log_probs, advantages, clip_range=0.2):
    """
    Clipped surrogate objective
    """
    ratio = torch.exp(new_log_probs - old_log_probs)

    # Unclipped objective
    obj = ratio * advantages

    # Clipped objective
    obj_clipped = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * advantages

    # Take minimum (pessimistic bound)
    loss = -torch.min(obj, obj_clipped).mean()

    return loss
```

**Intuition**: Don't update too aggressively. Clip the policy ratio to prevent large updates.

## RLHF Training Loop

```python
for epoch in range(num_epochs):
    for batch in prompt_dataloader:
        # 1. Sample responses from policy
        responses = policy.generate(
            batch["prompts"],
            max_length=max_length,
            temperature=1.0,
            do_sample=True
        )

        # 2. Compute rewards
        with torch.no_grad():
            rewards = reward_model(batch["prompts"], responses)

            # KL penalty
            ref_logits = reference_model(batch["prompts"], responses)
            policy_logits = policy(batch["prompts"], responses)
            kl = compute_kl(policy_logits, ref_logits)

            # Total reward
            total_reward = rewards - β * kl

        # 3. Compute advantages
        values = value_model(batch["prompts"], responses)
        advantages = total_reward - values

        # Normalize
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 4. PPO update
        for _ in range(ppo_epochs):
            new_logits = policy(batch["prompts"], responses)
            new_log_probs = compute_log_probs(new_logits, responses)

            loss = ppo_loss(old_log_probs, new_log_probs, advantages)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        # 5. Update value model
        value_loss = F.mse_loss(values, total_reward)
        value_loss.backward()
        value_optimizer.step()
```

## Hyperparameters

**Critical hyperparameters**:

```python
hyperparams = {
    "learning_rate": 1e-6,  # Much lower than SFT!
    "β_kl": 0.01,           # KL penalty coefficient
    "ppo_clip_range": 0.2,  # PPO clipping
    "ppo_epochs": 4,        # Mini-epochs per batch
    "batch_size": 128,      # Effective batch size
    "max_length": 512,      # Response length
    "temperature": 1.0,     # Sampling temperature
}
```

### Learning Rate

**Critical**: RLHF uses much lower LR than SFT.

```python
lr = {
    "SFT": 1e-5,
    "RLHF": 1e-6 to 5e-6,
}
```

**Why?** RL updates are high-variance. High LR causes instability.

### Batch Size

Bigger is better:

```python
batch_size = {
    "Minimum": 64,
    "Recommended": 128-256,
    "Production": 512-1024,
}
```

Use gradient accumulation if needed:

```python
gradient_accumulation_steps = effective_batch_size // per_device_batch_size
```

### KL Coefficient (β)

**Most important hyperparameter.**

```python
β = {
    "Too low (< 0.001)": "Policy diverges, nonsense outputs",
    "Sweet spot (0.01-0.05)": "Good exploration, stable",
    "Too high (> 0.1)": "Policy barely moves, minimal learning",
}
```

Start with β=0.01 and adjust based on KL divergence monitoring.

## Monitoring Metrics

**Essential metrics to log**:

```python
metrics = {
    "reward/mean": "Average reward per response",
    "reward/std": "Variance in rewards",
    "kl/mean": "Average KL divergence",
    "kl/std": "Variance in KL",
    "ppo/loss": "PPO objective value",
    "value/loss": "Value function loss",
    "value/mean": "Average value estimate",
    "response/length": "Average response length",
    "response/diversity": "Unique n-grams",
}
```

**Red flags**:
- `kl/mean` > 0.1: Policy diverging too fast
- `reward/mean` increasing but quality dropping: Reward hacking
- `response/length` growing unbounded: Length exploitation
- `ppo/loss` exploding: Learning rate too high

---

## ✅ Tricks & Insights

### Setup Tricks

1. **"Start from a strong SFT model"**:
   - RLHF on a weak base model is painful
   - A good SFT model makes RL 10x easier

2. **"Freeze reference model in fp16/int8"**:
   - Reference model is never updated
   - Quantize to fp16 or int8 to save memory
   - Speeds up KL computation

3. **"Share policy and value model backbone"**:
```python
class ActorCritic(nn.Module):
    def __init__(self, base_model):
        self.shared_backbone = base_model
        self.policy_head = nn.Linear(hidden_size, vocab_size)
        self.value_head = nn.Linear(hidden_size, 1)
```
   - Saves memory
   - Value function learns from policy gradients

### Training Tricks

4. **"Advantage normalization is critical"**:
```python
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
```
   - Without this, training is unstable
   - Especially important with high-variance rewards

5. **"Clip gradient norms aggressively"**:
```python
torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)
```
   - RLHF has much higher gradient variance than SFT
   - Clipping at 0.5 or 1.0 is essential

6. **"Use reward shaping for sparse rewards"**:
```python
# Sparse: reward only at sequence end
# Dense: intermediate rewards

# Example: Add length penalty as intermediate reward
reward = final_reward - 0.01 * (length - target_length)**2
```

7. **"Warmup the KL coefficient"**:
```python
# Start with low β, increase gradually
β = β_final * min(1.0, step / warmup_steps)
```
   - Allows initial exploration
   - Then constrains as training progresses

### Debugging Tricks

8. **"Monitor KL divergence closely"**:
   - Plot KL over time
   - If KL > 0.05, you're probably in trouble
   - If KL plateaus at 0, β is too high

9. **"Check for reward hacking manually"**:
   - Sample responses every N steps
   - Read them yourself
   - If they look weird but score high → reward hacking

10. **"Compare to SFT baseline constantly"**:
    - Generate same prompts with SFT and RLHF policy
    - If RLHF is worse → something's broken

11. **"Validate reward model on policy outputs"**:
    - RM might be accurate on SFT outputs but wrong on policy outputs
    - Iteratively collect preferences on policy outputs

---

## 🧠 Deep Intuitions

### Intuition 1: RLHF is Adversarial Optimization

The policy is **adversarially** searching for inputs that maximize the reward model.

**Analogy**: If the RM is a test, the policy is a student looking for ways to cheat.

**Implication**: Assume the policy will find and exploit every flaw in your RM. Design accordingly.

### Intuition 2: KL as a "Leash"

Think of the reference model as a "home base" and KL as a leash:
- **Short leash** (high β): Policy can't explore much, stays safe
- **Long leash** (low β): Policy explores freely, risk of getting lost

**Implication**: Tune β based on how much you trust your reward model.

### Intuition 3: The Exploration-Exploitation Trade-off

```
High temperature → More diversity → Better coverage → More reward hacking risk
Low temperature → Less diversity → Safer → Slower learning
```

**Best practice**: Start with T=1.0, lower to 0.8-0.9 if reward hacking is severe.

### Intuition 4: RLHF is Expensive Fine-Tuning

RLHF is 10-100x more expensive than SFT per step:
- 4 models in memory vs. 1
- Complex forward/backward passes
- Higher batch sizes required

**Implication**: Only use RLHF when SFT isn't enough. Try DPO first.

---

## ⚠️ Common Pitfalls

### Pitfall 1: Skipping SFT

**Mistake**: Jumping straight to RLHF from pre-trained model.

**Result**: Extremely slow convergence, unstable training.

**Fix**: Always do SFT first. RLHF is for fine-grained alignment, not basic instruction-following.

### Pitfall 2: Ignoring KL Divergence

**Mistake**: Not monitoring or constraining KL.

**Result**: Policy drifts into nonsense within a few steps.

**Fix**: Log KL every step. Set alerts if KL > 0.05.

### Pitfall 3: Reward Hacking Ignored

**Mistake**: Trusting RM scores without human validation.

**Result**: Model learns to exploit RM biases.

**Fix**: Regularly sample and manually inspect outputs.

### Pitfall 4: Batch Size Too Small

**Mistake**: Using batch size < 64.

**Result**: High-variance gradients, unstable training, poor convergence.

**Fix**: Use gradient accumulation to achieve batch size ≥ 128.

### Pitfall 5: Learning Rate Too High

**Mistake**: Using SFT learning rate (1e-5) for RLHF.

**Result**: Policy collapses or diverges.

**Fix**: Use 1e-6 or lower.

---

## 📊 Empirical Findings

1. **β = 0.01-0.02 is the sweet spot** for most tasks.

2. **PPO clip range of 0.2** works well; rarely needs tuning.

3. **4 PPO mini-epochs** per batch is standard; more doesn't help much.

4. **Value function quality doesn't matter as much as you'd think**:
   - Even a mediocre value function works
   - Advantage normalization compensates

5. **RLHF saturates after ~10K-50K prompts**:
   - Beyond this, gains are marginal
   - Better to improve RM or SFT at that point

6. **Distribution shift is inevitable**:
   - Policy outputs drift from SFT distribution
   - Plan for iterative RM updates

---

## Code Example

See [`code/ppo_trainer.py`](../code/ppo_trainer.py) for a complete RLHF+PPO implementation.

---

## Next Steps

PPO is powerful but complex. Want something simpler? **[DPO: Direct Preference Optimization](06_dpo.md)** might be your answer.

Or dive deeper into PPO mechanics: **[PPO Deep Dive](05_ppo.md)**.
