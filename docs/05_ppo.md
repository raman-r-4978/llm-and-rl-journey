# PPO: Proximal Policy Optimization

## Overview

PPO is the workhorse algorithm for RLHF. It's a policy gradient method that:
1. Maximizes expected reward
2. Constrains policy updates to prevent instability
3. Uses a clipped surrogate objective

**Key Innovation**: Prevent destructively large policy updates without complex second-order optimization.

## The Policy Gradient Foundation

### Vanilla Policy Gradient

The basic idea:

```
J(θ) = E[R(τ)]  # Expected reward of trajectories

∇_θ J(θ) = E[∇_θ log π_θ(a|s) * R(τ)]
```

**Intuition**: Increase probability of actions that led to high reward.

**Problem**: High variance, unstable, sample inefficient.

### Actor-Critic Improvement

Reduce variance with a baseline (value function):

```
∇_θ J(θ) = E[∇_θ log π_θ(a|s) * A(s,a)]

where A(s,a) = Q(s,a) - V(s)  # Advantage
```

**Advantage** = "How much better is this action than average?"

**Intuition**: Only reinforce actions that are better than expected.

## The PPO Objective

### The Problem with Vanilla Policy Gradients

Large policy updates → catastrophic performance drops.

**Example**: One bad update can destroy a well-trained policy.

### PPO's Solution: Clipped Surrogate Objective

```python
ratio = π_new(a|s) / π_old(a|s)

L_CLIP(θ) = E[min(
    ratio * A,
    clip(ratio, 1-ε, 1+ε) * A
)]
```

**Where**:
- `ratio` = probability ratio between new and old policy
- `A` = advantage estimate
- `ε` = clip range (typically 0.2)

### What This Does

**Positive advantage** (A > 0):
- Want to increase `π_new(a|s)`
- But clip ratio at `1 + ε` to prevent excessive increase

**Negative advantage** (A < 0):
- Want to decrease `π_new(a|s)`
- But clip ratio at `1 - ε` to prevent excessive decrease

**Result**: Policy can't change by more than ±ε per update.

## Mathematical Deep Dive

### The Clipping Mechanism

```python
if A > 0:  # Good action
    if ratio > 1 + ε:
        # New policy already increased probability a lot
        # Don't increase further (clip)
        objective = (1 + ε) * A
    else:
        objective = ratio * A

if A < 0:  # Bad action
    if ratio < 1 - ε:
        # New policy already decreased probability a lot
        # Don't decrease further (clip)
        objective = (1 - ε) * A
    else:
        objective = ratio * A
```

**Intuition**: Conservative updates. Don't trust large changes.

### Why MIN?

```python
L_CLIP = min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
```

Taking the **minimum** creates a pessimistic bound:
- If unclipped objective is better → use clipped (conservative)
- If clipped objective is better → use clipped

**Result**: Prevents over-optimistic updates.

## PPO for Language Models

### Trajectory = Sequence Generation

In standard RL:
- Trajectory = sequence of (state, action, reward)
- Reward at each step

In LM-RLHF:
- Trajectory = generated sequence
- **Reward only at the end** (from reward model)

**Implication**: Credit assignment is harder. Which tokens contributed to the reward?

### Computing Advantages

```python
def compute_advantages(rewards, values, gamma=1.0, lam=0.95):
    """
    Generalized Advantage Estimation (GAE)

    For LMs with terminal rewards, this simplifies.
    """
    advantages = []
    last_advantage = 0

    # Reverse iteration
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            # Terminal step
            delta = rewards[t] - values[t]
        else:
            delta = rewards[t] + gamma * values[t+1] - values[t]

        last_advantage = delta + gamma * lam * last_advantage
        advantages.insert(0, last_advantage)

    return advantages
```

**For terminal-only rewards** (typical in RLHF):

```python
# Simplification: reward only at last token
# All other rewards = 0

advantage[t] = -values[t]  # For t < T
advantage[T] = reward - values[T]  # For terminal token
```

### The PPO Loss for LMs

```python
def ppo_loss(
    old_log_probs,  # Log probs from sampling
    new_log_probs,  # Log probs from current policy
    advantages,
    clip_range=0.2
):
    """
    PPO clipped surrogate loss
    """
    # Ratio of new to old policy
    ratio = torch.exp(new_log_probs - old_log_probs)

    # Unclipped objective
    obj_unclipped = ratio * advantages

    # Clipped objective
    obj_clipped = torch.clamp(
        ratio,
        1.0 - clip_range,
        1.0 + clip_range
    ) * advantages

    # Pessimistic bound
    loss = -torch.min(obj_unclipped, obj_clipped).mean()

    return loss
```

## Value Function

### Purpose

The value function V(s) estimates expected future reward:

```
V(s) = E[R | s]
```

**Why needed?**
- Reduces variance in advantage estimates
- Provides baseline for judging actions

### Architecture

For LMs, the value function predicts sequence-level reward:

```python
class ValueHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states):
        # hidden_states: [batch, seq_len, hidden_size]

        # Value at last token
        value = self.value_head(hidden_states[:, -1, :])

        return value  # [batch, 1]
```

### Value Loss

Train the value function with MSE:

```python
value_loss = F.mse_loss(values, returns)
```

**Alternative**: Clipped value loss (like PPO's clipped objective)

```python
def clipped_value_loss(old_values, new_values, returns, clip_range=0.2):
    # Unclipped loss
    loss_unclipped = (new_values - returns) ** 2

    # Clipped values
    values_clipped = old_values + torch.clamp(
        new_values - old_values,
        -clip_range,
        clip_range
    )

    # Clipped loss
    loss_clipped = (values_clipped - returns) ** 2

    # Max (pessimistic)
    loss = torch.max(loss_unclipped, loss_clipped).mean()

    return loss
```

## The Full PPO Training Loop

```python
def ppo_training_step(
    policy,
    value_model,
    reward_model,
    reference_model,
    prompts,
    ppo_config
):
    # 1. Sample responses from current policy
    with torch.no_grad():
        responses, old_log_probs = policy.generate_with_logprobs(
            prompts,
            max_length=512,
            temperature=1.0
        )

    # 2. Compute rewards
    with torch.no_grad():
        # Reward model scores
        rm_rewards = reward_model(prompts, responses)

        # KL penalty
        ref_log_probs = reference_model.compute_logprobs(prompts, responses)
        kl_divergence = (old_log_probs - ref_log_probs).sum(dim=-1)

        # Total reward
        rewards = rm_rewards - ppo_config.beta * kl_divergence

    # 3. Compute values and advantages
    values = value_model(prompts, responses)
    advantages = rewards - values

    # Normalize advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # 4. PPO mini-epochs
    for ppo_epoch in range(ppo_config.ppo_epochs):
        # Recompute log probs with current policy
        new_log_probs = policy.compute_logprobs(prompts, responses)

        # PPO loss
        policy_loss = ppo_loss(
            old_log_probs,
            new_log_probs,
            advantages,
            clip_range=ppo_config.clip_range
        )

        # Value loss
        new_values = value_model(prompts, responses)
        value_loss = F.mse_loss(new_values, rewards)

        # Total loss
        total_loss = policy_loss + ppo_config.vf_coef * value_loss

        # Backprop
        total_loss.backward()

        # Clip gradients
        torch.nn.utils.clip_grad_norm_(
            policy.parameters(),
            max_norm=ppo_config.max_grad_norm
        )

        optimizer.step()
        optimizer.zero_grad()

    return {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "rewards": rewards.mean().item(),
        "kl": kl_divergence.mean().item(),
    }
```

## Hyperparameters

### Critical Hyperparameters

```python
ppo_config = {
    # Clipping
    "clip_range": 0.2,  # Standard value, rarely needs tuning

    # Mini-epochs
    "ppo_epochs": 4,  # Number of gradient updates per batch

    # Value function
    "vf_coef": 0.5,  # Weight of value loss vs policy loss

    # Gradient clipping
    "max_grad_norm": 0.5,  # Lower than SFT due to high variance

    # KL penalty
    "beta": 0.01,  # Critical—tune this!

    # Learning rate
    "lr": 1e-6,  # Much lower than SFT

    # Batch size
    "batch_size": 128,  # As large as possible
}
```

### Sensitivity Analysis

**Clip range (ε)**:
- 0.1: Very conservative, slow learning
- 0.2: Standard, works well
- 0.3: More aggressive, faster but less stable

**PPO epochs**:
- 1-2: Under-optimized, wasteful
- 4: Standard
- 8+: Overfitting risk, diminishing returns

**Value function coefficient**:
- 0.5: Standard
- Higher (1.0): If value function is poor
- Lower (0.1): If value function is good

---

## ✅ Tricks & Insights

### Setup Tricks

1. **"Share policy and value backbones"**:
```python
# Instead of two separate models
class ActorCritic(nn.Module):
    def __init__(self, base_model):
        self.backbone = base_model
        self.policy_head = LMHead(...)
        self.value_head = nn.Linear(..., 1)
```
   - Saves memory
   - Value function learns from policy gradients
   - Typically no quality loss

2. **"Initialize value head carefully"**:
```python
# Small random initialization
nn.init.normal_(value_head.weight, std=0.01)
```
   - Large initialization → unstable value estimates
   - Affects advantage computation

### Training Tricks

3. **"Advantage normalization is non-negotiable"**:
```python
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
```
   - Without this, PPO is extremely unstable
   - One of the most important tricks

4. **"Use multiple PPO mini-epochs"**:
   - Don't just use each batch once
   - 4 epochs per batch is standard
   - Amortizes cost of expensive sampling

5. **"Exponential moving average of value function"**:
```python
# Update value function with EMA
value_model_target = 0.995 * value_model_target + 0.005 * value_model
```
   - Stabilizes value estimates
   - Reduces oscillations

6. **"Anneal clip range over training"**:
```python
clip_range = initial_clip * (1 - step / total_steps)
```
   - Start conservative, allow more updates later
   - Often not necessary, but can help

### Debugging Tricks

7. **"Monitor clip fraction"**:
```python
clip_fraction = (torch.abs(ratio - 1.0) > clip_range).float().mean()
```
   - Should be 10-30%
   - Too low (<5%): Clip range too large, not constraining enough
   - Too high (>50%): Clip range too small, updates are limited

8. **"Log explained variance"**:
```python
explained_var = 1 - torch.var(returns - values) / torch.var(returns)
```
   - Measures value function quality
   - Should be >0.5 ideally
   - <0.3: Value function is poor

9. **"Check for policy collapse"**:
```python
# Entropy of policy
entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)

# Should decrease slowly but not collapse to 0
```
   - Rapid entropy drop → policy is collapsing
   - Increase entropy bonus or KL penalty

---

## 🧠 Deep Intuitions

### Intuition 1: Clipping as a "Trust Region"

PPO's clipping creates an implicit trust region:
- **Trust region** = "don't move more than distance d from current policy"
- **PPO clip** = "don't change action probabilities by more than ±ε"

**Analogy**: Taking small, safe steps instead of giant leaps.

**Benefit**: Prevents catastrophic forgetting from one bad update.

### Intuition 2: Why PPO Works for LMs

LLMs have **massive action spaces** (vocab size = 32K-100K tokens).

Traditional policy gradient methods:
- Update all 32K action probabilities
- Extremely noisy gradients
- Unstable

PPO:
- Clips updates per-action
- Prevents any single token's probability from changing too much
- **Stabilizes training in high-dimensional spaces**

### Intuition 3: The Advantage as a "Surprise Signal"

```
Advantage = Actual Reward - Expected Reward
```

**Positive surprise** (A > 0): "This was better than expected!"
- Increase probability of these actions

**Negative surprise** (A < 0): "This was worse than expected!"
- Decrease probability of these actions

**No surprise** (A ≈ 0): "About what we expected."
- Don't change much

**Implication**: The value function determines what counts as "surprising." A better value function = better credit assignment.

### Intuition 4: PPO vs. Other Policy Gradient Methods

**REINFORCE**: High variance, sample inefficient, unstable
**TRPO**: Low variance, complex second-order optimization, slow
**PPO**: Sweet spot—simple first-order method with TRPO-like constraints

**Why PPO won**: Clipping is a brilliant hack that achieves trust-region-like behavior without expensive computations.

---

## ⚠️ Common Pitfalls

### Pitfall 1: Forgetting Advantage Normalization

**Symptom**: Loss explodes, policy collapses, NaN values.

**Cause**: Unnormalized advantages have high variance.

**Fix**: Always normalize advantages per batch.

### Pitfall 2: Too Many PPO Epochs

**Symptom**: Overfitting to a single batch, policy becomes brittle.

**Cause**: Optimizing the same batch 10+ times.

**Fix**: Use 3-5 epochs max. More doesn't help.

### Pitfall 3: Poor Value Function

**Symptom**: High variance in training, slow convergence.

**Cause**: Value function doesn't predict returns well.

**Fix**:
- Increase `vf_coef` to 1.0
- Train value function for more steps
- Use a larger value head

### Pitfall 4: Ignoring Entropy

**Symptom**: Policy becomes deterministic too quickly, stops exploring.

**Cause**: No entropy regularization.

**Fix**: Add entropy bonus to loss:
```python
entropy_bonus = 0.01 * entropy.mean()
total_loss = policy_loss - entropy_bonus
```

### Pitfall 5: Batch Size Too Small

**Symptom**: High variance, unstable training, poor advantage estimates.

**Cause**: Small batches → noisy gradients and poor variance estimates for normalization.

**Fix**: Use batch size ≥ 128. Use gradient accumulation if necessary.

---

## 📊 Empirical Findings

1. **Clip range of 0.2 is robust across tasks**:
   - Rarely needs tuning
   - 0.15-0.25 all work similarly

2. **4 PPO epochs is optimal**:
   - 1-2: Wasteful
   - 4: Sweet spot
   - 8+: Marginal gains, overfitting risk

3. **Shared policy-value backbone works well**:
   - 5-10% memory savings
   - No quality loss in practice

4. **Value function quality matters less than you'd think**:
   - Even 50% explained variance works
   - Advantage normalization compensates

5. **KL penalty dominates clip range**:
   - KL penalty prevents divergence
   - Clip range prevents instability
   - KL is more important

---

## Code Example

See [`code/ppo_trainer.py`](../code/ppo_trainer.py) for a complete implementation.

---

## Next Steps

PPO is powerful but complex. Want something simpler? **[DPO: Direct Preference Optimization](06_dpo.md)** eliminates the reward model and value function entirely.
