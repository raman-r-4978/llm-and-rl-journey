# GRPO: Group Relative Policy Optimization

## Overview

GRPO is a modern RL algorithm that combines the best aspects of PPO and DPO:
- **Group-based advantage estimation** (reduces variance)
- **No reward model needed** (like DPO)
- **Supports any reward signal** (like PPO)
- **More sample efficient** than vanilla PPO

**Key Innovation**: Compute advantages relative to a **group** of sampled responses, not a learned value function.

**Origin**: Popularized by DeepMind's recent work on scaling RL for LLMs.

## The Core Problem GRPO Solves

### PPO's Challenge: Value Function

PPO requires a value function V(s) to estimate advantages:

```
A(s,a) = R(s,a) - V(s)
```

**Problems**:
- Value function is hard to train accurately
- Requires extra model (memory cost)
- Adds complexity and potential failure mode

### DPO's Challenge: Limited to Preferences

DPO is elegant but:
- Only works with pairwise preference data
- Can't optimize task-specific rewards (e.g., code correctness, math accuracy)
- No easy way to handle multiple objectives

### GRPO's Solution

**Use the group of sampled responses as the baseline:**

```
A(s,a) = R(s,a) - mean(R(s, a_1), ..., R(s, a_K))
```

**Where**:
- K = group size (e.g., 4-16 responses per prompt)
- mean(...) = average reward across the group

**Benefits**:
- No value function needed
- Works with any reward signal
- Lower variance than REINFORCE
- Simpler than PPO

## The GRPO Objective

### Standard Policy Gradient

```
∇J(θ) = E[∇ log π_θ(a|s) * A(s,a)]
```

### GRPO Advantage

For each prompt x, sample K responses {y_1, ..., y_K}:

```python
# Compute rewards
rewards = [R(x, y_i) for y_i in responses]

# Group mean as baseline
baseline = mean(rewards)

# Advantages
advantages = [r_i - baseline for r_i in rewards]
```

**Key insight**: The group mean is an **unbiased estimate** of the expected reward, just like V(s), but computed on-the-fly.

### The Full Objective

```
L_GRPO(θ) = E[
    log π_θ(y|x) * (R(x,y) - mean_group(R(x,·)))
    - β * KL(π_θ || π_ref)
]
```

**Components**:
1. Policy gradient with group-relative advantages
2. KL penalty (like RLHF)

## Implementation

### GRPO Training Step

```python
def grpo_training_step(
    policy_model,
    reference_model,
    prompts,
    reward_fn,
    K=8,  # Group size
    beta=0.01,  # KL coefficient
):
    """
    Single GRPO training step
    """
    batch_size = len(prompts)
    all_responses = []
    all_log_probs = []

    # 1. Sample K responses per prompt
    for prompt in prompts:
        responses = []
        log_probs = []

        for _ in range(K):
            response, log_prob = policy_model.generate_with_logprobs(
                prompt,
                max_length=512,
                temperature=1.0,
                do_sample=True
            )
            responses.append(response)
            log_probs.append(log_prob)

        all_responses.append(responses)
        all_log_probs.append(log_probs)

    # 2. Compute rewards
    rewards = []
    for prompt, responses in zip(prompts, all_responses):
        group_rewards = [reward_fn(prompt, r) for r in responses]
        rewards.append(group_rewards)

    # 3. Compute group-relative advantages
    advantages = []
    for group_rewards in rewards:
        baseline = np.mean(group_rewards)
        group_advantages = [r - baseline for r in group_rewards]
        advantages.append(group_advantages)

    # 4. Normalize advantages (across all groups)
    flat_advantages = [a for group in advantages for a in group]
    mean_adv = np.mean(flat_advantages)
    std_adv = np.std(flat_advantages)
    normalized_advantages = [
        [(a - mean_adv) / (std_adv + 1e-8) for a in group]
        for group in advantages
    ]

    # 5. Compute KL divergence
    with torch.no_grad():
        ref_log_probs = [
            [reference_model.compute_logprob(p, r)
             for r in responses]
            for p, responses in zip(prompts, all_responses)
        ]

    # 6. Policy gradient loss
    total_loss = 0
    for i, prompt in enumerate(prompts):
        for j in range(K):
            # Current log prob
            log_prob = all_log_probs[i][j]

            # Advantage
            advantage = normalized_advantages[i][j]

            # KL penalty
            kl = log_prob - ref_log_probs[i][j]

            # GRPO loss
            loss = -(log_prob * advantage - beta * kl)
            total_loss += loss

    total_loss = total_loss / (batch_size * K)

    # 7. Backprop
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()

    return {
        "loss": total_loss.item(),
        "mean_reward": np.mean(flat_advantages),
        "reward_std": np.std(flat_advantages),
    }
```

### Efficient Batching

**Problem**: Sampling K responses per prompt is expensive.

**Solution**: Batch generation

```python
# Instead of generating one at a time
for _ in range(K):
    response = model.generate(prompt)

# Generate all K in parallel
prompts_repeated = [prompt] * K
responses = model.generate_batch(
    prompts_repeated,
    max_length=512,
    temperature=1.0
)
```

## Hyperparameters

### Group Size (K)

```python
K = {
    "Too small (< 4)": "High variance, noisy gradients",
    "Sweet spot (4-16)": "Good variance reduction",
    "Too large (> 32)": "Expensive, diminishing returns",
}
```

**Typical values**: K=8 for most applications

**Trade-off**: Larger K = lower variance but higher compute cost

### KL Coefficient (β)

Same as PPO/RLHF:

```python
beta = 0.01  # Standard value
```

**Tuning**: 0.005-0.05 depending on how aggressively you want to explore.

### Learning Rate

```python
learning_rate = {
    "Full fine-tuning": 1e-6 to 5e-6,
    "LoRA": 1e-5 to 5e-5,
}
```

Similar to PPO—lower than SFT due to RL variance.

### Batch Size

```python
# Batch size in terms of prompts
batch_size_prompts = 16-32

# Effective batch size in terms of responses
effective_batch_size = batch_size_prompts * K
```

**Important**: With K=8, a batch of 16 prompts = 128 response evaluations.

## GRPO vs. Alternatives

### GRPO vs. PPO

| Aspect | PPO | GRPO |
|--------|-----|------|
| Value function | Required | Not needed |
| Memory | 4 models | 2 models |
| Complexity | Higher | Lower |
| Variance | Lower (good V) | Medium |
| Flexibility | High | High |

**When to use GRPO over PPO**:
- Want simplicity
- Limited memory
- Don't want to debug value function

**When to use PPO over GRPO**:
- Need lowest possible variance
- Have compute budget for value function

### GRPO vs. DPO

| Aspect | DPO | GRPO |
|--------|-----|------|
| Reward type | Preferences only | Any reward |
| Training paradigm | Supervised | RL |
| Flexibility | Low | High |
| Stability | Higher | Medium |
| Complexity | Lowest | Medium |

**When to use GRPO over DPO**:
- Have non-preference rewards (e.g., task success, verifiable correctness)
- Need to optimize multiple objectives
- Want online learning

**When to use DPO over GRPO**:
- Only have preference data
- Want maximum stability
- Prefer supervised learning over RL

## Practical Considerations

### Reward Function Design

GRPO works with **any** reward function:

```python
# Preference-based (like DPO)
def reward_fn(prompt, response):
    return preference_model(prompt, response)

# Task-based
def reward_fn(prompt, response):
    if task_success(prompt, response):
        return 1.0
    else:
        return 0.0

# Compositional
def reward_fn(prompt, response):
    return (
        0.4 * helpfulness_score(prompt, response) +
        0.3 * correctness_score(prompt, response) +
        0.3 * safety_score(prompt, response)
    )
```

**Flexibility is GRPO's superpower.**

### Variance Reduction Techniques

1. **Larger group size**:
```python
K = 16  # Instead of 4
```

2. **Advantage normalization**:
```python
advantages = (advantages - mean) / (std + 1e-8)
```

3. **Reward normalization**:
```python
# Normalize rewards per prompt
normalized_rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
```

4. **Exponential moving average baseline**:
```python
# Instead of group mean, use EMA of past rewards
baseline = 0.9 * baseline_prev + 0.1 * current_mean
```

### Handling Sparse Rewards

**Problem**: If all K responses get reward=0, advantage is always 0.

**Solutions**:

1. **Reward shaping**:
```python
# Add intermediate rewards
reward = final_reward + 0.1 * intermediate_signals
```

2. **Larger K**:
```python
K = 32  # Higher chance of at least one success
```

3. **Curriculum learning**:
```python
# Start with easier tasks, gradually increase difficulty
```

---

## ✅ Tricks & Insights

### Setup Tricks

1. **"Start with K=8, adjust based on variance"**:
   - Log reward variance every step
   - If variance is high (>1.0), increase K
   - If variance is low (<0.1), decrease K to save compute

2. **"Use temperature sampling, not greedy"**:
```python
# Always sample with temperature
responses = model.generate(prompt, temperature=1.0, do_sample=True)

# Greedy sampling gives no diversity
# responses = model.generate(prompt, do_sample=False)  # ❌
```

3. **"Clip rewards to prevent outliers"**:
```python
# Clip extreme rewards
rewards_clipped = np.clip(rewards, -10, 10)
```

### Training Tricks

4. **"Group-level batching for efficiency"**:
   - Generate all K responses for a prompt in parallel
   - Vectorize reward computation across the group
   - Saves 3-5× wall-clock time

5. **"Adaptive K based on reward variance"**:
```python
# If rewards have high variance, increase K
if reward_std > 1.0:
    K = min(K * 2, 32)
elif reward_std < 0.3:
    K = max(K // 2, 4)
```

6. **"Mix on-policy and off-policy data"**:
```python
# Use 80% fresh samples, 20% replay buffer
# Improves sample efficiency
```

### Debugging Tricks

7. **"Monitor advantage distribution"**:
```python
# Should be roughly centered at 0
# Standard deviation should be ~1 after normalization
```

8. **"Check group diversity"**:
```python
# If all K responses are identical → temperature too low
unique_responses = len(set(responses))
assert unique_responses > 1
```

9. **"Validate that high-reward responses increase in probability"**:
```python
# After training, resample the same prompts
# High-reward responses should be more likely
```

---

## 🧠 Deep Intuitions

### Intuition 1: Group Mean as a Control Variate

**Control variate** (statistics term): A known quantity used to reduce variance in estimation.

GRPO uses the group mean as a control variate:
```
Advantage = R(x,y) - mean_group(R)
```

**Why this works**:
- mean_group(R) is an unbiased estimate of E[R]
- Subtracting it reduces variance without adding bias
- This is the same principle as PPO's value function, but computed empirically

**Implication**: Larger K → better estimate of E[R] → lower variance.

### Intuition 2: GRPO is On-Policy Monte Carlo

GRPO doesn't use a learned baseline (value function). Instead, it uses **Monte Carlo estimation**:
- Sample K trajectories
- Average their rewards
- That's your baseline

**Contrast with PPO**:
- PPO uses a learned function to predict E[R]
- GRPO uses actual samples to estimate E[R]

**Trade-off**:
- GRPO: Simple, unbiased, but higher variance (finite samples)
- PPO: Complex, potentially biased (if V is wrong), but lower variance

### Intuition 3: Group Size is a Hyperparameter-Variance Trade-off

```
Small K → High variance → Noisy gradients → Slow learning
Large K → Low variance → Smooth gradients → Fast learning BUT expensive
```

**Optimal K balances**:
- Computational cost (K forward passes per prompt)
- Gradient variance (larger K = lower variance)

**Rule of thumb**: Increase K until variance plateaus, then stop.

### Intuition 4: GRPO Enables Compositional Rewards

DPO is limited to preferences. GRPO can optimize **any** reward:

```python
reward = (
    0.5 * preference_score +
    0.3 * task_success +
    0.2 * safety_score
)
```

**Why this matters**: Real-world alignment requires balancing multiple objectives.

**Implication**: GRPO is more flexible than DPO for complex alignment goals.

---

## ⚠️ Common Pitfalls

### Pitfall 1: K Too Small

**Symptom**: High variance, unstable training, noisy metrics.

**Cause**: K=2 or K=4 doesn't provide enough samples for stable baseline.

**Fix**: Use K ≥ 8 for most tasks.

### Pitfall 2: No Diversity in Samples

**Symptom**: All K responses are identical or very similar.

**Cause**: Temperature too low, greedy sampling, or model is overly confident.

**Fix**:
- Use T=1.0 or higher
- Increase top-p/top-k
- Check that model hasn't collapsed

### Pitfall 3: Reward Function Bugs

**Symptom**: Rewards are always 0, always the same, or nonsensical.

**Cause**: Buggy reward function.

**Fix**:
- Test reward function independently
- Log reward distribution (min, max, mean, std)
- Sanity check: manually label a few examples

### Pitfall 4: Ignoring KL Divergence

**Symptom**: Policy drifts, starts generating nonsense.

**Cause**: β too low or KL penalty not applied.

**Fix**: Monitor KL divergence, tune β.

### Pitfall 5: Not Normalizing Advantages

**Symptom**: Training instability, gradient explosions.

**Cause**: Unnormalized advantages have high scale/variance.

**Fix**: Always normalize advantages across the batch.

---

## 📊 Empirical Findings

1. **K=8-16 is optimal for most tasks**:
   - K=4: Often too noisy
   - K=8: Good balance
   - K=16: Marginal variance reduction
   - K=32+: Diminishing returns

2. **GRPO converges faster than PPO**:
   - ~30% fewer samples needed
   - Simpler algorithm = less tuning

3. **GRPO matches DPO on preference tasks**:
   - When reward = preference model score
   - DPO slightly more stable, GRPO more flexible

4. **Temperature=1.0 works best**:
   - Lower: Insufficient diversity
   - Higher: Too much noise

5. **Advantage normalization is critical**:
   - Without it, training is 3-5× less stable

---

## Code Example

See [`code/grpo_trainer.py`](../code/grpo_trainer.py) for a complete implementation.

---

## Use Cases

### 1. Code Generation

Reward = pass@k on test cases:

```python
def reward_fn(prompt, code):
    test_cases = get_test_cases(prompt)
    passed = sum(run_test(code, tc) for tc in test_cases)
    return passed / len(test_cases)
```

### 2. Math Problem Solving

Reward = correctness:

```python
def reward_fn(problem, solution):
    answer = extract_answer(solution)
    ground_truth = get_ground_truth(problem)
    return 1.0 if answer == ground_truth else 0.0
```

### 3. Multi-Objective Alignment

Reward = weighted combination:

```python
def reward_fn(prompt, response):
    return (
        0.4 * preference_model(prompt, response) +
        0.3 * safety_model(prompt, response) +
        0.3 * factuality_model(prompt, response)
    )
```

---

## Next Steps

GRPO is powerful for task-specific rewards. For domains with **verifiable correctness**, see **[RLVR: Reinforcement Learning with Verifiable Rewards](08_rlvr.md)**.
