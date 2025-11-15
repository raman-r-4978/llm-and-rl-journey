# Tricks & Debugging Guide

A practical handbook for diagnosing and fixing common issues in LLM post-training.

## Common Failure Modes

### 1. Loss Doesn't Decrease

**Symptoms**:
- Loss stays flat or fluctuates randomly
- No improvement in metrics

**Possible Causes**:

#### a) Learning Rate Too Low
```python
# Check: Is LR appropriate for the method?
SFT: 1e-5 to 5e-5
RLHF: 1e-6 to 5e-6
DPO: 5e-7 to 1e-6
```

**Fix**: Increase LR by 2-5×

#### b) Frozen Model Weights

```python
# Check: Are weights actually updating?
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"{name}: {param.grad.abs().mean()}")

# If all gradients are 0 or None → weights are frozen
```

**Fix**: Unfreeze layers:
```python
for param in model.parameters():
    param.requires_grad = True
```

#### c) Data Pipeline Broken

```python
# Check: Is data actually loading?
for batch in dataloader:
    print(batch)
    break

# Verify: inputs and labels are correct
```

**Fix**: Debug data loading, check for corrupted data

---

### 2. Loss Explodes / NaN

**Symptoms**:
- Loss shoots to infinity
- NaN in gradients or outputs

**Possible Causes**:

#### a) Learning Rate Too High

```python
# Gradient norms before explosion
for param in model.parameters():
    if param.grad is not None:
        print(param.grad.norm())
# If norms are >100 → LR too high
```

**Fix**: Lower LR by 10×

#### b) No Gradient Clipping

```python
# Add gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

#### c) Numerical Instability

```python
# Check: Are you computing log(0)?
log_probs = torch.log(probs + 1e-8)  # Add epsilon!

# Check: Division by zero
normalized = x / (x.std() + 1e-8)  # Add epsilon!
```

**Fix**: Add small epsilon to prevent log(0) or division by zero

---

### 3. Model Generates Nonsense

**Symptoms**:
- Outputs are gibberish: "asdfjkl asdfjkl asdfjkl"
- Repetitive patterns
- Random tokens

**Possible Causes**:

#### a) KL Penalty Too Low (RLHF/GRPO)

```python
# Check KL divergence
kl = compute_kl(policy_logits, ref_logits)
print(f"KL divergence: {kl.mean()}")

# If KL > 0.1 → policy has diverged
```

**Fix**: Increase β (KL coefficient):
```python
beta = 0.05  # Was 0.01, increase to 0.05
```

#### b) Policy Drift (RL methods)

Policy has moved too far from reference model.

**Fix**: Reset to earlier checkpoint, use higher β

#### c) Catastrophic Forgetting

Model has forgotten language modeling basics.

**Fix**:
- Mix in pre-training data (5-10%)
- Lower learning rate
- Use LoRA instead of full fine-tuning

---

### 4. Model Refuses Everything

**Symptoms**:
- Model says "I can't help with that" for all queries
- Overly cautious

**Possible Causes**:

#### a) Too Many Refusal Examples

**Fix**: Balance training data:
```python
# Ensure refusals are <10% of training data
refusal_ratio = num_refusals / total_examples
assert refusal_ratio < 0.1
```

#### b) Safety Reward Model Too Aggressive

**Fix**: Lower weight on safety reward:
```python
# Was: 0.5 * safety + 0.5 * helpfulness
# Now: 0.3 * safety + 0.7 * helpfulness
```

---

### 5. Mode Collapse

**Symptoms**:
- Model always generates similar responses
- Low diversity in outputs
- Entropy decreases rapidly

**Possible Causes**:

#### a) Temperature Too Low

```python
# Check sampling temperature
# Should be 0.8-1.0 for training, not 0.1
responses = model.generate(prompt, temperature=1.0)
```

#### b) Over-Optimization

Trained too long on the same data.

**Fix**:
- Stop training earlier
- Use best checkpoint (not latest)

#### c) Reward Model Bias

RM prefers a specific style/template.

**Fix**:
- Retrain RM with more diverse data
- Ensemble multiple RMs

---

### 6. Length Exploitation

**Symptoms**:
- Model generates extremely long responses
- Length keeps increasing during training

**Possible Causes**:

#### a) Reward Model Length Bias

```python
# Check correlation
correlation(response_length, reward)
# If >0.7 → strong length bias
```

**Fix**: Add length penalty:
```python
reward_adjusted = reward - 0.01 * length
```

Or normalize rewards by length:
```python
reward_per_token = reward / length
```

#### b) No Length Control

**Fix**: Add explicit length penalty to objective:
```python
loss = policy_loss - alpha * abs(length - target_length)
```

---

### 7. Slow Convergence

**Symptoms**:
- Loss decreases very slowly
- Many epochs needed

**Possible Causes**:

#### a) Batch Size Too Small

```python
# Effective batch size should be ≥128
effective_batch_size = per_device_batch_size * gradient_accumulation_steps
```

**Fix**: Increase batch size via gradient accumulation

#### b) Data Quality Issues

Low-quality or noisy data slows learning.

**Fix**: Curate data more carefully, remove noise

#### c) Learning Rate Too Low

**Fix**: Increase LR (with warmup)

---

### 8. Reward Hacking

**Symptoms**:
- Reward model scores increase
- But human evaluation shows quality decrease
- Model finds adversarial examples

**Possible Causes**:

#### a) Reward Model Flaws

RM has blind spots that policy exploits.

**Fix**:
- Ensemble multiple RMs
- Iteratively update RM on policy outputs
- Increase KL penalty

#### b) Insufficient KL Constraint

**Fix**: Increase β

#### c) Distribution Shift

RM trained on SFT outputs, policy is now far from SFT.

**Fix**: Collect preferences on current policy outputs, retrain RM

---

## Debugging Checklist

When something goes wrong, go through this checklist:

### Data

- [ ] Is data loading correctly?
- [ ] Are prompts and completions paired correctly?
- [ ] Is there diversity in the data?
- [ ] Are there duplicates?
- [ ] Is the data balanced (not 99% one category)?

### Model

- [ ] Are weights unfrozen?
- [ ] Is the model in training mode (`model.train()`)?
- [ ] Are gradients flowing? (Check `param.grad`)
- [ ] Is the architecture correct?

### Training

- [ ] Is learning rate appropriate?
- [ ] Is batch size large enough?
- [ ] Are you using gradient clipping?
- [ ] Is the optimizer configured correctly?
- [ ] Are you logging metrics?

### RLHF-Specific

- [ ] Is KL divergence reasonable (<0.05)?
- [ ] Is reward model evaluating correctly?
- [ ] Are advantages normalized?
- [ ] Is reference model frozen?

### Output Quality

- [ ] Sample outputs every N steps—do they look good?
- [ ] Compare to baseline—is new model better?
- [ ] Check for repetition, nonsense, length bias

---

## Diagnostic Tools

### 1. Loss Visualization

```python
import matplotlib.pyplot as plt

plt.plot(losses)
plt.xlabel("Step")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.show()

# Healthy: Smooth decrease
# Unhealthy: Flat, spiky, or diverging
```

### 2. Gradient Norms

```python
def log_gradient_norms(model):
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    return total_norm

# Log every step
grad_norm = log_gradient_norms(model)
print(f"Gradient norm: {grad_norm}")

# Should be: 0.1 - 10
# If >100: Gradient explosion
# If <0.01: No learning
```

### 3. Reward Distribution

```python
rewards = [rm(prompt, response) for prompt, response in zip(prompts, responses)]

plt.hist(rewards, bins=50)
plt.xlabel("Reward")
plt.ylabel("Frequency")
plt.show()

# Healthy: Roughly Gaussian, some spread
# Unhealthy: All same value, bimodal, extreme outliers
```

### 4. KL Divergence Tracking

```python
kl_divs = []
for step in training_steps:
    kl = compute_kl(policy, reference)
    kl_divs.append(kl)

plt.plot(kl_divs)
plt.xlabel("Step")
plt.ylabel("KL Divergence")
plt.axhline(y=0.05, color='r', linestyle='--', label='Danger zone')
plt.legend()
plt.show()

# Should stay <0.05
```

### 5. Sample Outputs

```python
def sample_and_inspect(model, prompts, step):
    print(f"\n=== Step {step} ===")
    for prompt in prompts[:5]:  # Sample 5
        response = model.generate(prompt)
        print(f"Prompt: {prompt}")
        print(f"Response: {response}\n")

# Call every 100 steps
if step % 100 == 0:
    sample_and_inspect(model, val_prompts, step)
```

---

## Production Considerations

### 1. Evaluation Pipelines

Don't rely on training metrics alone. Build comprehensive eval:

```python
eval_suite = {
    "helpfulness": evaluate_helpfulness(model, test_set),
    "safety": evaluate_safety(model, safety_set),
    "factuality": evaluate_factuality(model, fact_set),
    "instruction_following": evaluate_if(model, if_set),
}

for metric, score in eval_suite.items():
    print(f"{metric}: {score}")
```

### 2. A/B Testing

Before deploying, run A/B tests:
```python
# Serve 10% of traffic with new model
# Compare to baseline on real users
metrics = ab_test(model_new, model_baseline, traffic_split=0.1)
```

### 3. Monitoring in Production

```python
# Log these in production
monitoring = {
    "response_length": track_length_distribution(),
    "refusal_rate": track_refusal_rate(),
    "latency": track_latency(),
    "user_satisfaction": track_thumbs_up_down(),
}

# Set alerts
if refusal_rate > 0.3:
    alert("Refusal rate too high!")
```

### 4. Rollback Plan

Always keep the previous model:
```python
# Deploy new model
deploy(model_new)

# Monitor for 24-48 hours
if any_metric_degraded():
    rollback(model_baseline)
```

### 5. Continuous Improvement

Post-training is never "done":
```python
# Collect failures from production
failures = collect_user_flagged_responses()

# Create new training data
new_data = create_training_examples(failures)

# Retrain periodically (weekly/monthly)
model = iterative_train(model, new_data)
```

---

## Scaling Laws for Post-Training

### Data Scaling

```python
# Approximate scaling laws (empirical)
model_quality = a * log(num_examples) + b

# Implications:
# 1K → 10K examples: Large improvement
# 10K → 100K examples: Moderate improvement
# 100K → 1M examples: Diminishing returns

# Better strategy: Improve data quality, not just quantity
```

### Model Size Scaling

```python
# Larger models are easier to align (empirically)

SFT data needed:
    1B params: 50K examples
    7B params: 20K examples
    30B params: 10K examples
    70B params: 5K examples

# Larger models learn from fewer examples
```

### Compute Scaling

```python
# RLHF compute costs (relative to SFT)

SFT: 1×
DPO: 2×
PPO: 10-20×
Iterative RLHF: 30-50×

# Cheaper methods often work just as well
```

---

## Tips from the Trenches

### 1. Always Start with SFT

Don't skip to RL. SFT is fast, simple, and often sufficient.

### 2. Data Quality > Quantity

1,000 perfect examples >> 100,000 mediocre examples

### 3. Log Everything

You can't debug what you can't see. Log all metrics, sample outputs, intermediate values.

### 4. Small-Scale Experiments First

Test on 1% of data, 1 epoch. Make sure it works before scaling up.

### 5. Human Evaluation is King

Automated metrics mislead. Always validate with humans.

### 6. Iterate Quickly

Weekly deployments >> monthly. Fail fast, learn fast.

### 7. Trust Your Instincts

If outputs "feel wrong," they probably are. Don't ignore intuition.

### 8. Keep It Simple

Complexity is the enemy. Simplest method that works wins.

---

## When to Give Up and Try Something Else

If after 3 serious attempts you still have:
- NaN losses
- No quality improvement
- Severe reward hacking
- Mode collapse

**→ Switch methods**

Example decision tree:
```
SFT not working → Check data quality
DPO not working → Try RLHF (or vice versa)
RLHF not working → Try simpler (DPO) or different reward model
All RL failing → Go back to SFT with better data
```

**Remember**: The algorithm is rarely the bottleneck. Data quality is.

---

## Further Reading

- [Research Frontiers](11_research_frontiers.md): Cutting-edge techniques
- [Resources](resources.md): Papers, courses, codebases

---

**Happy debugging!** 🐛🔧
