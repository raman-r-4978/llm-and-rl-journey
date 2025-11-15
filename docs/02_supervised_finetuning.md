# Supervised Fine-Tuning (SFT)

## Overview

Supervised Fine-Tuning is the first and most critical step in post-training. You're teaching the model to:
1. Follow instructions
2. Maintain a consistent style/persona
3. Use specific formats (e.g., markdown, code blocks)
4. Demonstrate desired behaviors

**Key Insight**: SFT is NOT about adding knowledge—it's about **eliciting** knowledge the pre-trained model already has.

## The SFT Process

```python
# Conceptual flow
for batch in sft_dataset:
    prompt = batch["prompt"]
    target_completion = batch["completion"]

    logits = model(prompt + target_completion)
    loss = cross_entropy_loss(logits, target_completion)

    loss.backward()
    optimizer.step()
```

You're literally just doing language modeling on (prompt, completion) pairs, but those pairs are carefully curated demonstrations.

## Data Collection

### High-Quality Demonstrations

**Golden Rule**: Every example should be something you'd want the model to imitate exactly.

#### What Makes Good SFT Data?

1. **Diverse prompts**: Cover the distribution of real user requests
2. **Excellent responses**: Well-structured, accurate, helpful
3. **Consistent style**: All examples should feel like they're from the same "assistant"
4. **Appropriate length**: Not too verbose, not too terse

#### Data Sources

1. **Human-written**: Gold standard but expensive
   - Hire contractors to write ideal responses
   - Have experts demonstrate complex tasks
   - Typical cost: $10-50 per example

2. **Model-generated + human-edited**: Cost-effective hybrid
   - Generate with a strong model (GPT-4, Claude)
   - Humans edit for quality and consistency
   - Typical cost: $2-10 per example

3. **Curated from existing**: Cheapest but requires care
   - Filter high-quality user interactions
   - Remove PII, errors, harmful content
   - Risk: Can inherit biases from source data

### Dataset Size

**Practical ranges**:
- **Minimum viable**: 1,000-5,000 examples
- **Good performance**: 10,000-50,000 examples
- **Diminishing returns**: > 100,000 examples

**Key insight**: 10,000 high-quality examples >> 100,000 mediocre examples

### Data Mixing Strategies

Don't just mix your data randomly. Consider:

```python
dataset_mix = {
    "conversational": 0.40,    # General chat
    "instruction_following": 0.30,  # Direct tasks
    "reasoning": 0.15,         # Math, logic, coding
    "safety": 0.10,           # Refusals, boundaries
    "factual": 0.05,          # Knowledge questions
}
```

**Why this matters**: The model will reflect these proportions in deployment. Too much of any category creates imbalance.

## Training Dynamics

### Learning Rate

**Most critical hyperparameter for SFT.**

```python
# Typical ranges
learning_rate = {
    "Full fine-tuning": 1e-5 to 5e-5,
    "LoRA/adapter": 1e-4 to 3e-4,
    "Large models (>30B)": 1e-6 to 1e-5,
}
```

**Signs you're too high**:
- Loss increases or explodes
- Model outputs gibberish
- Severe catastrophic forgetting

**Signs you're too low**:
- Loss plateaus early
- Model barely changes from base
- Slow convergence

### Number of Epochs

**Critical trade-off**: Underfit vs. overfit

```python
# Heuristic: Target 1-3 epochs
num_epochs = max(1, min(3, 10_000 / len(dataset)))
```

**Why?**
- **1 epoch**: Sees each example once (underfit for small datasets)
- **3 epochs**: Strong learning without severe overfitting
- **>5 epochs**: Memorization risk, loss of generalization

**Advanced trick**: Early stopping based on held-out perplexity.

### Batch Size

Larger is generally better for SFT:

```python
# Effective batch size guidelines
effective_batch_size = {
    "Minimum": 32,
    "Recommended": 128-256,
    "Optimal": 512-1024,
}
```

Use gradient accumulation if GPU memory is limited:

```python
gradient_accumulation_steps = effective_batch_size // per_device_batch_size
```

### Sequence Length

**Don't train on ultra-long sequences unless necessary.**

```python
max_seq_length = {
    "General chat": 2048,
    "Long-form content": 4096,
    "Code/documents": 8192,
}
```

**Why**: Longer sequences = more memory, slower training, harder optimization. Only go long if your use case requires it.

## Catastrophic Forgetting

**The Problem**: Fine-tuning can make the model forget capabilities from pre-training.

**Example**: After SFT on chat, the model might become worse at code completion.

### Prevention Strategies

#### 1. Data Mixing with Pre-training Data

Mix in 5-10% of pre-training data:

```python
sft_dataset = {
    "custom_data": 0.90,
    "general_text": 0.10,  # From pre-training corpus
}
```

#### 2. Lower Learning Rates

Less aggressive updates = less forgetting.

#### 3. Replay Buffers

Periodically evaluate on diverse tasks and add failures back to training.

#### 4. Adapter Methods (LoRA)

Instead of full fine-tuning, train low-rank adapters:

```python
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,  # Rank
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
)

model = get_peft_model(model, lora_config)
```

**Benefit**: Base model stays frozen, reducing forgetting.

## Evaluation

### Automated Metrics

```python
metrics = {
    "Perplexity": "Lower is better (but can be gamed)",
    "Exact match": "For factual questions",
    "BLEU/ROUGE": "For generation tasks (weak signal)",
    "Pass@k": "For code generation",
}
```

**Reality check**: These correlate poorly with human judgment for open-ended generation.

### Human Evaluation

The gold standard:

1. **Side-by-side comparisons**: Base vs. fine-tuned
2. **Likert scales**: Rate responses 1-5 on helpfulness, harmlessness, etc.
3. **Task completion**: Can it actually do what you want?

**Pro tip**: Evaluate on held-out prompts, not training prompts. Overfitting looks good on training data!

---

## ✅ Tricks & Insights

### Data Quality Tricks

1. **"The 10x rule"**: One excellent example is worth 10 mediocre ones. Spend time on quality.

2. **"Prompt diversity >> response diversity"**: Cover many types of prompts, even if responses are similar in style.

3. **"Negative examples sparingly"**: Don't include many examples of bad responses. The model learns to imitate, not discriminate.

4. **"Style guide adherence"**: Create a style guide and have annotators follow it religiously. Inconsistency is the enemy.

### Training Tricks

5. **"Warm-up is critical"**: Start with very low LR and ramp up over 100-500 steps. Prevents early instability.

```python
lr_scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=500,
    num_training_steps=total_steps
)
```

6. **"Gradient clipping is non-negotiable"**: Clip at 1.0 to prevent explosions.

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

7. **"Monitor length distributions"**: If average response length changes dramatically, something's wrong.

```python
# Log this every N steps
avg_length = sum(len(r) for r in responses) / len(responses)
```

8. **"Checkpoint averaging"**: Average the last 3-5 checkpoints for better generalization.

```python
# Pseudo-code
final_model = average_checkpoints([ckpt_1, ckpt_2, ckpt_3])
```

### Debugging Tricks

9. **"Overfit a tiny dataset first"**: Take 10 examples, train to 0 loss. If you can't overfit, something's broken.

10. **"Compare to base model constantly"**: Generate side-by-side on diverse prompts. Regression is common.

11. **"Loss spikes mean trouble"**: Sudden loss increases indicate instability. Lower LR or add gradient clipping.

---

## 🧠 Deep Intuitions

### Intuition 1: SFT is "Mode Shaping"

Pre-training learns a distribution over all possible text. SFT **reshapes** this distribution to favor:
- Instruction-following modes
- Helpful, conversational modes
- Specific formatting modes

You're not teaching new knowledge; you're **shifting probability mass** toward desired behaviors.

### Intuition 2: The Imitation Game

SFT models are incredible imitators but poor reasoners. They learn:
- **Surface patterns**: "When I see X format, respond with Y format"
- **Style consistency**: "Sound like this"
- **Template matching**: "This prompt type → this response type"

They don't learn deep reasoning unless your data demonstrates it step-by-step.

### Intuition 3: The Goldilocks Zone

```
Too little data → Underfitting → Generic, unhelpful responses
Just right → Good imitation → Useful, consistent behavior
Too much data or epochs → Overfitting → Robotic, memorized responses
```

**Practical guidance**: You're in the zone when:
- Model follows instructions reliably
- Responses feel natural, not templated
- Handles variations of training prompts well
- Doesn't verbatim copy training examples

### Intuition 4: SFT vs. Pre-training Dynamics

**Pre-training**:
- Massive data, low LR, many epochs
- Goal: Broad knowledge compression

**SFT**:
- Small data, higher LR, few epochs
- Goal: Behavior specialization

If you treat SFT like pre-training (low LR, many epochs, huge data), you get a slow, expensive process with marginal gains.

---

## ⚠️ Common Pitfalls

### Pitfall 1: Too Much Diversity in Responses

**Mistake**: Including many different response styles for the same prompt type.

**Result**: Model is confused, outputs are inconsistent.

**Fix**: Converge on ONE style per prompt type.

### Pitfall 2: Data Contamination

**Mistake**: Including eval data in training, duplicates, or test leakage.

**Result**: Inflated eval metrics, poor real-world performance.

**Fix**: Strict train/eval split. Deduplicate aggressively.

### Pitfall 3: Ignoring the Base Model

**Mistake**: Fine-tuning without checking base model capabilities.

**Result**: You might be degrading things it already does well.

**Fix**: Always benchmark base model first. Only SFT if it actually helps.

### Pitfall 4: Length Bias in Data

**Mistake**: All training examples are 500+ tokens.

**Result**: Model always generates long responses, even when short is appropriate.

**Fix**: Include a range of response lengths in training data.

### Pitfall 5: No Held-Out Validation

**Mistake**: Training without a validation set.

**Result**: Can't detect overfitting or choose the best checkpoint.

**Fix**: Always hold out 5-10% for validation.

---

## 📊 Empirical Findings from Practice

1. **LoRA works surprisingly well**:
   - 90-95% of full fine-tuning quality at 10% memory cost
   - Sweet spot: r=16, alpha=32

2. **More epochs ≠ better**:
   - Beyond 3 epochs, gains are marginal or negative
   - Exception: Tiny datasets (<1000 examples) might benefit from 5 epochs

3. **Cosine LR schedules slightly outperform linear**:
   - But the difference is <2% in practice
   - Linear is simpler and easier to tune

4. **BF16 is free performance**:
   - Faster training, same quality as FP32
   - Only use FP32 if you see instability

5. **Data quality beats quantity after 10K examples**:
   - Improvement from 10K→100K examples is modest
   - Improvement from 1K→10K examples is dramatic

---

## Code Example

See [`code/sft_trainer.py`](../code/sft_trainer.py) for a complete implementation with all these tricks baked in.

---

## Next Steps

With a strong SFT model, you're ready to learn preferences. Next: **[Reward Modeling](03_reward_modeling.md)**.
