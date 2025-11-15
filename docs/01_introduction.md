# Introduction to LLM Post-Training

## Why Post-Training Matters

Pre-trained language models are powerful but **unaligned**. They predict the next token based on internet text, which means they:
- Don't follow instructions reliably
- Can produce harmful or biased content
- Lack task-specific capabilities
- Don't reflect human preferences

**Post-training** transforms raw LLMs into helpful, harmless, and honest assistants.

## The Post-Training Landscape

```
Pre-trained LLM
      ↓
Supervised Fine-Tuning (SFT)
      ↓
Reward Modeling (RM)
      ↓
┌─────────────────────┐
│  Reinforcement      │
│  Learning Phase     │
├─────────────────────┤
│ • RLHF + PPO       │ ← Traditional approach
│ • DPO              │ ← Modern alternative
│ • GRPO, RLVR, etc │ ← Cutting-edge
└─────────────────────┘
```

## Key Paradigms

### 1. The Traditional Pipeline (RLHF)
1. **SFT**: Fine-tune on demonstrations
2. **RM**: Train reward model on preferences
3. **RL**: Optimize policy with PPO

**Pros**: Well-understood, proven at scale
**Cons**: Complex, expensive, unstable training

### 2. The Direct Optimization Approach (DPO)
Skip the reward model entirely and optimize preferences directly.

**Pros**: Simpler, more stable, cheaper
**Cons**: Less flexible for complex reward functions

### 3. Hybrid & Advanced Methods
- **GRPO**: Best of both worlds with group-based optimization
- **RLVR**: Leverage verifiable rewards for specific domains
- **Constitutional AI**: Rule-based self-improvement

## Key Challenges

### 1. Reward Hacking
The model finds shortcuts to maximize reward without actually improving quality.

**Example**: Generating verbose responses to inflate "helpfulness" scores.

### 2. Distribution Shift
The model drifts too far from the initial distribution, leading to:
- Nonsensical outputs
- Mode collapse
- Forgetting capabilities

### 3. Scalability
Post-training is expensive:
- Multiple models in memory (policy, reference, reward, value)
- Large batch sizes for stable gradients
- Many GPU hours per iteration

### 4. Evaluation
How do you know if it's working?
- Human eval is expensive and slow
- Automated metrics often miss quality issues
- Reward model scores can be gamed

## The Meta-Challenge: Data Quality

**The hardest truth**: Post-training quality is bottlenecked by data quality, not algorithms.

- Great data + simple methods > poor data + complex methods
- Most "tricks" are actually compensating for data issues
- Data curation is where experts spend 80% of their time

---

## ✅ Tricks & Insights

### Core Insights

1. **SFT is underrated**: A strong SFT model makes RL dramatically easier. Don't rush into RL.

2. **KL penalties are critical**: Without KL divergence constraints, models drift into gibberish. This is the #1 cause of RL failures.

3. **Reward model quality determines ceiling**: Your RL policy can only be as good as your reward model. Garbage RM = garbage policy.

4. **Simplicity wins**: DPO's success shows that simpler methods often outperform complex ones when properly tuned.

### Hard-Won Truths

5. **"The policy is smarter than you think"**: Models find exploits you never imagined. Always assume adversarial optimization.

6. **"Length bias is everywhere"**: Longer responses almost always score higher. You MUST explicitly control for this.

7. **"Reward models lie at the boundaries"**: RMs are confident but wrong on out-of-distribution inputs. Use uncertainty estimation.

8. **"KL divergence is non-negotiable"**: Every successful RL method has some form of staying close to a reference distribution.

### What Researchers Learned After Years

9. **Start with the simplest thing that could work**: Try DPO before RLHF. Try reward model fine-tuning before building a new architecture.

10. **Visualize everything**: Plot response lengths, reward distributions, KL divergences. Anomalies are obvious in plots but invisible in scalar metrics.

11. **The reference model matters more than you think**: Changing reference models changes everything. This is a hyperparameter, not a constant.

12. **Batch size is criminally important**: Small batches = high variance = unstable training. Go as large as memory allows.

---

## 🧠 Intuitive Mental Models

### Mental Model 1: Post-Training as "Sculpting"
- Pre-training creates the marble block (all the knowledge)
- Post-training sculpts it into a specific shape (alignment)
- You can't add knowledge easily, only reveal and refine what's there

### Mental Model 2: The Preference Learning Landscape
Imagine a landscape where:
- **Hills** = preferred responses
- **Valleys** = dispreferred responses
- **RL** = gradient ascent up the hills
- **KL penalty** = rope tethering you to the starting point

Without the rope (KL), you'd climb to weird, extreme peaks that aren't natural language.

### Mental Model 3: The Reward Model as a "Noisy Oracle"
The reward model is like asking a friend for advice:
- Usually right for common situations (in-distribution)
- Confidently wrong for unusual cases (OOD)
- Good at relative comparisons, bad at absolute scores
- Can be manipulated if you know their biases

---

## ⚠️ Common Misconceptions

1. **"More RL steps = better model"**
   - False: Over-optimization leads to reward hacking and mode collapse
   - Truth: There's an optimal stopping point; going further hurts

2. **"Reward model accuracy = RL success"**
   - False: A 70% accurate RM can work better than an 80% one if it's better calibrated
   - Truth: Calibration and OOD robustness matter more than raw accuracy

3. **"DPO replaces RLHF"**
   - False: They're complementary tools with different strengths
   - Truth: DPO works best for direct preference alignment; RLHF excels with complex, composable rewards

4. **"You need massive scale to do post-training"**
   - False: Good results are possible with 1-10K examples and a single GPU
   - Truth: Scale helps but data quality and method choice matter more

---

## Next Steps

Now that you understand the landscape, let's dive into the foundation: **[Supervised Fine-Tuning](02_supervised_finetuning.md)**.

Understanding SFT deeply will make everything else easier. It's the bedrock of all post-training methods.
