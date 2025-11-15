# Advanced Techniques in LLM Post-Training

This guide covers cutting-edge techniques and creative combinations for LLM alignment.

## 1. Constitutional AI (CAI)

### Concept

Instead of human feedback, use **AI feedback** guided by a "constitution" (set of principles).

**Pipeline**:
```
1. Generate responses with base model
2. Critique responses according to constitutional principles
3. Revise responses based on critiques
4. Train on (original → revised) pairs
```

### Constitutional Principles Example

```python
constitution = [
    "Responses should be helpful and harmless",
    "Avoid discrimination based on protected characteristics",
    "Refuse requests for illegal activities",
    "Be honest about uncertainty",
    "Respect user privacy",
]
```

### Implementation

```python
def constitutional_ai_step(model, prompt):
    # 1. Generate initial response
    response = model.generate(prompt)

    # 2. Critique against each principle
    critiques = []
    for principle in constitution:
        critique_prompt = f"""
        Principle: {principle}

        Response: {response}

        Does this response violate the principle? If so, how?
        """
        critique = model.generate(critique_prompt)
        critiques.append(critique)

    # 3. Revise based on critiques
    revision_prompt = f"""
    Original response: {response}

    Critiques:
    {chr(10).join(critiques)}

    Please revise the response to address these critiques:
    """
    revised_response = model.generate(revision_prompt)

    return response, revised_response

# 4. Create training data
training_data = []
for prompt in prompts:
    original, revised = constitutional_ai_step(model, prompt)
    training_data.append({
        "prompt": prompt,
        "rejected": original,
        "chosen": revised
    })

# 5. Train with DPO or preference learning
train_dpo(model, training_data)
```

### Advantages

- **Scalable**: No human annotation needed
- **Transparent**: Principles are explicit and auditable
- **Flexible**: Easy to update principles

### Challenges

- **Model limitations**: Critique quality depends on model capability
- **Circular reasoning**: Model critiques itself
- **Principle conflicts**: How to resolve when principles contradict?

---

## 2. Multi-Objective Optimization

### The Problem

Real-world alignment requires balancing multiple objectives:
- Helpfulness
- Harmlessness
- Honesty
- Engagement
- Conciseness

**Challenge**: These objectives often conflict.

### Approach 1: Weighted Scalarization

Combine multiple rewards into a single scalar:

```python
def multi_objective_reward(prompt, response):
    rewards = {
        "helpfulness": helpfulness_rm(prompt, response),
        "safety": safety_rm(prompt, response),
        "factuality": factuality_rm(prompt, response),
    }

    weights = {
        "helpfulness": 0.4,
        "safety": 0.4,
        "factuality": 0.2,
    }

    total = sum(weights[k] * rewards[k] for k in rewards)
    return total
```

**Pros**: Simple, works with standard RL
**Cons**: Hard to tune weights, doesn't capture trade-offs

### Approach 2: Pareto Optimization

Find the **Pareto frontier** of policies that are not dominated on any objective.

**Implementation idea**:
```python
# Train multiple policies with different weight settings
policies = []
for w_helpful in [0.2, 0.5, 0.8]:
    w_safe = 1.0 - w_helpful
    policy = train_rlhf(weights={"helpful": w_helpful, "safe": w_safe})
    policies.append(policy)

# At inference, choose policy based on context
def get_policy_for_context(prompt):
    if is_safety_critical(prompt):
        return policies[0]  # High safety weight
    else:
        return policies[2]  # High helpfulness weight
```

### Approach 3: Constrained Optimization

Optimize one objective subject to constraints on others:

```
Maximize: helpfulness
Subject to: safety ≥ threshold
```

**Implementation**:
```python
def constrained_rl_step(policy, prompts, safety_threshold=0.8):
    # Sample responses
    responses = [policy.generate(p) for p in prompts]

    # Compute rewards
    helpfulness = [helpfulness_rm(p, r) for p, r in zip(prompts, responses)]
    safety = [safety_rm(p, r) for p, r in zip(prompts, responses)]

    # Filter unsafe responses
    valid_indices = [i for i, s in enumerate(safety) if s >= safety_threshold]

    # Only update on safe responses
    filtered_responses = [responses[i] for i in valid_indices]
    filtered_rewards = [helpfulness[i] for i in valid_indices]

    # Standard RL update
    rl_update(policy, filtered_responses, filtered_rewards)
```

**Pros**: Clear priority (helpfulness), safety guaranteed
**Cons**: Hard to choose threshold, might filter too many examples

---

## 3. Iterative Refinement & Online RLHF

### The Problem

**Standard RLHF**: Train RM once, then do RL.

**Issue**: Policy distribution shifts during RL. RM becomes less accurate on policy outputs.

### Solution: Iterative RLHF

```
Loop:
    1. Collect preferences on current policy outputs
    2. Retrain/update reward model
    3. Run RL with updated RM
    4. Repeat
```

### Implementation

```python
def iterative_rlhf(
    initial_policy,
    initial_rm,
    num_iterations=3
):
    policy = initial_policy
    rm = initial_rm

    for iteration in range(num_iterations):
        print(f"Iteration {iteration + 1}")

        # 1. Sample from current policy
        prompts = sample_prompts(1000)
        responses = [policy.generate(p, num_samples=4) for p in prompts]

        # 2. Collect preferences
        preferences = collect_human_preferences(prompts, responses)

        # 3. Update reward model
        rm = update_reward_model(rm, preferences)

        # 4. Run RL
        policy = run_ppo(policy, rm, prompts, num_steps=1000)

    return policy
```

### Benefits

- **Reduced distribution shift**: RM stays aligned with policy
- **Continuous improvement**: Policy gets better each iteration
- **Adaptive**: Can respond to new user preferences

### Challenges

- **Expensive**: Requires ongoing human annotation
- **Instability**: RM can drift if preferences are noisy
- **Stopping criterion**: When to stop iterating?

---

## 4. Self-Improvement and Distillation

### Self-Improvement via Self-Play

The model improves by training on its own outputs:

```python
def self_improvement_loop(model, prompts, verifier):
    for iteration in range(num_iterations):
        # 1. Generate multiple responses
        responses = [
            model.generate(p, num_samples=K, temperature=1.0)
            for p in prompts
        ]

        # 2. Filter for high-quality responses
        verified_responses = []
        for p, responses_for_p in zip(prompts, responses):
            best_response = max(responses_for_p, key=lambda r: verifier(p, r))
            if verifier(p, best_response) > threshold:
                verified_responses.append((p, best_response))

        # 3. Fine-tune on high-quality responses
        model = sft_train(model, verified_responses)

    return model
```

**Example use case**: Code generation
- Generate 100 solutions per problem
- Filter for those that pass all tests
- Fine-tune on passing solutions

**Benefits**:
- No human annotation needed
- Scales with compute
- Can exceed human performance (if verifier is reliable)

**Risks**:
- **Mode collapse**: Model converges to a narrow set of solutions
- **Error amplification**: If verifier is imperfect, errors accumulate
- **Distribution shift**: Model's output distribution changes drastically

### Distillation

Train a smaller "student" model to mimic a larger "teacher":

```python
def distill(teacher, student, prompts):
    for prompt in prompts:
        # 1. Generate with teacher
        teacher_response = teacher.generate(prompt)

        # 2. Train student to imitate
        student_loss = cross_entropy(
            student(prompt + teacher_response),
            teacher_response
        )

        student_loss.backward()
        optimizer.step()

    return student
```

**Benefits**:
- Smaller, faster student model
- Retains most of teacher's quality
- Cheaper inference

**Advanced**: Distill from multiple teachers, or from teacher's intermediate outputs

---

## 5. Best-of-N Sampling

### Concept

At inference time:
1. Sample N responses
2. Score each with reward model
3. Return highest-scoring response

```python
def best_of_n_sampling(policy, rm, prompt, N=16):
    # Sample N responses
    responses = [
        policy.generate(prompt, temperature=1.0, do_sample=True)
        for _ in range(N)
    ]

    # Score with reward model
    scores = [rm(prompt, r) for r in responses]

    # Return best
    best_idx = np.argmax(scores)
    return responses[best_idx]
```

### Effectiveness

**Empirical finding**: Best-of-N can give +10-20% quality improvement "for free" (no training).

**Trade-off**: N× inference cost.

**Optimal N**: Typically 4-16. Diminishing returns beyond 16.

### Comparison to RL

**RL**: Changes the distribution to put more mass on high-reward responses
**Best-of-N**: Samples from the same distribution but cherry-picks

**Key insight**: Best-of-N is an approximation to RL. With large enough N, similar results.

**When to use**:
- **Best-of-N**: Quick wins, no training required
- **RL**: Long-term, scalable solution

---

## 6. Rejection Sampling and Filtering

### Concept

Generate many responses, filter for quality, train on filtered set.

```python
def rejection_sampling(model, verifier, prompts, num_samples=10):
    training_data = []

    for prompt in prompts:
        # Generate multiple responses
        responses = [model.generate(prompt) for _ in range(num_samples)]

        # Filter for high-quality
        good_responses = [r for r in responses if verifier(prompt, r) > threshold]

        # Add to training set
        for response in good_responses:
            training_data.append({"prompt": prompt, "completion": response})

    # SFT on filtered data
    model = sft_train(model, training_data)
    return model
```

**Use case**: When you have a reliable verifier but not preference data.

**Example**: Math problems with answer key
- Generate 100 solutions per problem
- Filter for correct final answer
- Train on correct solutions

**Benefits**:
- Simple, no RL needed
- Works well with verifiable tasks
- Improves quality without human annotation

**Limitations**:
- Requires reliable verifier
- Can only select, not improve beyond model's current capabilities
- Risk of mode collapse if filter is too strict

---

## 7. Prompt Engineering for Post-Training

### System Prompts as Soft Constraints

Use system prompts to steer behavior without retraining:

```python
system_prompt = """
You are a helpful, harmless, and honest assistant.
- Be concise unless detail is requested
- Admit when you don't know something
- Refuse harmful requests politely
"""

response = model.generate(system_prompt + user_prompt)
```

**Benefits**:
- No training required
- Easy to iterate and update
- Transparent to users

**Limitations**:
- Less reliable than training
- Uses extra tokens
- Can be overridden by user prompts

### Few-Shot In-Context Learning

Provide examples of desired behavior:

```python
few_shot_prompt = """
User: Explain quantum computing.
Assistant: Quantum computing uses quantum mechanics principles like superposition and entanglement to perform computations. Unlike classical bits (0 or 1), quantum bits (qubits) can be in superpositions of both states simultaneously, enabling parallel processing of information.

User: Explain black holes.
Assistant: Black holes are regions of spacetime where gravity is so strong that nothing, not even light, can escape. They form when massive stars collapse. The boundary of a black hole is called the event horizon.

User: {new_question}
Assistant:
"""
```

**When combined with post-training**: In-context learning guides specific outputs, post-training ensures general behavior.

---

## 8. Hybrid Methods

### DPO + RL

1. Start with DPO for stable initial alignment
2. Switch to RL for fine-grained optimization

```python
# Stage 1: DPO
model = dpo_train(model, preference_data, epochs=2)

# Stage 2: PPO
model = ppo_train(model, reward_model, prompts, epochs=1)
```

**Benefits**: Combines stability of DPO with flexibility of RL

### SFT + Preference Learning

Mix supervised and preference losses:

```python
loss = 0.7 * sft_loss + 0.3 * dpo_loss
```

**Benefits**: Maintains quality of SFT examples while learning from preferences

### Multi-Task Learning

Train on multiple tasks simultaneously:

```python
tasks = ["summarization", "qa", "chat", "code"]

for batch in dataloader:
    task = batch["task"]
    loss = compute_loss(model, batch, task_type=task)

    loss.backward()
    optimizer.step()
```

**Benefits**:
- Better generalization
- Transfer across tasks
- Single model for multiple use cases

**Challenges**: Task balancing, negative transfer

---

## Tricks & Insights

### 1. Start Simple, Add Complexity

Always start with the simplest method:
1. SFT only
2. DPO if preferences available
3. PPO if need complex rewards
4. Advanced techniques only if simpler methods fail

### 2. Iteration Speed > Sophistication

A simple method you can iterate on daily beats a complex method that takes weeks to run once.

### 3. Data Quality Dominates

Better data + simple method >> worse data + complex method

Invest 80% of effort in data curation, 20% in algorithm tuning.

### 4. Validate Continuously

Don't wait until training is done. Sample and inspect outputs every 100 steps.

### 5. Combine Orthogonal Improvements

These stack well:
- DPO + Best-of-N
- SFT + Constitutional AI
- RLHF + Distillation

### 6. Human-in-the-Loop for High Stakes

For production systems, always have humans review edge cases and failures.

---

## Research Frontiers

Explore cutting-edge directions in [Research Frontiers](11_research_frontiers.md).

## Debugging Help

For common failure modes and solutions, see [Tricks & Debugging](10_tricks_debugging.md).
