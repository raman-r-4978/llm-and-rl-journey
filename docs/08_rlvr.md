# RLVR: Reinforcement Learning with Verifiable Rewards

## Overview

RLVR is an RL paradigm designed for domains where rewards are **verifiable**—meaning correctness can be automatically determined.

**Key domains**:
- **Code generation**: Unit tests verify correctness
- **Math**: Final answer can be checked
- **Formal reasoning**: Proofs can be verified
- **Fact retrieval**: Answers can be validated against knowledge bases

**Key Innovation**: Leverage **process supervision** (step-by-step verification) in addition to outcome supervision (final result).

## The Verifiable Rewards Paradigm

### Outcome Supervision (Standard RL)

```
Prompt → Model → Response → Reward = f(final_output)
```

**Example** (code generation):
```python
reward = 1.0 if all_tests_pass(code) else 0.0
```

**Problem**: Sparse, all-or-nothing feedback. Model doesn't learn *why* it failed.

### Process Supervision (RLVR)

```
Prompt → Model → [Step 1, Step 2, ..., Step N] → Reward per step
```

**Example** (code generation):
```python
rewards = [
    1.0 if syntax_valid(step_1) else 0.0,
    1.0 if logic_correct(step_2) else 0.0,
    ...
    1.0 if all_tests_pass(final_code) else 0.0,
]

total_reward = sum(rewards)
```

**Benefit**: Dense feedback. Model learns which steps are good/bad.

## Process Reward Modeling

### Two Approaches

#### 1. Automatic Verification

Use tools/compilers/interpreters to verify steps:

```python
# Code generation
def verify_step(code_step):
    try:
        ast.parse(code_step)  # Syntax check
        return 1.0
    except SyntaxError:
        return 0.0
```

**Pros**: Fully automated, scalable
**Cons**: Limited to mechanically verifiable properties

#### 2. Learned Process Reward Model

Train a model to predict step-level quality:

```python
# Train on human annotations of intermediate steps
process_rm = train_reward_model(
    data=[
        (problem, step_1, label=good),
        (problem, step_2, label=bad),
        ...
    ]
)

def verify_step(problem, step):
    return process_rm(problem, step)
```

**Pros**: Can capture subtle quality signals
**Cons**: Requires expensive step-level annotations

### Combining Outcome + Process Rewards

```python
def total_reward(problem, solution_steps):
    # Process rewards (intermediate steps)
    process_rewards = [verify_step(step) for step in solution_steps]

    # Outcome reward (final result)
    outcome_reward = verify_final(problem, solution_steps[-1])

    # Weighted combination
    total = (
        0.3 * sum(process_rewards) / len(process_rewards) +  # Average process reward
        0.7 * outcome_reward  # Final outcome reward
    )

    return total
```

**Intuition**: Process rewards guide the model during generation; outcome reward ensures the final answer is correct.

## Step-Level RL Training

### Generating Step-by-Step Solutions

Prompt the model to generate solutions incrementally:

```python
# Math problem
prompt = """
Solve step-by-step:
Problem: What is 15% of 80?

Step 1:
"""

# Model generates
# "Step 1: Convert 15% to decimal: 15/100 = 0.15\nStep 2: Multiply 0.15 by 80..."
```

**Key**: Structure the output to have explicit steps.

### Computing Step-Level Rewards

```python
def compute_step_rewards(problem, solution):
    # Parse steps
    steps = parse_steps(solution)

    # Verify each step
    rewards = []
    for i, step in enumerate(steps):
        # Cumulative context
        context = steps[:i]

        # Verify this step
        reward = verify_step(problem, context, step)
        rewards.append(reward)

    return rewards
```

### Credit Assignment

**Challenge**: Which tokens in the step contributed to the reward?

**Solution 1**: Assign step reward to **all tokens in that step**

```python
token_rewards = []
for step, step_reward in zip(steps, step_rewards):
    tokens_in_step = tokenize(step)
    token_rewards.extend([step_reward] * len(tokens_in_step))
```

**Solution 2**: Assign final outcome reward to **all tokens**

```python
# All tokens receive the same final reward
token_rewards = [final_reward] * len(all_tokens)
```

**Best practice**: Hybrid approach (weighted combination).

## Verification Model Training

### Data Collection

Collect human annotations on intermediate steps:

```
Problem: Solve 2x + 5 = 13

Step 1: Subtract 5 from both sides → 2x = 8  [GOOD]
Step 2: Divide both sides by 2 → x = 4      [GOOD]

Alternative (bad):
Step 1: Add 5 to both sides → 2x = 18       [BAD]
```

**Data format**:
```python
{
    "problem": "...",
    "steps_so_far": ["Step 1: ...", "Step 2: ..."],
    "current_step": "Step 3: ...",
    "label": "good" or "bad"
}
```

### Training Objective

Binary classification or regression:

```python
# Binary classification
def process_rm_loss(problem, steps_so_far, current_step, label):
    score = process_rm(problem, steps_so_far, current_step)
    target = 1.0 if label == "good" else 0.0
    loss = F.binary_cross_entropy(score, target)
    return loss
```

**Architecture**: Same as reward model (LLM + scalar head).

## RLVR Training Loop

```python
def rlvr_training_step(
    policy,
    process_rm,
    outcome_verifier,
    prompts,
    alpha=0.3,  # Process reward weight
    beta=0.7,   # Outcome reward weight
):
    """
    RLVR training step with process + outcome supervision
    """
    # 1. Sample solutions
    solutions = [policy.generate(p) for p in prompts]

    # 2. Parse into steps
    all_steps = [parse_steps(sol) for sol in solutions]

    # 3. Compute process rewards
    process_rewards = []
    for problem, steps in zip(prompts, all_steps):
        step_rewards = [
            process_rm(problem, steps[:i], steps[i])
            for i in range(len(steps))
        ]
        process_rewards.append(step_rewards)

    # 4. Compute outcome rewards
    outcome_rewards = [
        outcome_verifier(problem, steps[-1])
        for problem, steps in zip(prompts, all_steps)
    ]

    # 5. Combine rewards
    total_rewards = []
    for proc_rewards, out_reward in zip(process_rewards, outcome_rewards):
        # Average process reward
        avg_process = sum(proc_rewards) / len(proc_rewards)

        # Weighted combination
        total = alpha * avg_process + beta * out_reward
        total_rewards.append(total)

    # 6. RL update (use PPO, GRPO, etc.)
    # ...standard RL from here
```

## Advantages of RLVR

### 1. Dense Feedback

**Standard RL**:
```
Reward = 0 (wrong final answer)
→ No signal on which part of the solution was wrong
```

**RLVR**:
```
Step 1 reward = 1.0 ✓
Step 2 reward = 1.0 ✓
Step 3 reward = 0.0 ✗  ← Error identified
Step 4 reward = 0.0
→ Clear signal: error occurred at Step 3
```

**Benefit**: Faster learning, better credit assignment.

### 2. Robust to Sparse Outcomes

Many problems have sparse outcome rewards (0 or 1). Process rewards provide intermediate signal even when outcome reward is 0.

### 3. Generalization

Models trained with process supervision generalize better:
- Learn *how* to solve problems, not just *what* the answer is
- Transfer to harder problems in the same domain

### 4. Reduced Reward Hacking

Harder to hack process rewards because each step is verified:
- Can't just guess the final answer
- Must follow valid reasoning steps

---

## ✅ Tricks & Insights

### Data Collection Tricks

1. **"Automate verification when possible"**:
```python
# Code: Use compiler/interpreter
reward = int(ast.parse(code) is not None)

# Math: Use symbolic solvers
from sympy import simplify, sympify
reward = int(simplify(step) == expected)
```
   - Cheaper than human annotation
   - Perfectly consistent

2. **"Focus human annotation on ambiguous steps"**:
   - Auto-verify obvious cases (syntax errors, simple arithmetic)
   - Use humans for subtle reasoning steps
   - Reduces annotation cost by 70-80%

3. **"Collect negative examples deliberately"**:
   - Sample from partially-trained model (makes realistic mistakes)
   - Include common error patterns
   - Don't just use random bad steps

### Training Tricks

4. **"Weight outcome reward higher than process**:
```python
# Typical weights
alpha_process = 0.2-0.4
beta_outcome = 0.6-0.8
```
   - Final answer correctness is what matters most
   - Process rewards are auxiliary

5. **"Use curriculum learning"**:
```python
# Start with problems where verification is easiest
# Gradually increase to harder problems
difficulty_schedule = [easy, medium, hard]
```
   - Easier to learn from clear signal
   - Transfer to harder problems

6. **"Ensemble process reward models"**:
```python
# Train 3-5 process RMs
process_reward = mean([prm1(step), prm2(step), prm3(step)])
```
   - Reduces false positives/negatives
   - More robust verification

7. **"Early stopping based on outcome accuracy"**:
   - Monitor final answer correctness on val set
   - Stop when accuracy plateaus
   - Prevents overfitting to process rewards

### Debugging Tricks

8. **"Validate process RM accuracy independently"**:
```python
# Test on held-out annotated steps
accuracy = evaluate_process_rm(val_data)
# Should be >70%
```

9. **"Check that process rewards correlate with outcomes"**:
```python
correlation(avg_process_reward, outcome_reward)
# Should be positive (0.3-0.7)
# Negative correlation = process RM is broken
```

10. **"Monitor step-level entropy"**:
    - If model always generates the same steps → mode collapse
    - Increase exploration (temperature, KL penalty)

---

## 🧠 Deep Intuitions

### Intuition 1: Process Supervision = Dense Reward Shaping

Reward shaping:
```
Shaped reward = original_reward + potential_function
```

Process rewards are a form of **learned reward shaping**:
- Original reward = outcome (0 or 1)
- Potential function = step-level quality scores

**Benefit**: Guides exploration without changing the optimal policy (if done correctly).

### Intuition 2: Verification is Easier than Generation

**Generation**: "Solve this math problem."
→ Requires deep understanding, creativity

**Verification**: "Is this step correct?"
→ Much easier, can be automated or learned with less data

**RLVR exploits this asymmetry**: Use cheap verification to guide expensive generation.

### Intuition 3: Process Rewards Enable Compositional Reasoning

Complex problems require:
1. Decompose into subproblems
2. Solve each subproblem
3. Combine solutions

**Process supervision naturally aligns with this**:
- Each step = solving a subproblem
- Step reward = subproblem correctness
- Final reward = combined solution correctness

**Implication**: RLVR is particularly powerful for complex, multi-step tasks.

### Intuition 4: The Process-Outcome Trade-off

```
High process weight → Model learns to "look right" (good steps) but might get wrong answer
High outcome weight → Model learns to get right answer but might use bad reasoning
```

**Optimal balance depends on domain**:
- **Math/Code**: High outcome weight (correctness is paramount)
- **Explanations**: High process weight (reasoning quality matters)

---

## ⚠️ Common Pitfalls

### Pitfall 1: Poorly Calibrated Process Rewards

**Symptom**: Model learns to maximize process rewards but gets wrong final answers.

**Cause**: Process RM gives high scores to "looks good" steps even if they're wrong.

**Fix**:
- Validate process RM accuracy
- Weight outcome reward higher
- Use ensemble process RMs

### Pitfall 2: Over-Specified Steps

**Symptom**: Model generates overly verbose, template-like solutions.

**Cause**: Process RM rewards long, detailed steps even when unnecessary.

**Fix**:
- Penalize verbosity
- Annotate for conciseness
- Add length normalization to process rewards

### Pitfall 3: Verification Lag

**Symptom**: Verification is so slow that training is impractical.

**Cause**: Expensive verification function (e.g., running many unit tests per step).

**Fix**:
- Cache verification results
- Use faster approximate verification
- Batch verify multiple steps at once

### Pitfall 4: Ignoring Outcome Rewards

**Symptom**: Model generates plausible-looking but wrong solutions.

**Cause**: Outcome reward weight too low.

**Fix**: Always weight outcome reward ≥ 0.5.

### Pitfall 5: No Negative Examples in Process RM

**Symptom**: Process RM gives high scores to everything.

**Cause**: Trained only on positive examples.

**Fix**: Include diverse negative examples (syntax errors, logical errors, etc.).

---

## 📊 Empirical Findings

1. **Process supervision improves sample efficiency 2-3×**:
   - Fewer samples needed to reach target accuracy
   - Especially dramatic for complex tasks

2. **Outcome weight = 0.7, process weight = 0.3 is robust**:
   - Works across math, code, reasoning tasks
   - Occasionally tune to 0.8/0.2 for high-stakes correctness

3. **Automatic verification >> learned process RM** when available:
   - Use compilers, test suites, symbolic solvers
   - Only use learned RM when automation impossible

4. **Process RMs benefit from scale** (like outcome RMs):
   - Larger process RM = better step verification
   - 7B parameter process RM >> 1B

5. **RLVR generalizes better to harder problems**:
   - Train on easy problems with process supervision
   - Test on hard problems → +10-20% accuracy vs. outcome-only

---

## Real-World Applications

### 1. Code Generation

**Verification**:
- Syntax check (AST parsing)
- Type checking
- Unit test pass rate

**Process rewards**:
```python
def verify_code_step(code_so_far, new_line):
    # Syntax
    try:
        ast.parse(code_so_far + new_line)
        syntax_reward = 1.0
    except:
        syntax_reward = 0.0

    # Style (PEP8)
    style_reward = check_pep8(new_line)

    return 0.5 * syntax_reward + 0.5 * style_reward
```

**Outcome reward**:
```python
def verify_code_outcome(code, test_cases):
    passed = sum(run_test(code, tc) for tc in test_cases)
    return passed / len(test_cases)
```

### 2. Mathematical Reasoning

**Verification**:
- Equation validity
- Algebraic correctness
- Final answer check

**Process rewards**:
```python
from sympy import sympify, simplify

def verify_math_step(equation_prev, equation_next):
    try:
        lhs_prev, rhs_prev = sympify(equation_prev.split('='))
        lhs_next, rhs_next = sympify(equation_next.split('='))

        # Check if transformation is valid
        if simplify(lhs_prev - rhs_prev) == simplify(lhs_next - rhs_next):
            return 1.0
        else:
            return 0.0
    except:
        return 0.0
```

**Outcome reward**:
```python
def verify_math_outcome(problem, final_answer):
    ground_truth = get_answer(problem)
    return 1.0 if final_answer == ground_truth else 0.0
```

### 3. Formal Theorem Proving

**Verification**: Proof checker (Lean, Coq, Isabelle)

**Process rewards**: Each proof step verified by proof assistant

**Outcome reward**: QED (proof completes)

**Example**:
```python
def verify_proof_step(theorem, proof_so_far, new_tactic):
    try:
        # Use Lean proof checker
        result = lean.check_tactic(theorem, proof_so_far, new_tactic)
        return 1.0 if result.valid else 0.0
    except:
        return 0.0
```

---

## Code Example

See [`code/rlvr_trainer.py`](../code/rlvr_trainer.py) for a complete implementation.

---

## Next Steps

You've now covered the major RL algorithms. For advanced techniques and combinations:

- **[Advanced Techniques](09_advanced_techniques.md)**: Constitutional AI, multi-objective optimization, self-improvement
- **[Tricks & Debugging](10_tricks_debugging.md)**: Common failure modes and how to fix them
