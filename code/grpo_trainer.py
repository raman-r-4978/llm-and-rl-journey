"""
Group Relative Policy Optimization (GRPO) Trainer

Simplified educational implementation of GRPO.
Uses group-based advantages instead of a value function.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Callable, Optional
import numpy as np
from tqdm import tqdm
import copy


class GRPOTrainer:
    """
    GRPO trainer - combines benefits of PPO and DPO.

    Key idea: Use group of sampled responses as baseline (no value function!)
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        reward_fn: Optional[Callable] = None,
        group_size: int = 8,  # K responses per prompt
        beta: float = 0.01,  # KL penalty coefficient
        learning_rate: float = 1e-6,
        max_grad_norm: float = 1.0
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Policy model
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.to(self.device)

        # Reference model (frozen)
        self.reference_model = copy.deepcopy(self.model)
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False

        # Config
        self.reward_fn = reward_fn or self.dummy_reward_fn
        self.group_size = group_size
        self.beta = beta
        self.max_grad_norm = max_grad_norm

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate
        )

    def dummy_reward_fn(self, prompt: str, response: str) -> float:
        """Dummy reward function for demonstration."""
        # Prefer longer responses (just for demo)
        return len(response.split()) / 10.0

    def generate_with_logprobs(self, prompt: str, max_length: int = 100):
        """
        Generate response and compute log probabilities.

        Returns:
            response (str), log_prob (float)
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                do_sample=True,
                temperature=1.0,
                return_dict_in_generate=True,
                output_scores=True
            )

        # Decode response
        response = self.tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
        response = response[len(prompt):]  # Remove prompt

        # Compute log probability
        # Simplification: Use scores from generation
        logits = torch.stack(outputs.scores, dim=1)  # [1, seq_len, vocab]
        probs = F.softmax(logits, dim=-1)

        # Get probabilities of generated tokens
        generated_ids = outputs.sequences[0][len(inputs.input_ids[0]):]
        log_prob = 0.0
        for i, token_id in enumerate(generated_ids):
            if i < len(probs[0]):
                log_prob += torch.log(probs[0, i, token_id] + 1e-10).item()

        return response, log_prob

    def compute_kl(self, prompt: str, response: str) -> float:
        """
        Compute KL divergence between policy and reference.

        Simplified: Just compute log prob ratio.
        """
        text = prompt + response
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True).to(self.device)

        with torch.no_grad():
            # Policy log probs
            policy_outputs = self.model(**inputs)
            policy_logits = policy_outputs.logits

            # Reference log probs
            ref_outputs = self.reference_model(**inputs)
            ref_logits = ref_outputs.logits

            # Compute KL (approximate)
            kl = F.kl_div(
                F.log_softmax(policy_logits, dim=-1),
                F.softmax(ref_logits, dim=-1),
                reduction='batchmean'
            )

        return kl.item()

    def training_step(self, prompts: List[str]) -> Dict:
        """
        Single GRPO training step.

        For each prompt:
        1. Sample K responses
        2. Compute rewards
        3. Use group mean as baseline
        4. Update policy
        """
        all_responses = []
        all_log_probs = []
        all_rewards = []
        all_kls = []

        # 1. Sample K responses per prompt
        self.model.eval()
        for prompt in prompts:
            responses = []
            log_probs = []
            rewards = []
            kls = []

            for _ in range(self.group_size):
                # Generate response
                response, log_prob = self.generate_with_logprobs(prompt)

                # Compute reward
                reward = self.reward_fn(prompt, response)

                # Compute KL
                kl = self.compute_kl(prompt, response)

                responses.append(response)
                log_probs.append(log_prob)
                rewards.append(reward)
                kls.append(kl)

            all_responses.append(responses)
            all_log_probs.append(log_probs)
            all_rewards.append(rewards)
            all_kls.append(kls)

        # 2. Compute group-relative advantages
        all_advantages = []
        for group_rewards in all_rewards:
            # Group mean as baseline
            baseline = np.mean(group_rewards)

            # Advantages
            advantages = [r - baseline for r in group_rewards]
            all_advantages.append(advantages)

        # 3. Normalize advantages (across all groups)
        flat_advantages = [a for group in all_advantages for a in group]
        if len(flat_advantages) > 1:
            mean_adv = np.mean(flat_advantages)
            std_adv = np.std(flat_advantages) + 1e-8
            normalized_advantages = [
                [(a - mean_adv) / std_adv for a in group]
                for group in all_advantages
            ]
        else:
            normalized_advantages = all_advantages

        # 4. Policy gradient update
        self.model.train()
        total_loss = 0
        num_samples = 0

        for i, prompt in enumerate(prompts):
            for j in range(self.group_size):
                response = all_responses[i][j]
                advantage = normalized_advantages[i][j]

                # Recompute log prob (for gradient)
                text = prompt + response
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True
                ).to(self.device)

                outputs = self.model(**inputs, labels=inputs["input_ids"])

                # Log probability (negative loss)
                log_prob = -outputs.loss

                # KL penalty
                kl_penalty = self.beta * all_kls[i][j]

                # GRPO loss: -log_prob * advantage + KL_penalty
                loss = -(log_prob * advantage - kl_penalty)

                loss.backward()
                total_loss += loss.item()
                num_samples += 1

        # Gradient step
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.optimizer.zero_grad()

        # Metrics
        metrics = {
            "loss": total_loss / num_samples,
            "mean_reward": np.mean([r for group in all_rewards for r in group]),
            "mean_kl": np.mean([kl for group in all_kls for kl in group]),
            "mean_advantage": np.mean(flat_advantages)
        }

        return metrics

    def train(self, prompts: List[str], num_steps: int = 100, batch_size: int = 4):
        """
        Train with GRPO.

        Args:
            prompts: List of prompts to train on
            num_steps: Number of training steps
            batch_size: Number of prompts per step
        """
        for step in tqdm(range(num_steps), desc="GRPO Training"):
            # Sample batch of prompts
            batch_prompts = np.random.choice(prompts, size=batch_size, replace=False).tolist()

            # Training step
            metrics = self.training_step(batch_prompts)

            # Logging
            if step % 10 == 0:
                print(f"Step {step}: Loss={metrics['loss']:.4f}, "
                      f"Reward={metrics['mean_reward']:.4f}, "
                      f"KL={metrics['mean_kl']:.4f}")

    def generate(self, prompt: str, max_length: int = 100) -> str:
        """Generate response."""
        self.model.eval()

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                do_sample=True,
                temperature=0.9
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


if __name__ == "__main__":
    # Example usage

    # Custom reward function
    def quality_reward(prompt: str, response: str) -> float:
        """
        Example: Reward longer, informative responses.
        In practice, use a trained reward model.
        """
        # Simple heuristic
        score = 0.0

        # Prefer longer responses (up to a point)
        length = len(response.split())
        if 20 <= length <= 100:
            score += 1.0
        elif length > 100:
            score += 0.5  # Penalize too long

        # Prefer responses with certain keywords (domain-specific)
        good_keywords = ["quantum", "superposition", "entanglement"]
        score += sum(0.2 for word in good_keywords if word in response.lower())

        return score

    trainer = GRPOTrainer(
        model_name="gpt2",
        reward_fn=quality_reward,
        group_size=4,  # Small for demo
        beta=0.01,
        learning_rate=1e-6
    )

    # Training prompts
    prompts = [
        "Explain quantum computing: ",
        "What is machine learning? ",
        "How does DNA work? "
    ]

    # Train
    trainer.train(prompts, num_steps=20, batch_size=2)

    # Test generation
    response = trainer.generate("Explain quantum computing: ")
    print(f"\nGenerated: {response}")
