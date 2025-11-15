"""
Direct Preference Optimization (DPO) Trainer

Educational implementation of DPO algorithm.
Simpler than RLHF, no reward model needed!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List, Optional, Tuple
import wandb
from tqdm import tqdm
import copy


class DPODataset(Dataset):
    """
    Dataset for DPO training.

    Format: {"prompt": str, "chosen": str, "rejected": str}
    """

    def __init__(self, data: List[Dict], tokenizer, max_length: int = 512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        example = self.data[idx]

        # Tokenize prompt + chosen
        chosen_text = example["prompt"] + example["chosen"]
        chosen_encoded = self.tokenizer(
            chosen_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        # Tokenize prompt + rejected
        rejected_text = example["prompt"] + example["rejected"]
        rejected_encoded = self.tokenizer(
            rejected_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        # Labels for loss computation (mask prompt)
        prompt_len = len(self.tokenizer(example["prompt"], add_special_tokens=False)["input_ids"])

        chosen_labels = chosen_encoded["input_ids"].clone()
        chosen_labels[:, :prompt_len] = -100

        rejected_labels = rejected_encoded["input_ids"].clone()
        rejected_labels[:, :prompt_len] = -100

        return {
            "chosen_input_ids": chosen_encoded["input_ids"].squeeze(),
            "chosen_attention_mask": chosen_encoded["attention_mask"].squeeze(),
            "chosen_labels": chosen_labels.squeeze(),
            "rejected_input_ids": rejected_encoded["input_ids"].squeeze(),
            "rejected_attention_mask": rejected_encoded["attention_mask"].squeeze(),
            "rejected_labels": rejected_labels.squeeze()
        }


class DPOTrainer:
    """
    Trainer for Direct Preference Optimization.

    DPO directly optimizes preferences without a reward model!

    Key hyperparameter: beta (temperature)
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        beta: float = 0.1,  # DPO temperature (CRITICAL hyperparameter)
        learning_rate: float = 5e-7,  # Lower than SFT!
        batch_size: int = 4,
        max_grad_norm: float = 1.0,
        use_wandb: bool = False
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load policy model
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.to(self.device)

        # Reference model (frozen copy)
        self.reference_model = copy.deepcopy(self.model)
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False

        # Can quantize reference model to save memory
        # self.reference_model = self.reference_model.half()

        # DPO config
        self.beta = beta
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate
        )

        self.use_wandb = use_wandb
        if use_wandb:
            wandb.init(project="dpo-training", config={"beta": beta})

    def compute_log_probs(self, model, input_ids, attention_mask, labels):
        """
        Compute log probabilities of sequences.

        Returns:
            Sum of log probs for non-masked tokens
        """
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits  # [batch, seq_len, vocab]

        # Shift for autoregressive modeling
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        # Compute log probs
        log_probs = F.log_softmax(shift_logits, dim=-1)

        # Gather log probs of actual tokens
        token_log_probs = torch.gather(
            log_probs,
            dim=-1,
            index=shift_labels.unsqueeze(-1)
        ).squeeze(-1)

        # Mask out -100 labels
        mask = (shift_labels != -100).float()
        sequence_log_prob = (token_log_probs * mask).sum(dim=-1)

        return sequence_log_prob

    def dpo_loss(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        reference_chosen_logps: torch.Tensor,
        reference_rejected_logps: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict]:
        """
        DPO loss function.

        L = -E[log sigmoid(beta * (log(pi/pi_ref)(y_w) - log(pi/pi_ref)(y_l)))]

        Args:
            policy_chosen_logps: Log probs from policy for chosen
            policy_rejected_logps: Log probs from policy for rejected
            reference_chosen_logps: Log probs from reference for chosen
            reference_rejected_logps: Log probs from reference for rejected

        Returns:
            loss, metrics dict
        """
        # Compute log ratios
        policy_logratios = policy_chosen_logps - policy_rejected_logps
        reference_logratios = reference_chosen_logps - reference_rejected_logps

        # DPO loss: -log sigmoid(beta * (policy_logratios - reference_logratios))
        logits = self.beta * (policy_logratios - reference_logratios)
        loss = -F.logsigmoid(logits).mean()

        # Implicit rewards
        chosen_rewards = self.beta * (policy_chosen_logps - reference_chosen_logps)
        rejected_rewards = self.beta * (policy_rejected_logps - reference_rejected_logps)

        # Metrics
        metrics = {
            "rewards/chosen": chosen_rewards.mean().item(),
            "rewards/rejected": rejected_rewards.mean().item(),
            "rewards/margin": (chosen_rewards - rejected_rewards).mean().item(),
            "logps/chosen": policy_chosen_logps.mean().item(),
            "logps/rejected": policy_rejected_logps.mean().item(),
            "accuracy": (logits > 0).float().mean().item()  # Preference accuracy
        }

        return loss, metrics

    def train(
        self,
        train_data: List[Dict],
        num_epochs: int = 1,
        val_data: Optional[List[Dict]] = None,
        save_path: Optional[str] = None
    ):
        """
        Train with DPO.

        Args:
            train_data: List of {"prompt": str, "chosen": str, "rejected": str}
            num_epochs: Number of epochs (1-2 usually sufficient)
            val_data: Optional validation data
            save_path: Path to save best model
        """
        # Create dataset and dataloader
        train_dataset = DPODataset(train_data, self.tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        global_step = 0
        best_val_margin = -float('inf')

        for epoch in range(num_epochs):
            epoch_loss = 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

            for batch in pbar:
                # Move to device
                chosen_input_ids = batch["chosen_input_ids"].to(self.device)
                chosen_attention_mask = batch["chosen_attention_mask"].to(self.device)
                chosen_labels = batch["chosen_labels"].to(self.device)

                rejected_input_ids = batch["rejected_input_ids"].to(self.device)
                rejected_attention_mask = batch["rejected_attention_mask"].to(self.device)
                rejected_labels = batch["rejected_labels"].to(self.device)

                # Compute policy log probs
                policy_chosen_logps = self.compute_log_probs(
                    self.model, chosen_input_ids, chosen_attention_mask, chosen_labels
                )
                policy_rejected_logps = self.compute_log_probs(
                    self.model, rejected_input_ids, rejected_attention_mask, rejected_labels
                )

                # Compute reference log probs (no grad)
                with torch.no_grad():
                    reference_chosen_logps = self.compute_log_probs(
                        self.reference_model, chosen_input_ids, chosen_attention_mask, chosen_labels
                    )
                    reference_rejected_logps = self.compute_log_probs(
                        self.reference_model, rejected_input_ids, rejected_attention_mask, rejected_labels
                    )

                # DPO loss
                loss, metrics = self.dpo_loss(
                    policy_chosen_logps,
                    policy_rejected_logps,
                    reference_chosen_logps,
                    reference_rejected_logps
                )

                # Backward pass
                loss.backward()

                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                self.optimizer.step()
                self.optimizer.zero_grad()

                epoch_loss += loss.item()
                global_step += 1

                # Logging
                if self.use_wandb and global_step % 10 == 0:
                    log_dict = {"train/loss": loss.item()}
                    log_dict.update({f"train/{k}": v for k, v in metrics.items()})
                    wandb.log(log_dict, step=global_step)

                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "margin": f"{metrics['rewards/margin']:.4f}",
                    "acc": f"{metrics['accuracy']:.2f}"
                })

            print(f"Epoch {epoch+1} - Loss: {epoch_loss / len(train_loader):.4f}")

            # Validation
            if val_data is not None:
                val_metrics = self.evaluate(val_data)
                print(f"Epoch {epoch+1} - Val Margin: {val_metrics['rewards/margin']:.4f}")

                if self.use_wandb:
                    log_dict = {f"val/{k}": v for k, v in val_metrics.items()}
                    wandb.log(log_dict, step=global_step)

                # Save best model
                if val_metrics['rewards/margin'] > best_val_margin and save_path is not None:
                    best_val_margin = val_metrics['rewards/margin']
                    self.save_model(save_path)
                    print(f"Saved best model to {save_path}")

    def evaluate(self, val_data: List[Dict]) -> Dict:
        """
        Evaluate on validation data.

        Returns:
            Dictionary of metrics
        """
        val_dataset = DPODataset(val_data, self.tokenizer)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        self.model.eval()
        all_metrics = []

        with torch.no_grad():
            for batch in val_loader:
                chosen_input_ids = batch["chosen_input_ids"].to(self.device)
                chosen_attention_mask = batch["chosen_attention_mask"].to(self.device)
                chosen_labels = batch["chosen_labels"].to(self.device)

                rejected_input_ids = batch["rejected_input_ids"].to(self.device)
                rejected_attention_mask = batch["rejected_attention_mask"].to(self.device)
                rejected_labels = batch["rejected_labels"].to(self.device)

                policy_chosen_logps = self.compute_log_probs(
                    self.model, chosen_input_ids, chosen_attention_mask, chosen_labels
                )
                policy_rejected_logps = self.compute_log_probs(
                    self.model, rejected_input_ids, rejected_attention_mask, rejected_labels
                )

                reference_chosen_logps = self.compute_log_probs(
                    self.reference_model, chosen_input_ids, chosen_attention_mask, chosen_labels
                )
                reference_rejected_logps = self.compute_log_probs(
                    self.reference_model, rejected_input_ids, rejected_attention_mask, rejected_labels
                )

                _, metrics = self.dpo_loss(
                    policy_chosen_logps,
                    policy_rejected_logps,
                    reference_chosen_logps,
                    reference_rejected_logps
                )

                all_metrics.append(metrics)

        # Average metrics
        avg_metrics = {
            k: sum(m[k] for m in all_metrics) / len(all_metrics)
            for k in all_metrics[0].keys()
        }

        self.model.train()
        return avg_metrics

    def save_model(self, path: str):
        """Save model and tokenizer."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def generate(self, prompt: str, max_length: int = 100, **kwargs) -> str:
        """Generate text from prompt."""
        self.model.eval()

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_length=max_length, **kwargs)

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


if __name__ == "__main__":
    # Example usage
    train_data = [
        {
            "prompt": "Explain quantum computing: ",
            "chosen": "Quantum computing uses quantum mechanics principles like superposition and entanglement to perform calculations.",
            "rejected": "Quantum computing is just faster computers."
        },
        # Add more examples...
    ]

    trainer = DPOTrainer(
        model_name="gpt2",
        beta=0.1,
        learning_rate=5e-7,
        batch_size=2
    )

    trainer.train(train_data, num_epochs=1)

    # Test generation
    response = trainer.generate("Explain quantum computing: ")
    print(response)
