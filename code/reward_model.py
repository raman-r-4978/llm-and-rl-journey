"""
Reward Model Training

Educational implementation of reward model training
using the Bradley-Terry framework.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from typing import Dict, List, Optional
import wandb
from tqdm import tqdm


class RewardModel(nn.Module):
    """
    Reward model with scalar head.

    Takes (prompt, response) and outputs a scalar reward.
    """

    def __init__(self, base_model_name: str = "gpt2", dropout: float = 0.1):
        super().__init__()

        # Base model (frozen or fine-tuned)
        self.base_model = AutoModel.from_pretrained(base_model_name)
        self.hidden_size = self.base_model.config.hidden_size

        # Reward head with dropout for regularization
        self.reward_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, 1)
        )

        # Initialize reward head with small weights
        for layer in self.reward_head:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.01)
                nn.init.zeros_(layer.bias)

    def forward(self, input_ids, attention_mask):
        """
        Forward pass.

        Args:
            input_ids: Tokenized input [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]

        Returns:
            Scalar reward [batch, 1]
        """
        # Get hidden states from base model
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )

        # Get last token's hidden state (has seen full sequence)
        hidden_states = outputs.hidden_states[-1]  # [batch, seq_len, hidden]
        last_hidden = hidden_states[:, -1, :]  # [batch, hidden]

        # Compute reward
        reward = self.reward_head(last_hidden)  # [batch, 1]

        return reward


class PreferenceDataset(Dataset):
    """
    Dataset for pairwise preferences.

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
        prompt = example["prompt"]
        chosen = example["chosen"]
        rejected = example["rejected"]

        # Tokenize chosen
        chosen_text = prompt + chosen
        chosen_encoded = self.tokenizer(
            chosen_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        # Tokenize rejected
        rejected_text = prompt + rejected
        rejected_encoded = self.tokenizer(
            rejected_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "chosen_input_ids": chosen_encoded["input_ids"].squeeze(),
            "chosen_attention_mask": chosen_encoded["attention_mask"].squeeze(),
            "rejected_input_ids": rejected_encoded["input_ids"].squeeze(),
            "rejected_attention_mask": rejected_encoded["attention_mask"].squeeze()
        }


class RewardModelTrainer:
    """
    Trainer for reward models using Bradley-Terry loss.

    Implements best practices:
    - Reward normalization
    - Regularization
    - Early stopping
    """

    def __init__(
        self,
        base_model_name: str = "gpt2",
        learning_rate: float = 1e-5,
        batch_size: int = 16,
        max_grad_norm: float = 1.0,
        weight_decay: float = 0.01,
        reward_reg_coef: float = 0.01,  # L2 regularization on rewards
        use_wandb: bool = False
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load model and tokenizer
        self.model = RewardModel(base_model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.to(self.device)

        # Training config
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.reward_reg_coef = reward_reg_coef

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.use_wandb = use_wandb
        if use_wandb:
            wandb.init(project="reward-model-training")

    def bradley_terry_loss(self, chosen_rewards, rejected_rewards):
        """
        Bradley-Terry loss: P(chosen > rejected) = sigmoid(r_chosen - r_rejected)

        Args:
            chosen_rewards: Rewards for chosen responses
            rejected_rewards: Rewards for rejected responses

        Returns:
            Loss value
        """
        # Log-sigmoid for numerical stability
        loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()

        # Regularization: penalize large rewards
        reward_reg = self.reward_reg_coef * (chosen_rewards ** 2 + rejected_rewards ** 2).mean()

        return loss + reward_reg

    def train(
        self,
        train_data: List[Dict],
        num_epochs: int = 1,  # Usually 1 epoch is enough!
        val_data: Optional[List[Dict]] = None,
        save_path: Optional[str] = None
    ):
        """
        Train the reward model.

        Args:
            train_data: List of {"prompt": str, "chosen": str, "rejected": str}
            num_epochs: Number of epochs (usually 1)
            val_data: Optional validation data
            save_path: Path to save best model
        """
        # Create dataset and dataloader
        train_dataset = PreferenceDataset(train_data, self.tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        global_step = 0
        best_val_acc = 0.0

        for epoch in range(num_epochs):
            epoch_loss = 0
            correct = 0
            total = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

            for batch in pbar:
                # Move to device
                chosen_input_ids = batch["chosen_input_ids"].to(self.device)
                chosen_attention_mask = batch["chosen_attention_mask"].to(self.device)
                rejected_input_ids = batch["rejected_input_ids"].to(self.device)
                rejected_attention_mask = batch["rejected_attention_mask"].to(self.device)

                # Forward pass
                chosen_rewards = self.model(chosen_input_ids, chosen_attention_mask)
                rejected_rewards = self.model(rejected_input_ids, rejected_attention_mask)

                # Bradley-Terry loss
                loss = self.bradley_terry_loss(chosen_rewards, rejected_rewards)

                # Backward pass
                loss.backward()

                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                self.optimizer.step()
                self.optimizer.zero_grad()

                # Metrics
                epoch_loss += loss.item()
                correct += (chosen_rewards > rejected_rewards).sum().item()
                total += len(chosen_rewards)

                global_step += 1

                # Logging
                if self.use_wandb and global_step % 10 == 0:
                    wandb.log({
                        "train/loss": loss.item(),
                        "train/accuracy": correct / total if total > 0 else 0,
                        "train/reward_margin": (chosen_rewards - rejected_rewards).mean().item()
                    }, step=global_step)

                pbar.set_postfix({
                    "loss": loss.item(),
                    "acc": f"{100 * correct / total:.1f}%" if total > 0 else "0%"
                })

            train_acc = correct / total if total > 0 else 0
            print(f"Epoch {epoch+1} - Loss: {epoch_loss / len(train_loader):.4f}, Accuracy: {100 * train_acc:.2f}%")

            # Validation
            if val_data is not None:
                val_acc, val_loss = self.evaluate(val_data)
                print(f"Epoch {epoch+1} - Val Loss: {val_loss:.4f}, Val Accuracy: {100 * val_acc:.2f}%")

                if self.use_wandb:
                    wandb.log({"val/loss": val_loss, "val/accuracy": val_acc}, step=global_step)

                # Save best model
                if val_acc > best_val_acc and save_path is not None:
                    best_val_acc = val_acc
                    self.save_model(save_path)
                    print(f"Saved best model to {save_path}")

    def evaluate(self, val_data: List[Dict]):
        """
        Evaluate on validation data.

        Returns:
            (accuracy, loss)
        """
        val_dataset = PreferenceDataset(val_data, self.tokenizer)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in val_loader:
                chosen_input_ids = batch["chosen_input_ids"].to(self.device)
                chosen_attention_mask = batch["chosen_attention_mask"].to(self.device)
                rejected_input_ids = batch["rejected_input_ids"].to(self.device)
                rejected_attention_mask = batch["rejected_attention_mask"].to(self.device)

                chosen_rewards = self.model(chosen_input_ids, chosen_attention_mask)
                rejected_rewards = self.model(rejected_input_ids, rejected_attention_mask)

                loss = self.bradley_terry_loss(chosen_rewards, rejected_rewards)
                total_loss += loss.item()

                correct += (chosen_rewards > rejected_rewards).sum().item()
                total += len(chosen_rewards)

        self.model.train()
        return correct / total if total > 0 else 0, total_loss / len(val_loader)

    def predict_reward(self, prompt: str, response: str) -> float:
        """
        Predict reward for a (prompt, response) pair.

        Args:
            prompt: Input prompt
            response: Generated response

        Returns:
            Scalar reward
        """
        self.model.eval()

        text = prompt + response
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)

        with torch.no_grad():
            reward = self.model(inputs["input_ids"], inputs["attention_mask"])

        return reward.item()

    def save_model(self, path: str):
        """Save reward model."""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "tokenizer": self.tokenizer
        }, path)


if __name__ == "__main__":
    # Example usage
    train_data = [
        {
            "prompt": "Explain quantum computing: ",
            "chosen": "Quantum computing uses quantum mechanics principles like superposition.",
            "rejected": "Quantum computing is computers."
        },
        # Add more examples...
    ]

    trainer = RewardModelTrainer(
        base_model_name="gpt2",
        learning_rate=1e-5,
        batch_size=8
    )

    trainer.train(train_data, num_epochs=1)

    # Test reward prediction
    reward = trainer.predict_reward(
        "Explain quantum computing: ",
        "Quantum computing uses quantum mechanics principles."
    )
    print(f"Reward: {reward}")
