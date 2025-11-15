"""
Supervised Fine-Tuning (SFT) Trainer

Educational implementation demonstrating SFT for LLMs.
Based on best practices from the guide.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from typing import Dict, List, Optional
import wandb
from tqdm import tqdm


class SFTDataset(Dataset):
    """
    Dataset for supervised fine-tuning.

    Format: {"prompt": str, "completion": str}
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
        completion = example["completion"]

        # Combine prompt and completion
        full_text = prompt + completion

        # Tokenize
        encoded = self.tokenizer(
            full_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        # Create labels (mask prompt tokens)
        prompt_length = len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        labels = encoded["input_ids"].clone()
        labels[:, :prompt_length] = -100  # Don't compute loss on prompt

        return {
            "input_ids": encoded["input_ids"].squeeze(),
            "attention_mask": encoded["attention_mask"].squeeze(),
            "labels": labels.squeeze()
        }


class SFTTrainer:
    """
    Trainer for supervised fine-tuning.

    Implements tricks from the guide:
    - Gradient clipping
    - Warmup
    - Logging
    - Checkpointing
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        learning_rate: float = 1e-5,
        batch_size: int = 8,
        gradient_accumulation_steps: int = 4,
        max_grad_norm: float = 1.0,
        warmup_steps: int = 100,
        weight_decay: float = 0.01,
        use_wandb: bool = False
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load model and tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.to(self.device)

        # Training config
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.warmup_steps = warmup_steps

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.use_wandb = use_wandb
        if use_wandb:
            wandb.init(project="sft-training")

    def train(
        self,
        train_data: List[Dict],
        num_epochs: int = 3,
        val_data: Optional[List[Dict]] = None,
        save_path: Optional[str] = None
    ):
        """
        Train the model on SFT data.

        Args:
            train_data: List of {"prompt": str, "completion": str}
            num_epochs: Number of training epochs
            val_data: Optional validation data
            save_path: Path to save best model
        """
        # Create dataset and dataloader
        train_dataset = SFTDataset(train_data, self.tokenizer)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )

        # Calculate total steps
        total_steps = len(train_loader) * num_epochs // self.gradient_accumulation_steps

        # Learning rate scheduler
        scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=total_steps
        )

        self.model.train()
        global_step = 0
        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            epoch_loss = 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

            for step, batch in enumerate(pbar):
                # Move to device
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss / self.gradient_accumulation_steps
                loss.backward()

                epoch_loss += loss.item()

                # Update weights
                if (step + 1) % self.gradient_accumulation_steps == 0:
                    # Clip gradients
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.max_grad_norm
                    )

                    self.optimizer.step()
                    scheduler.step()
                    self.optimizer.zero_grad()

                    global_step += 1

                    # Logging
                    if self.use_wandb and global_step % 10 == 0:
                        wandb.log({
                            "train/loss": loss.item() * self.gradient_accumulation_steps,
                            "train/learning_rate": scheduler.get_last_lr()[0],
                            "train/epoch": epoch
                        }, step=global_step)

                pbar.set_postfix({"loss": loss.item() * self.gradient_accumulation_steps})

            # Validation
            if val_data is not None:
                val_loss = self.evaluate(val_data)
                print(f"Epoch {epoch+1} - Validation Loss: {val_loss:.4f}")

                if self.use_wandb:
                    wandb.log({"val/loss": val_loss}, step=global_step)

                # Save best model
                if val_loss < best_val_loss and save_path is not None:
                    best_val_loss = val_loss
                    self.save_model(save_path)
                    print(f"Saved best model to {save_path}")

            print(f"Epoch {epoch+1} - Training Loss: {epoch_loss / len(train_loader):.4f}")

    def evaluate(self, val_data: List[Dict]) -> float:
        """
        Evaluate on validation data.

        Returns:
            Average validation loss
        """
        val_dataset = SFTDataset(val_data, self.tokenizer)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                total_loss += outputs.loss.item()

        self.model.train()
        return total_loss / len(val_loader)

    def save_model(self, path: str):
        """Save model and tokenizer."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def generate(self, prompt: str, max_length: int = 100, **kwargs) -> str:
        """Generate text from prompt."""
        self.model.eval()

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                **kwargs
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


if __name__ == "__main__":
    # Example usage
    train_data = [
        {"prompt": "Explain quantum computing: ", "completion": "Quantum computing uses quantum mechanics principles like superposition and entanglement."},
        {"prompt": "What is machine learning? ", "completion": "Machine learning is a field of AI that enables computers to learn from data."},
        # Add more examples...
    ]

    trainer = SFTTrainer(
        model_name="gpt2",
        learning_rate=5e-5,
        batch_size=4,
        gradient_accumulation_steps=2
    )

    trainer.train(train_data, num_epochs=3)

    # Test generation
    response = trainer.generate("Explain quantum computing: ")
    print(response)
