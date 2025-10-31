from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Dict, List, Any
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, f1_score
from transformers import TrainingArguments, Trainer
from src.models.backbone import LLMBackbone
from src.utils.config import load_config

class LegalBenchEvaluator:
    def __init__(self, config_path: str = "configs/default.yaml"):
        self.cfg = load_config(config_path)
        self.data_dir = Path(self.cfg["legalbench"]["data_dir"])
        self.tasks = self.cfg["legalbench"]["tasks"]
        self.metrics = self.cfg["legalbench"]["eval_metrics"]
        self.model = LLMBackbone(self.cfg)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_task(self, task_name: str) -> Dict[str, Any]:
        """Load a LegalBench task from Hugging Face."""
        try:
            dataset = load_dataset("hazyresearch/legalbench", task_name, split="test")
            return dataset
        except Exception as e:
            print(f"Failed to load {task_name}: {e}")
            return {}

    def evaluate_task(self, task_name: str) -> Dict[str, float]:
        """Evaluate the model on a single task."""
        dataset = self.load_task(task_name)
        if not dataset:
            return {}

        predictions = []
        labels = []
        for example in dataset:
            question = example["text"]
            choices = example.get("choices", [])
            answer = example["answer"]

            if choices:  # Multiple choice
                options = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
                prompt = f"{question}\n\n{options}\n\nAnswer:"
                response = self.model.generate(prompt, max_new_tokens=10)
                pred = self._extract_choice(response, len(choices))
                predictions.append(pred)
                labels.append(chr(65 + answer))  # Assuming answer is index
            else:
                prompt = f"{question}\n\nAnswer:"
                response = self.model.generate(prompt, max_new_tokens=50)
                pred = response.strip().lower()
                labels.append(str(answer).lower())
                predictions.append(pred)

        scores = {}
        if "accuracy" in self.metrics:
            scores["accuracy"] = accuracy_score(labels, predictions)
        if "f1" in self.metrics:
            scores["f1"] = f1_score(labels, predictions, average='macro')
        return scores

    def _extract_choice(self, text: str, num_choices: int) -> str:
        text = text.strip().upper()
        for i in range(num_choices):
            if chr(65 + i) in text[:10]:
                return chr(65 + i)
        return "A"

    def evaluate_all(self) -> Dict[str, Dict[str, float]]:
        """Evaluate on all configured tasks."""
        results = {}
        for task in self.tasks:
            print(f"Evaluating {task}...")
            results[task] = self.evaluate_task(task)
        return results

    def plot_comparison(self, before_results: Dict[str, Dict[str, float]], after_results: Dict[str, Dict[str, float]], output_dir: str = "runs"):
        """Plot comparison of results before and after finetuning."""
        tasks = list(before_results.keys())
        before_acc = [before_results[t].get("accuracy", 0) for t in tasks]
        after_acc = [after_results[t].get("accuracy", 0) for t in tasks]

        x = range(len(tasks))
        plt.figure(figsize=(12, 6))
        plt.bar(x, before_acc, width=0.4, label='Before Finetuning', align='center')
        plt.bar([i + 0.4 for i in x], after_acc, width=0.4, label='After Finetuning', align='center')
        plt.xlabel('LegalBench Tasks')
        plt.ylabel('Accuracy')
        plt.title('LegalBench Evaluation Comparison')
        plt.xticks([i + 0.2 for i in x], tasks, rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(f"{output_dir}/legalbench_comparison.png")
        print(f"Plot saved to {output_dir}/legalbench_comparison.png")

    def fine_tune(self, task_name: str, output_dir: str = "models/fine_tuned"):
        """Fine-tune the model on a task using PEFT."""
        dataset = self.load_task(task_name)
        if not dataset or 'train' not in dataset:
            print(f"No train split for {task_name}")
            return

        # Prepare model for PEFT
        self.model.model = prepare_model_for_kbit_training(self.model.model)
        lora_config = LoraConfig(
            r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
        )
        self.model.model = get_peft_model(self.model.model, lora_config)

        # Prepare dataset for training
        def tokenize_function(examples):
            prompts = [f"Question: {text}\nAnswer: {answer}" for text, answer in zip(examples['text'], examples['answer'])]
            return self.model.tokenizer(prompts, truncation=True, padding=True, max_length=512)

        train_dataset = dataset['train'].map(tokenize_function, batched=True)

        training_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_train_epochs=1,
            learning_rate=2e-4,
            save_steps=100,
            logging_steps=10,
        )

        trainer = Trainer(
            model=self.model.model,
            args=training_args,
            train_dataset=train_dataset,
        )
        trainer.train()
        self.model.model.save_pretrained(output_dir)