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
from src.models.backbone import LLM
from src.utils.config import load_config

class LegalBenchEvaluator:
    def __init__(self, config_path: str = "configs/default.yaml"):
        self.cfg = load_config(config_path)
        self.data_dir = Path(self.cfg["legalbench"]["data_dir"])
        self.tasks = self.cfg["legalbench"]["tasks"]
        self.metrics = self.cfg["legalbench"]["eval_metrics"]
        self.model = LLM(self.cfg)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_prompt(self, task_name: str) -> str:
        """Load the prompt template for a task."""
        if task_name == "abercrombie":
            return 'What is the type of the mark "{text}"? Options: generic, descriptive, suggestive, arbitrary, fanciful. Answer:'
        task_dir = self.data_dir / task_name
        prompt_file = task_dir / "application_prompt.txt"
        if prompt_file.exists():
            with open(prompt_file, "r") as f:
                return f.read().strip()
        # Fallback
        return "{text}\n\nAnswer:"

    def load_task(self, task_name: str) -> List[Dict[str, Any]]:
        """Load a LegalBench task from local TSV files (using train as proxy for test)."""
        task_dir = self.data_dir / task_name
        if not task_dir.exists():
            print(f"Task {task_name} not found in {self.data_dir}")
            return []

        train_file = task_dir / "train.tsv"
        if not train_file.exists():
            print(f"Train file not found for {task_name}")
            return []

        import pandas as pd
        df = pd.read_csv(train_file, sep='\t')
        # Rename columns if needed, assuming 'text' and 'answer'
        if 'text' not in df.columns or 'answer' not in df.columns:
            print(f"Unexpected columns in {train_file}: {df.columns.tolist()}")
            return []
        return df.to_dict('records')

    def evaluate_task(self, task_name: str) -> Dict[str, float]:
        """Evaluate the model on a single task."""
        print(f"Evaluating task: {task_name}")
        dataset = self.load_task(task_name)
        if not dataset:
            return {}

        print(f"Loaded {len(dataset)} examples")
        prompt_template = self.load_prompt(task_name)
        predictions = []
        labels = []
        for i, example in enumerate(dataset):
            print(f"Processing example {i+1}/{len(dataset)}")
            question = example["text"]
            choices = example.get("choices", [])
            answer = example["answer"]

            if choices:  # Multiple choice
                options = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
                prompt = f"{question}\n\n{options}\n\nAnswer:"
                print(f"Prompt: {prompt}")
                response = self.model.generate(prompt, max_new_tokens=10)
                print(f"Response: {response}")
                pred = self._extract_choice(response, len(choices))
                predictions.append(pred)
                labels.append(chr(65 + answer))  # Assuming answer is index
            else:
                # Use the prompt template
                prompt = prompt_template.replace("{{text}}", question)
                print(f"Prompt: {prompt[:200]}...")  # Truncate for print
                response = self.model.generate(prompt, max_new_tokens=50)
                print(f"Response: {response[:100]}...")  # Truncate
                pred = response.strip().lower()
                # Extract the answer, assuming it starts after "A: "
                if "A:" in response:
                    pred = response.split("A:")[-1].strip().lower()
                elif "a:" in response:
                    pred = response.split("a:")[-1].strip().lower()
                else:
                    pred = pred
                labels.append(str(answer).lower())
                predictions.append(pred)

        print(f"Labels: {labels}")
        print(f"Predictions: {predictions}")
        scores = {}
        if "accuracy" in self.metrics:
            scores["accuracy"] = accuracy_score(labels, predictions)
        if "f1" in self.metrics:
            scores["f1"] = f1_score(labels, predictions, average='macro')
        print(f"Scores: {scores}")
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
        before_f1 = [before_results[t].get("f1", 0) for t in tasks]
        after_f1 = [after_results[t].get("f1", 0) for t in tasks]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        x = range(len(tasks))
        ax1.bar(x, before_acc, width=0.4, label='Before Finetuning', align='center')
        ax1.bar([i + 0.4 for i in x], after_acc, width=0.4, label='After Finetuning', align='center')
        ax1.set_xlabel('LegalBench Tasks')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Accuracy Comparison')
        ax1.set_xticks([i + 0.2 for i in x])
        ax1.set_xticklabels(tasks, rotation=45, ha='right')
        ax1.legend()

        ax2.bar(x, before_f1, width=0.4, label='Before Finetuning', align='center')
        ax2.bar([i + 0.4 for i in x], after_f1, width=0.4, label='After Finetuning', align='center')
        ax2.set_xlabel('LegalBench Tasks')
        ax2.set_ylabel('F1 Score')
        ax2.set_title('F1 Score Comparison')
        ax2.set_xticks([i + 0.2 for i in x])
        ax2.set_xticklabels(tasks, rotation=45, ha='right')
        ax2.legend()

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