from __future__ import annotations
from typing import Optional, Dict, Any
import os

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
import contextlib
import io

class LLM:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        backend = cfg["model"].get("backend", "transformers")
        if backend == "transformers":
            self._init_transformers()
        elif backend == "llama_cpp":
            self._init_llama_cpp()
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def _init_transformers(self):
        m = self.cfg["model"]
        model_name = m.get("model_name") or m.get("model_path")
        if not model_name:
            raise ValueError("model_name or model_path must be set")

        # Quantization config for low VRAM setups
        quant = None
        if m.get("load_in_4bit", False):
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        # Prefer fast tokenizer; silence noisy import prints from dependencies
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                use_fast=True,
                trust_remote_code=False,
            )
        kwargs = {
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "trust_remote_code": False,
        }
        if quant:
            kwargs["quantization_config"] = quant
            torch_dtype = None
        else:
            torch_dtype = torch.bfloat16

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch_dtype,
                **kwargs,
            )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _init_llama_cpp(self):
        # CPU-friendly fallback if GPUs are limited (expects GGUF)
        try:
            from llama_cpp import Llama  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "llama_cpp backend selected but 'llama-cpp-python' is not installed or failed to import."
            ) from e
        m = self.cfg["model"]
        model_path = m.get("model_path")
        if not model_path or not os.path.exists(model_path):
            raise ValueError("llama_cpp backend requires a local GGUF model_path")
        self.llm = Llama(model_path=model_path, n_ctx=8192, n_threads=os.cpu_count())

    def generate(self, prompt: str, max_new_tokens: Optional[int] = None, temperature: Optional[float] = None) -> str:
        m = self.cfg["model"]
        max_new_tokens = max_new_tokens or m.get("max_new_tokens", 512)
        temperature = temperature or m.get("temperature", 0.2)

        if self.cfg["model"].get("backend") == "llama_cpp":
            out = self.llm(prompt=prompt, max_tokens=max_new_tokens, temperature=temperature)
            text = out["choices"][0]["text"].strip()
            # Log token usage for llama_cpp
            print(f"Token usage: input_tokens={len(self.llm.tokenize(prompt.encode('utf-8')))}, output_tokens={len(self.llm.tokenize(text.encode('utf-8')))}")
            return text

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.eos_token_id,
            "min_new_tokens": min(32, max_new_tokens),
        }
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with torch.no_grad():
                seq = self.model.generate(**inputs, **gen_kwargs)[0]
        gen_only = seq[input_len:]
        text = self.tokenizer.decode(gen_only, skip_special_tokens=True)
        # Log token usage
        output_tokens = len(gen_only)
        print(f"Token usage: input_tokens={input_len}, output_tokens={output_tokens}, total_tokens={input_len + output_tokens}")
        return text.strip()