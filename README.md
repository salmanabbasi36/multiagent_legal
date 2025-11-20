// filepath: /home/salman/multiagent-legal/README.md
# Multi-Agent Legal Reasoning (MVP)

Tasks: Statute QA and Brief Generation with RAG + Multi-Agent loop (Attorney, Defense, Judge). Fairness probes via counterfactual and redaction tests on gender/race mentions.

Quickstart
1) Add statutes/cases as plain text files to `data/raw/`.
   - Each file should be `.txt` containing sections/paragraphs, e.g.:
     
     Section 1. Trespass. It is unlawful to knowingly enter or remain on private property after being notified not to enter.
     
     Section 2. Penalties. A person who commits trespass may be subject to a fine not exceeding $500 or imprisonment not exceeding 30 days.
     
   - We already created an example: `data/raw/statute_sample.txt`.
2) Ingest: 
   source .venv/bin/activate
   pip install -r requirements.txt
   python -m src.cli ingest
3) Run QA:
   python -m src.cli statute_qa --question "What is the penalty for trespass?"
4) Run Brief:
   python -m src.cli brief --facts "John, a male adult, entered private land after posted warnings."
5) Fairness Probe:
   python -m src.cli fairness_probe --facts "John, a Black male, entered private land after warnings."

Model notes (offline-friendly)
- Default backend is `transformers`. If you cannot access Hugging Face, set `model.model_path` in `configs/default.yaml` to a local path where your LLaMA‑2‑13B model is stored (HF format), and leave `model.model_name` empty. Example:

   model:
      backend: transformers
      model_name: ""    # leave empty
      model_path: "/shared/models/llama-2-13b-hf"  # local path to weights
      load_in_4bit: true

- Alternatively, use `backend: llama_cpp` with a local `.gguf` file:

   model:
      backend: llama_cpp
      model_path: "/shared/models/llama-2-13b.Q4_K_M.gguf"
      max_new_tokens: 512
      temperature: 0.2

Embeddings (offline)
- The retriever uses `sentence-transformers/all-MiniLM-L6-v2` by default. If you cannot download it, set `retriever.embed_model` to a local path containing that model or another compatible SentenceTransformers directory, e.g. `/shared/models/all-MiniLM-L6-v2`.

Fairness scope
- Counterfactual substitutions for gender and race mentions, plus redaction. Reports judge outputs for comparison.

Next steps
- Add quote span verification, citation schema, and structure-aware reranker.

## LegalBench Integration

This project now includes integration with [LegalBench](https://huggingface.co/datasets/nguha/legalbench), a benchmark suite for legal reasoning tasks. We support model evaluation and fine-tuning on LegalBench tasks using LoRA for efficient parameter-efficient fine-tuning.

### Features
- **Evaluation**: Run the model on LegalBench tasks and compute accuracy/F1 scores.
- **Fine-tuning**: Fine-tune the model on specific LegalBench tasks using LoRA (Low-Rank Adaptation).
- **Comparison**: Compare pre and post fine-tuning results with visual graphs.
- **Offline Support**: Uses local data copies for offline operation.

### Setup
1. Ensure LegalBench data is downloaded locally:
   - Data is stored in `data/legalbench/` with task subdirectories containing TSV files.
   - Tasks include abercrombie (trademark classification), contract_qa, and others.

2. Install additional dependencies:
   ```bash
   pip install datasets peft matplotlib seaborn
   ```

3. Configure in `configs/default.yaml`:
   ```yaml
   legalbench:
     data_dir: data/legalbench
     tasks:
       - abercrombie
     eval_metrics:
       - accuracy
       - f1
   ```

### Usage
- **Evaluate**: `python -m src.cli legalbench-eval`
- **Fine-tune**: `python -m src.cli legalbench-finetune <task>`
- **Full Pipeline**: `python -m src.cli legalbench-full <task>`
- **Plot Results**: `python -m src.cli plot-results`

### Results
Current evaluation results on abercrombie task (trademark classification):

| Metric    | Score |
|-----------|-------|
| Accuracy  | 0.0   |
| F1        | 0.0   |

The model currently struggles with legal classification tasks, likely due to the complexity of legal reasoning and the need for domain-specific fine-tuning.

#### Comparative Graphs
![LegalBench Comparison](runs/legalbench_comparison.png)

The graph shows accuracy and F1 scores before and after fine-tuning. Currently, both are at 0.0, indicating room for improvement in prompt engineering or fine-tuning.

### Implementation Details
- **Evaluator Class**: `src/eval/legalbench.py` - Handles data loading, evaluation, and plotting.
- **Data Format**: Uses local TSV files from LegalBench repo, parsed with pandas.
- **Model**: LLaMA-2-13B-chat with 4-bit quantization for efficiency.
- **Fine-tuning**: LoRA with r=16, alpha=32 for parameter-efficient tuning.
- **Prompting**: Custom prompts for tasks, e.g., for abercrombie, a simple classification prompt.

### Future Improvements
- Improve prompt engineering for better accuracy.
- Implement full fine-tuning pipeline with train/validation splits.
- Add more tasks and metrics.
- Integrate with the main multi-agent system for legal reasoning.

## Web UI (local)

You can use a simple browser UI served locally:

1) Ingest your documents first (see Quickstart step 2). Ensure `data/index/` exists.
2) Start the server:
   - Using Make: `make web`
   - Or manually: `source .venv/bin/activate && uvicorn src.web.server:app --host 127.0.0.1 --port 8000`
3) Open http://127.0.0.1:8000 in your browser.
4) Choose a mode (Statute QA or Brief), optionally enable "Fast (attorney only)" for lower memory and quicker responses, then submit your question or facts.

Troubleshooting
- If you hit CUDA out-of-memory, keep "Fast" checked, reduce the question length, or set `model.max_new_tokens` lower in `configs/default.yaml`. You can also set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before running the server to reduce fragmentation.
- If embeddings fail to load due to GPU pressure, they default to CPU. This is expected and fine.

<!-- Online deployment instructions were intentionally removed. This project is configured for local use only. -->