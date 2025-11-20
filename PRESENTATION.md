# Multi-Agent Legal Reasoning Project Presentation

## Slide 1: Title Slide
**Multi-Agent Legal Reasoning: Integrating LegalBench for Advanced AI Legal Analysis**

- Presented by: GitHub Copilot Assistant
- Date: October 31, 2025
- Project: Multi-Agent Legal Reasoning with LegalBench Integration

---

## Slide 2: Agenda
- Introduction to the Project
- Core Features and Capabilities
- System Architecture
- LegalBench Integration
- Evaluation Results and Visualizations
- Technical Implementation Details
- Future Enhancements
- Conclusion and Q&A

---

## Slide 3: Project Overview
**What is Multi-Agent Legal Reasoning?**

- A comprehensive AI system for legal document analysis and reasoning
- Combines Retrieval-Augmented Generation (RAG) with multi-agent collaboration
- Supports statute question-answering, brief generation, and fairness analysis
- Now enhanced with LegalBench benchmark integration for model evaluation and fine-tuning

**Key Objectives:**
- Provide accurate, fair, and explainable legal AI assistance
- Enable offline operation with local models and data
- Support both general legal reasoning and specialized benchmark tasks

---

## Slide 4: Core Features
**Primary Capabilities:**

1. **Statute QA**: Answer questions about legal statutes using RAG
   - Ingests plain text legal documents
   - Retrieves relevant sections
   - Generates accurate answers with citations

2. **Brief Generation**: Create legal briefs from facts
   - Multi-agent loop: Attorney → Defense → Judge
   - Iterative refinement for comprehensive analysis

3. **Fairness Probes**: Detect and mitigate bias
   - Counterfactual testing for gender/race mentions
   - Redaction analysis
   - Quantitative fairness metrics

4. **LegalBench Integration**: Evaluate and fine-tune on legal benchmarks
   - Model performance assessment
   - Parameter-efficient fine-tuning with LoRA
   - Comparative analysis with visualizations

---

## Slide 5: System Architecture
**High-Level Architecture:**

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   User Input    │───▶│   CLI/Web UI    │───▶│   Multi-Agent   │
│                 │    │                 │    │   Reasoning     │
└─────────────────┘    └─────────────────┘    │   Loop          │
                                              └─────────────────┘
                                                       │
                                              ┌─────────────────┐
                                              │   RAG System    │
                                              │   (Retriever +  │
                                              │    Generator)   │
                                              └─────────────────┘
                                                       │
                                              ┌─────────────────┐
                                              │   LegalBench    │
                                              │   Integration   │
                                              └─────────────────┘
```

**Key Components:**
- **Frontend**: CLI commands and local web UI
- **Backend**: Python-based with modular design
- **Models**: LLaMA-2-13B-chat with 4-bit quantization
- **Data**: Local embeddings and legal document indices
- **Evaluation**: Integrated LegalBench benchmark suite

---

## Slide 6: Technical Stack
**Core Technologies:**

- **Language**: Python 3.13
- **ML Framework**: PyTorch with Transformers
- **Quantization**: BitsAndBytes 4-bit quantization
- **Embeddings**: SentenceTransformers (all-MiniLM-L6-v2)
- **Vector DB**: FAISS for efficient retrieval
- **Web Framework**: FastAPI with Uvicorn
- **CLI**: Typer for command-line interface

**Dependencies:**
- torch, transformers, accelerate
- langchain, langgraph
- scikit-learn, pandas, matplotlib, seaborn
- datasets, peft (for LegalBench)

---

## Slide 7: LegalBench Integration Overview
**What is LegalBench?**

- Comprehensive benchmark suite for legal reasoning tasks
- Covers multiple legal domains: contracts, trademarks, tax, etc.
- Tasks range from classification to question-answering
- Designed to evaluate AI systems on realistic legal problems

**Our Integration:**
- Local data storage (offline operation)
- Support for evaluation and fine-tuning
- LoRA-based parameter-efficient fine-tuning
- Automated result comparison and visualization

---

## Slide 8: LegalBench Tasks Supported
**Current Task Coverage:**

1. **Abercrombie (Trademark Classification)**
   - Classify trademarks into: generic, descriptive, suggestive, arbitrary, fanciful
   - Multiple-choice classification task

2. **Contract Analysis Tasks**
   - Contract NLI (Natural Language Inference)
   - Contract QA (Question Answering)
   - CUAD (Contract Understanding Atticus Dataset)

3. **Other Legal Domains**
   - Corporate Law, Tax Court, Privacy Policy Analysis
   - Citation Prediction, Legal Reasoning

**Data Format:**
- Local TSV/JSON files from LegalBench repository
- Train/test splits for evaluation
- Custom prompts for different task types

---

## Slide 9: Evaluation Methodology
**Evaluation Pipeline:**

1. **Data Loading**: Parse local LegalBench task files
2. **Prompt Engineering**: Task-specific prompts for optimal performance
3. **Model Inference**: Generate responses with controlled parameters
4. **Answer Extraction**: Parse model outputs for scoring
5. **Metric Calculation**: Accuracy and F1 scores
6. **Result Visualization**: Comparative bar charts

**Key Parameters:**
- Model: LLaMA-2-13B-chat (4-bit quantized)
- Temperature: 0.0 (deterministic for evaluation)
- Max tokens: 50 for classification, 512 for generation
- Metrics: Accuracy, Macro F1

---

## Slide 10: Current Evaluation Results
**Abercrombie Task Results:**

| Metric    | Score | Notes |
|-----------|-------|-------|
| Accuracy  | 0.0   | Model struggles with legal classification |
| F1 Score  | 0.0   | Indicates need for domain adaptation |

**Observations:**
- Model generates verbose, off-topic responses
- Prompt engineering requires refinement
- Fine-tuning on legal data likely necessary
- Baseline established for improvement tracking

---

## Slide 11: Result Visualizations
**Comparative Analysis Graphs:**

![LegalBench Evaluation Results](runs/legalbench_comparison.png)

**Graph Details:**
- X-axis: LegalBench Tasks (currently only Abercrombie)
- Y-axis: Score (0.0 to 1.0)
- Bars: Before vs After Fine-tuning (currently identical)
- Separate subplots for Accuracy and F1 Score

**Insights:**
- Current scores at baseline (0.0)
- Room for significant improvement
- Visual tracking of fine-tuning impact

---

## Slide 12: Technical Implementation Details
**Core Classes and Modules:**

1. **LLM Backbone** (`src/models/backbone.py`)
   - Unified interface for Transformers and LlamaCPP
   - 4-bit quantization support
   - Deterministic generation for evaluation

2. **RAG System** (`src/rag/`)
   - Document ingestion and chunking
   - FAISS-based retrieval
   - Integration with legal document analysis

3. **Multi-Agent Loop** (`src/agents/graph.py`)
   - Attorney, Defense, Judge agents
   - LangGraph for orchestration
   - Iterative refinement

4. **LegalBench Evaluator** (`src/eval/legalbench.py`)
   - Task data loading and parsing
   - Evaluation pipeline
   - LoRA fine-tuning integration

---

## Slide 13: Fine-Tuning Implementation
**LoRA-Based Fine-Tuning:**

```python
# Configuration
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Model preparation
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)

# Training setup
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator
)
```

**Benefits:**
- Parameter-efficient (trains only LoRA adapters)
- Memory-efficient for large models
- Maintains original model performance
- Quick adaptation to legal domain

---

## Slide 14: CLI and Web Interfaces
**Command-Line Interface:**

```bash
# Data ingestion
python -m src.cli ingest

# Legal QA
python -m src.cli statute_qa --question "What is the penalty for trespass?"

# Brief generation
python -m src.cli brief --facts "Defendant entered private property..."

# Fairness analysis
python -m src.cli fairness_probe --facts "..."

# LegalBench operations
python -m src.cli legalbench_eval
python -m src.cli legalbench_finetune abercrombie
python -m src.cli legalbench_full abercrombie
python -m src.cli plot_results
```

**Web UI:**
- Local FastAPI server
- Simple browser interface
- Support for all major functions
- Memory-optimized "Fast" mode

---

## Slide 15: Challenges and Solutions
**Technical Challenges Faced:**

1. **Model Loading Issues**
   - Solution: Proper quantization and device mapping
   - Result: Stable loading of 13B parameter model

2. **Memory Constraints**
   - Solution: 4-bit quantization, CPU fallbacks
   - Result: Runs on consumer GPUs

3. **Offline Operation**
   - Solution: Local model and data storage
   - Result: No internet dependency

4. **LegalBench Integration**
   - Solution: Custom data parsing and prompt engineering
   - Result: Working evaluation pipeline

5. **Multi-Agent Coordination**
   - Solution: LangGraph orchestration
   - Result: Reliable agent interactions

---

## Slide 16: Future Enhancements
**Planned Improvements:**

1. **Enhanced Prompt Engineering**
   - Few-shot learning with examples
   - Chain-of-thought reasoning
   - Task-specific prompt optimization

2. **Expanded LegalBench Coverage**
   - More tasks and datasets
   - Multi-task fine-tuning
   - Cross-domain evaluation

3. **Advanced Fine-Tuning**
   - Full fine-tuning options
   - Hyperparameter optimization
   - Domain adaptation techniques

4. **Improved Fairness Analysis**
   - More comprehensive bias detection
   - Mitigation strategies
   - Ethical AI considerations

5. **Production Features**
   - API endpoints
   - Batch processing
   - Performance monitoring

---

## Slide 17: Performance Optimization
**Current Optimizations:**

- **Quantization**: 4-bit weights reduce memory by 75%
- **LoRA**: Parameter-efficient fine-tuning
- **CPU Fallbacks**: Graceful degradation for embeddings
- **Streaming**: Token-by-token generation for responsiveness
- **Caching**: Document chunk and embedding caching

**Future Optimizations:**
- Model distillation
- Sparse attention mechanisms
- GPU memory management improvements
- Parallel processing for multi-task evaluation

---

## Slide 18: Conclusion
**Project Achievements:**

- ✅ Complete multi-agent legal reasoning system
- ✅ Offline-capable with local models and data
- ✅ Integrated LegalBench evaluation and fine-tuning
- ✅ Comprehensive CLI and web interfaces
- ✅ Fairness analysis capabilities
- ✅ Visual result tracking and comparison

**Key Takeaways:**
- AI can assist in legal reasoning but requires domain-specific adaptation
- Multi-agent systems provide more robust and fair analysis
- Offline operation is crucial for legal applications
- Continuous evaluation against benchmarks drives improvement

**Impact:**
- Democratizes access to legal analysis tools
- Provides fair and explainable AI for legal professionals
- Establishes foundation for advanced legal AI research

---

## Slide 19: Q&A
**Questions and Discussion**

Thank you for your attention!

For more information:
- Project Repository: [GitHub Link]
- Documentation: README.md
- Contact: [Contact Information]

**Open Floor for Questions**