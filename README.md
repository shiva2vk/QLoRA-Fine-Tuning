# LLaMA-3.1 QLoRA Fine-Tuning Pipeline

Production-ready fine-tuning pipeline for LLaMA-3.1-8B with QLoRA (4-bit quantization), emergency checkpointing, GCS integration, and comprehensive monitoring.

## 🎯 Overview

This is a **battle-tested supervised fine-tuning (SFT) pipeline** designed for production deployments on GCP with A100 GPUs. It includes enterprise features like graceful shutdown handling, cloud storage mirroring, and detailed metrics tracking.

### Key Features

✅ **Memory-Efficient Training**
- 4-bit quantization with NF4 (bitsandbytes)
- QLoRA adapters (LoRA r=16, α=32)
- Gradient checkpointing
- Fits on 2x A100 80GB

✅ **Production-Ready**
- Emergency checkpointing on SIGTERM/SIGINT
- Automatic resume from last checkpoint
- GCS mirroring every 15 minutes
- Multi-GPU training with `spawn` (no fork issues)

✅ **Comprehensive Monitoring**
- Perplexity tracking
- CSV logging for all metrics
- Console table with step/epoch/loss/PPL/LR
- Best model selection based on eval loss
- Early evaluation at steps 20, 50, 100

✅ **Flexible Configuration**
- Smoke test mode for quick validation
- Environment variable overrides
- Configurable save/eval intervals
- Dynamic data path resolution

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| Model | LLaMA-3.1-8B-Instruct |
| Quantization | 4-bit NF4 |
| VRAM Usage | ~16 GB per GPU |
| Training Speed | ~2.5 min/epoch (10K samples, 2x A100) |
| Context Length | 3072 tokens (configurable) |
| LoRA Parameters | ~37M trainable (~0.5% of model) |

---

## 🚀 Quick Start

### 1. Installation

```bash
pip install -U transformers>=4.43.3 accelerate>=0.31.0 \
    peft>=0.11.1 datasets>=2.19.0 bitsandbytes>=0.43.1
```

### 2. Prepare Data

Create JSONL files with Vertex AI format:

```jsonl
{
  "contents": [
    {"role": "user", "parts": [{"text": "What is BGP?"}]},
    {"role": "assistant", "parts": [{"text": "BGP is the Border Gateway Protocol..."}]}
  ]
}
```

### 3. Configure Paths

Edit the script or set environment variables:

```python
# GCS paths (edit in script)
BASE_MODEL_GCS = "gs://your-bucket/models/Llama-3.1-8B-Instruct"
DATA_GCS_DIR = "gs://your-bucket/data/qa_jsonl/"
OUTPUT_GCS = "gs://your-bucket/llama31-8b-sft/"

# Local paths (auto-configured)
DATA_MOUNT = "/var/tmp/llm"  # or set env DATA_MOUNT
```

### 4. Run Training

**Quick Test (Smoke Mode):**
```bash
export SMOKE=1  # 512 train samples, saves every 20 steps
python llama31_finetune.py
```

**Full Training:**
```bash
export SMOKE=0  # Full dataset, saves every 200 steps
python llama31_finetune.py
```

**Custom Configuration:**
```bash
export SMOKE=0
export SAVE_STEPS=100
export EVAL_STEPS=50
export MAX_LEN=4096
export DISABLE_GCS_MIRROR=1  # Disable cloud sync
python llama31_finetune.py
```

### 5. Run Inference

After training, use your fine-tuned model interactively:

```bash
# Basic usage (auto-loads best checkpoint)
python chat_stream_long.py

# With merged adapters (10-15% faster)
python chat_stream_long.py --merge

# Custom checkpoint
python chat_stream_long.py --adapter /var/tmp/llm/runs/llama31-8b-sft/checkpoint-500
```

See [INFERENCE.md](INFERENCE.md) for complete inference guide.

---

## 📁 Project Structure

```
llama-finetuning/
├── llama31_finetune.py           # Main training script
├── chat_stream_long.py            # Interactive inference script
├── README.md                      # This file
├── IMPLEMENTATION.md              # Technical deep dive
├── USAGE.md                       # Detailed usage guide
├── INFERENCE.md                   # Inference guide (how to use trained model)
├── QUICK_REFERENCE.md             # One-page cheat sheet
├── GITHUB_UPLOAD_GUIDE.md         # GitHub upload instructions
└── data/
    └── qa_jsonl/
        ├── train_data_1.jsonl
        └── train_data_2.jsonl
```

---

## 🔧 Configuration Options

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SMOKE` | `1` | Smoke test mode (0=full run, 1=quick test) |
| `TRAIN_MAX` | `512` (smoke) / `0` (full) | Max training samples (0=unlimited) |
| `EVAL_MAX` | `32` (smoke) / `0` (full) | Max eval samples (0=unlimited) |
| `SAVE_STEPS` | `20` (smoke) / `200` (full) | Steps between checkpoints |
| `EVAL_STEPS` | `20` (smoke) / `200` (full) | Steps between evaluations |
| `LOGGING_STEPS` | `5` (smoke) / `10` (full) | Steps between logs |
| `KILL_AT_STEP` | `25` (smoke) / `0` (full) | Inject SIGTERM at step (0=disabled) |
| `DISABLE_GCS_MIRROR` | `1` (smoke) / `0` (full) | Disable GCS sync |
| `MAX_LEN` | `3072` | Max sequence length |
| `DATA_MOUNT` | Auto-detected | Writable workspace root |
| `FETCH_IF_EMPTY` | `1` | Only fetch from GCS if local dirs empty |

### Training Hyperparameters

```python
per_device_train_batch_size = 4
per_device_eval_batch_size = 1
gradient_accumulation_steps = 11  # Effective batch = 4 * 11 * 2 GPUs = 88
num_train_epochs = 2
learning_rate = 2e-4
lr_scheduler_type = "cosine"
warmup_ratio = 0.03
weight_decay = 0.01
max_grad_norm = 1.0
```

---

## 📈 Training Workflow

```
┌─────────────────────────────────────────────────────────────┐
│                Training Pipeline Overview                    │
└─────────────────────────────────────────────────────────────┘

1. Environment Setup
   ↓
   - Set multiprocessing to 'spawn' (avoid fork+CUDA issues)
   - Configure HF cache paths
   - Create workspace directories

2. Data Download (if needed)
   ↓
   - Fetch model from GCS: gs://bucket/models/Llama-3.1-8B-Instruct
   - Fetch data from GCS: gs://bucket/data/qa_jsonl/
   - Only downloads if local dirs are empty

3. Data Preparation
   ↓
   - Load all .jsonl files from DATA_LOCAL_DIR
   - Convert Vertex AI format → LLaMA chat template
   - Filter: keep only rows with final assistant turn
   - Tokenize with proper masking (prompt tokens = -100)
   - Train/eval split: 98% / 2%
   - Apply smoke mode limits if enabled

4. Model Loading
   ↓
   - Load LLaMA-3.1-8B with 4-bit quantization
   - Apply LoRA adapters (r=16, α=32, dropout=0.05)
   - Prepare for k-bit training
   - ~16 GB VRAM per GPU

5. Training Loop (2 epochs)
   ↓
   For each epoch:
     - Train on all batches with gradient accumulation
     - Evaluate at EVAL_STEPS intervals (e.g., every 10 steps)
     - Save checkpoint at SAVE_STEPS intervals (e.g., every 10 steps)
     - Track: loss, perplexity, learning rate
     - Log to: console, CSV, tensorboard
     - Mirror to GCS every 15 minutes (if enabled)
     - Save best model based on eval_loss

6. Emergency Handling
   ↓
   - Listen for SIGTERM/SIGINT
   - On signal: save emergency checkpoint + stop gracefully
   - Resume from last checkpoint on restart

7. Post-Training
   ↓
   - Merge LoRA weights into base model
   - Test inference with sample prompt
   - Upload final model to GCS
```

---

## 🎓 Key Concepts

### QLoRA (Quantized LoRA)

- **Quantization**: Model weights stored in 4-bit (NF4) instead of 16-bit
- **LoRA**: Low-Rank Adaptation - only train small adapter matrices
- **Memory Savings**: ~75% reduction in VRAM usage
- **Quality**: 95-98% of full fine-tuning performance

### Gradient Checkpointing

- Trades compute for memory
- Recomputes activations during backward pass
- Essential for fitting large models on limited VRAM

### Emergency Checkpointing

- Gracefully handles preemption/termination
- Saves state on SIGTERM/SIGINT
- Resumes from `checkpoint-{step}-interrupt`

### Best Model Selection

- Automatically saves model with lowest eval_loss
- Stored in `{OUTPUT_DIR}/best/`
- Used for final inference

---

## 📊 Monitoring & Logs

### Console Output

```
    Step   Epoch       Loss   EvalLoss        PPL         LR
      10    0.09     1.2345     1.1234    3.0789    0.0002
      20    0.18     1.1987     1.0876    2.9654    0.0002
      30    0.27     1.1543     1.0543    2.8712    0.0002
```

### CSV Log (`training_log.csv`)

```csv
step,epoch,loss,eval_loss,eval_ppl,lr
10,0.09,1.2345,1.1234,3.0789,0.0002
20,0.18,1.1987,1.0876,2.9654,0.0002
```

### Checkpoints

```
OUTPUT_DIR/
├── checkpoint-10/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── trainer_state.json
├── checkpoint-20/
├── best/                    # Best model based on eval_loss
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── best_metric.txt
├── training_log.csv
├── trainer_state.json       # Latest trainer state
└── tb/                      # TensorBoard logs
```

---

## 🔄 Resume Training

The script **automatically resumes** from the last valid checkpoint:

```python
# Automatic resume detection
resume_path = latest_valid_checkpoint(OUTPUT_DIR)
trainer.train(resume_from_checkpoint=resume_path or False)
```

**Manual resume:**
1. Ensure `OUTPUT_DIR` contains `checkpoint-*/` directories
2. Each checkpoint must have `trainer_state.json`
3. Run script normally - it will auto-resume

---

## 🧪 Testing Your Fine-Tuned Model

### Interactive Chat (Recommended)

Use the provided inference script for interactive chat with streaming responses:

```bash
# Basic usage (auto-loads best checkpoint)
python chat_stream_long.py

# With merged adapters (faster)
python chat_stream_long.py --merge
```

See **[INFERENCE.md](INFERENCE.md)** for complete inference guide with commands, parameters, and examples.

---

### Programmatic Inference

After training, the script runs a quick inference test:

```python
# Merge LoRA into base model
merged = peft_model.merge_and_unload()

# Generate sample
prompt = "Diagnose network issue..."
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = merged.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0]))
```

**Load saved model:**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base + adapter
base = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3.1-8B-Instruct")
model = PeftModel.from_pretrained(base, "/var/tmp/llm/runs/llama31-8b-sft/best")

# Inference
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B-Instruct")
inputs = tokenizer("Your prompt", return_tensors="pt")
outputs = model.generate(**inputs)
```

---

## ⚠️ Common Issues & Solutions

### Issue 1: CUDA Out of Memory

**Solution:**
```bash
# Reduce batch size
# Edit script: per_device_train_batch_size = 2
# Or increase gradient accumulation: gradient_accumulation_steps = 16
```

### Issue 2: Fork + CUDA Error

**Solution:**
```python
# Script already handles this with spawn
import torch.multiprocessing as mp
mp.set_start_method("spawn", force=True)
```

### Issue 3: GCS Permission Denied

**Solution:**
```bash
# Authenticate with GCS
gcloud auth application-default login

# Or disable GCS sync
export DISABLE_GCS_MIRROR=1
```

### Issue 4: Checkpoint Not Found

**Solution:**
```python
# Check for trainer_state.json in checkpoints
ls -la /var/tmp/llm/runs/llama31-8b-sft/checkpoint-*/trainer_state.json

# Script includes EnsureTrainerStateCallback to guarantee this
```

### Issue 5: Data Loading Errors

**Solution:**
```python
# Verify JSONL format
cat data/qa_jsonl/sample.jsonl | jq

# Must have "contents" array with roles: user/assistant
```

---

## 🚀 Production Deployment

### 1. GCP Vertex AI

```bash
# Package script
gcloud ai custom-jobs create \
  --region=us-central1 \
  --display-name=llama31-sft \
  --worker-pool-spec=machine-type=a2-highgpu-2g,replica-count=1,accelerator-type=NVIDIA_TESLA_A100,accelerator-count=2,container-image-uri=gcr.io/your-project/llama-trainer:latest
```

### 2. Kubernetes

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: llama31-finetune
spec:
  template:
    spec:
      containers:
      - name: trainer
        image: gcr.io/your-project/llama-trainer:latest
        resources:
          limits:
            nvidia.com/gpu: 2
        env:
        - name: SMOKE
          value: "0"
        - name: SAVE_STEPS
          value: "200"
      restartPolicy: OnFailure
```

### 3. Multi-Node Training

```python
# Accelerate config for multi-node
accelerate launch --multi_gpu --num_processes=4 \
  --num_machines=2 --main_process_ip=10.0.0.1 \
  llama31_finetune.py
```

---

## 📚 Documentation

- **[README.md](README.md)**: This file - Overview, quick start, key features
- **[IMPLEMENTATION.md](IMPLEMENTATION.md)**: Technical deep dive, code walkthrough
- **[USAGE.md](USAGE.md)**: Detailed usage examples, advanced configurations
- **[INFERENCE.md](INFERENCE.md)**: Interactive inference guide with chat_stream_long.py
- **[QUICK_REFERENCE.md](QUICK_REFERENCE.md)**: One-page cheat sheet
- **[GITHUB_UPLOAD_GUIDE.md](GITHUB_UPLOAD_GUIDE.md)**: Instructions for GitHub upload

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

---

## 📄 License

MIT License - See LICENSE file for details

---

## 🙏 Acknowledgments

- **LLaMA-3.1** by Meta AI
- **QLoRA** by Dettmers et al. (2023)
- **PEFT** library by Hugging Face
- **bitsandbytes** for quantization

---

## 📧 Contact

- **Issues**: [GitHub Issues](https://github.com/yourusername/llama-finetuning/issues)
- **Email**: your.email@example.com
- **Twitter**: @yourhandle

---

**Star ⭐ this repo if you find it useful!**
