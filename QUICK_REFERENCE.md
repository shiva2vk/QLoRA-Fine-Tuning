# Quick Reference Guide

## ⚡ One-Minute Setup

```bash
# 1. Install dependencies
pip install -U transformers accelerate peft datasets bitsandbytes

# 2. Set environment
export SMOKE=1
export DATA_MOUNT=/var/tmp/llm

# 3. Run
python llama31_finetune.py
```

---

## 🎯 Common Commands

### Quick Test (5 min)
```bash
export SMOKE=1
python llama31_finetune.py
```

### Full Training (2-3 hours)
```bash
export SMOKE=0
python llama31_finetune.py
```

### Custom Configuration
```bash
export SMOKE=0
export SAVE_STEPS=100
export EVAL_STEPS=50
export MAX_LEN=4096
export DISABLE_GCS_MIRROR=1
python llama31_finetune.py
```

---

## 📁 File Structure

```
llama-finetuning/
├── llama31_finetune.ipynb    # Main training script
├── README.md                  # Overview & features
├── IMPLEMENTATION.md          # Technical details
├── USAGE.md                   # Examples & scenarios
├── QUICK_REFERENCE.md         # This file
└── data/
    └── qa_jsonl/
        └── train.jsonl        # Your training data
```

---

## 📝 Data Format

```jsonl
{
  "contents": [
    {"role": "user", "parts": [{"text": "Your question"}]},
    {"role": "assistant", "parts": [{"text": "Your answer"}]}
  ]
}
```

---

## 🔧 Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SMOKE` | `1` | Quick test mode |
| `TRAIN_MAX` | `512`/`0` | Max training samples |
| `SAVE_STEPS` | `20`/`200` | Steps between saves |
| `EVAL_STEPS` | `20`/`200` | Steps between evals |
| `MAX_LEN` | `3072` | Max sequence length |
| `DISABLE_GCS_MIRROR` | `1`/`0` | Disable GCS sync |

---

## 📊 Output Locations

| Item | Path |
|------|------|
| Checkpoints | `/var/tmp/llm/runs/llama31-8b-sft/checkpoint-*` |
| Best model | `/var/tmp/llm/runs/llama31-8b-sft/best/` |
| Training log | `/var/tmp/llm/runs/llama31-8b-sft/training_log.csv` |
| TensorBoard | `/var/tmp/llm/runs/llama31-8b-sft/tb/` |

---

## 🚀 Quick Inference

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Meta-Llama-3.1-8B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base, "/var/tmp/llm/runs/llama31-8b-sft/best")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B-Instruct")

messages = [{"role": "user", "content": "What is BGP?"}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True))
```

---

## 🐛 Quick Troubleshooting

### OOM Error
```python
# Reduce batch size
per_device_train_batch_size = 2
gradient_accumulation_steps = 22
```

### Slow Training
```bash
# Increase batch size
per_device_train_batch_size = 8
```

### No Checkpoint Found
```bash
# Check for trainer_state.json
ls /var/tmp/llm/runs/llama31-8b-sft/checkpoint-*/trainer_state.json
```

### Poor Quality
```python
# More epochs
num_train_epochs = 3

# Or lower LR
learning_rate = 1e-4
```

---

## 📚 Documentation

- **README.md**: Overview, features, quick start
- **IMPLEMENTATION.md**: Code walkthrough, technical deep dive
- **USAGE.md**: Practical examples, scenarios, deployment

---

## ⚙️ Training Parameters

```python
# Memory efficient
per_device_train_batch_size = 4
gradient_accumulation_steps = 11
gradient_checkpointing = True

# Learning
num_train_epochs = 2
learning_rate = 2e-4
lr_scheduler_type = "cosine"
warmup_ratio = 0.03

# Regularization
weight_decay = 0.01
max_grad_norm = 1.0
lora_dropout = 0.05

# Context
max_len = 3072  # configurable
```

---

## 🔢 Expected Performance

| Metric | Value |
|--------|-------|
| VRAM per GPU | ~16 GB |
| Training speed | ~2.5 min/epoch (10K samples, 2x A100) |
| Checkpoint size | ~150 MB (LoRA only) |
| Final PPL | ~1.5-2.5 (depends on data) |

---

## 🎓 Quick Tips

1. **Start with smoke test** → Validate setup (10 min)
2. **Check data quality** → Ensure correct format
3. **Monitor eval_loss** → Should decrease steadily
4. **Save best model** → Auto-saved to `best/`
5. **Test inference** → Verify quality before deploy

---

## 📞 Get Help

- **Issues**: Check [USAGE.md](USAGE.md) for scenarios
- **Technical**: See [IMPLEMENTATION.md](IMPLEMENTATION.md)
- **Errors**: Check troubleshooting section above

---

**For complete documentation, see [README.md](README.md)**
