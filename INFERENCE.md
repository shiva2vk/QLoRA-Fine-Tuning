# Inference Guide: Using Your Fine-Tuned Model

Guide to running interactive inference with your fine-tuned LLaMA-3.1 model using `chat_stream_long.py`.

---

## Overview

**Purpose:** Interactive chat interface for your fine-tuned model with real-time streaming responses.

**Key Features:**
- Token-by-token streaming output (like ChatGPT)
- LoRA adapter loading (memory efficient)
- Optional adapter merging (faster inference)
- Dynamic parameter tuning (adjust on-the-fly)
- Multi-turn conversation management
- Structured output enforcement

**Pipeline:**
```
Training → Save LoRA Adapters → Load in Inference Script → Interactive Chat
```

---

## Quick Start

```bash
# Navigate to directory
cd /Users/vivsharma/VKS_AI/llama31-script-4-finetune

# Run with defaults (auto-loads best checkpoint)
python chat_stream_long.py

# Start chatting!
You: What is BGP?
Assistant: [Streaming response appears here]
```

**That's it!** The script auto-detects your trained model at `/var/tmp/llm/runs/llama31-8b-sft/best`.

---

## Configuration Options

### Command-Line Arguments

```bash
python chat_stream_long.py [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--base` | `/var/tmp/llm/models/llama31-8b` | Path to base model |
| `--adapter` | `/var/tmp/llm/runs/llama31-8b-sft/best` | Path to LoRA adapters |
| `--merge` | `False` | Merge LoRA into base (faster inference) |
| `--device` | `cuda:0` | Device (`cuda:0`, `cpu`) |
| `--dtype` | `bfloat16` | Data type (`float32`, `float16`, `bfloat16`) |
| `--attn` | `sdpa` | Attention (`sdpa`, `flash_attention_2`) |
| `--max-new-tokens` | `768` | Maximum tokens to generate |
| `--min-new-tokens` | `220` | Minimum tokens to generate |
| `--temperature` | `0.9` | Sampling temperature (0.0-2.0) |
| `--top-p` | `0.95` | Nucleus sampling threshold |
| `--repetition-penalty` | `1.05` | Penalty for repeating |
| `--num-beams` | `1` | Beam search (1=greedy, >1=beam) |

---

### Generation Parameters Explained

**Temperature:** Controls randomness
- `0.1` → Very deterministic
- `0.7` → Balanced (recommended for factual answers)
- `1.0` → Creative
- `1.5+` → Very creative, chaotic

**Top-p (Nucleus Sampling):** Controls diversity
- `0.9` → Conservative
- `0.95` → Balanced (recommended)
- `0.99` → Diverse

**Repetition Penalty:** Prevents repetition
- `1.0` → No penalty
- `1.05` → Light penalty (recommended)
- `1.2` → Strong penalty

**Min/Max Tokens:** Controls response length
- `max_new_tokens`: Hard limit
- `min_new_tokens`: Forces minimum length (ensures detailed answers)

---

## Interactive Commands

Once running, use these commands:

| Command | Description |
|---------|-------------|
| `/reset` | Clear conversation history |
| `/system <text>` | Change system prompt |
| `/params` | Show current generation settings |
| `/set temp=0.7 max_new=512` | Adjust parameters on-the-fly |
| `/save-merged <DIR>` | Save merged model (requires `--merge`) |
| `/help` | Show help |
| `/quit` | Exit |

---

## Usage Examples

### Example 1: Basic Usage

```bash
python chat_stream_long.py

You: What causes BGP flapping?
Assistant: BGP flapping occurs when...

# Multi-turn conversation
You: How can I prevent it?
Assistant: To prevent BGP flapping...
```

---

### Example 2: Custom Checkpoint

```bash
# Use a specific checkpoint (not 'best')
python chat_stream_long.py --adapter /var/tmp/llm/runs/llama31-8b-sft/checkpoint-500

You: Your question here
```

---

### Example 3: Merged Mode (Faster)

```bash
# Merge LoRA adapters into base model
python chat_stream_long.py --merge

You: Test query
Assistant: [10-15% faster response]

# Save merged model for deployment
You: /save-merged /var/tmp/llm/merged_models/llama31-production
[info] saving merged model to: /var/tmp/llm/merged_models/llama31-production ...
[ok] saved.
```

---

### Example 4: Custom System Prompt

```bash
python chat_stream_long.py --system "You are a network security expert. Be concise."

You: What is a DDoS attack?
Assistant: [Concise security-focused answer]
```

---

### Example 5: Adjust Generation Settings

```bash
python chat_stream_long.py

You: /set temp=0.5 max_new=512 top_p=0.9
[ok] updated: {'temperature': 0.5, ...}

You: What is OSPF?
Assistant: [More deterministic, shorter answer]

# For creative tasks
You: /set temp=1.2 max_new=1024 min_new=400
You: Explain VLAN creatively
Assistant: [Longer, more creative explanation]
```

---

### Example 6: Beam Search for Quality

```bash
python chat_stream_long.py

You: /set beams=3 lp=1.2
You: What are the best practices for network design?
Assistant: [More coherent, higher quality response from beam search]
```

---

## How It Works

### 1. Model Loading

```python
# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    "/var/tmp/llm/models/llama31-8b",
    torch_dtype=torch.bfloat16,
    device_map="cpu"  # Load on CPU first
)

# Attach LoRA adapters
from peft import PeftModel
peft_model = PeftModel.from_pretrained(
    base_model,
    "/var/tmp/llm/runs/llama31-8b-sft/best"  # Your trained adapters
)

# Optional: Merge for faster inference
if args.merge:
    model = peft_model.merge_and_unload()
else:
    model = peft_model

# Move to GPU
model.to("cuda:0").eval()
```

---

### 2. Chat Template Application

```python
# User message
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is BGP?"}
]

# Apply LLaMA chat template
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

# Result:
# <|begin_of_text|><|start_header_id|>system<|end_header_id|>
# You are a helpful assistant.<|eot_id|>
# <|start_header_id|>user<|end_header_id|>
# What is BGP?<|eot_id|>
# <|start_header_id|>assistant<|end_header_id|>
```

---

### 3. Streaming Generation

```python
# Create streamer
streamer = TextIteratorStreamer(
    tokenizer,
    skip_prompt=True,
    skip_special_tokens=True
)

# Generate in background thread
def generate():
    model.generate(
        input_ids=inputs,
        max_new_tokens=768,
        temperature=0.9,
        top_p=0.95,
        streamer=streamer  # Sends tokens to streamer
    )

thread = threading.Thread(target=generate)
thread.start()

# Print tokens as they arrive
for token_text in streamer:
    print(token_text, end="", flush=True)
```

**Result:** Token-by-token output appears in real-time!

---

## Performance Tuning

### Memory Optimization

**Issue:** Running out of VRAM

**Solutions:**
```bash
# 1. Use CPU for base model loading (already done by default)
python chat_stream_long.py  # Loads on CPU first, then moves to GPU

# 2. Lower precision (if GPU supports it)
python chat_stream_long.py --dtype float16

# 3. Reduce max tokens
python chat_stream_long.py --max-new-tokens 512
```

---

### Speed Optimization

**Want faster inference?**

```bash
# 1. Merge LoRA adapters
python chat_stream_long.py --merge  # 10-15% faster

# 2. Use Flash Attention 2 (if installed)
pip install flash-attn --no-build-isolation
python chat_stream_long.py --attn flash_attention_2  # 20-30% faster

# 3. Use greedy decoding (already default)
# num_beams=1 is fastest

# 4. Lower min_new_tokens if you don't need long answers
python chat_stream_long.py --min-new-tokens 50
```

---

### Quality Optimization

**Want better answers?**

```bash
# 1. Use beam search
You: /set beams=3 lp=1.2

# 2. Lower temperature for factual questions
You: /set temp=0.5

# 3. Ensure minimum length for detailed answers
You: /set min_new=300 max_new=1024

# 4. Custom system prompt for domain expertise
python chat_stream_long.py --system "You are a senior network engineer with 20 years of experience."
```

---

## Troubleshooting

### Issue 1: Adapter Not Found

```
FileNotFoundError: adapter_config.json not found in '/var/tmp/llm/runs/llama31-8b-sft/best'
```

**Solution:**
```bash
# Check if adapters exist
ls /var/tmp/llm/runs/llama31-8b-sft/best/

# Should see:
# - adapter_config.json
# - adapter_model.safetensors (or adapter_model.bin)

# If 'best' doesn't exist, use a checkpoint
python chat_stream_long.py --adapter /var/tmp/llm/runs/llama31-8b-sft/checkpoint-1000
```

---

### Issue 2: CUDA Out of Memory

```
torch.cuda.OutOfMemoryError: CUDA out of memory
```

**Solutions:**
```bash
# 1. Script auto-retries with lower max_tokens
# (already built-in)

# 2. Manually reduce max tokens
python chat_stream_long.py --max-new-tokens 256

# 3. Use CPU (slow but works)
python chat_stream_long.py --device cpu --dtype float32
```

---

### Issue 3: Slow Response Generation

**Possible causes:**
1. Not using merged mode
2. CPU inference
3. Large max_tokens

**Solutions:**
```bash
# 1. Use merged mode
python chat_stream_long.py --merge

# 2. Ensure GPU is being used
python chat_stream_long.py --device cuda:0

# 3. Install Flash Attention 2
pip install flash-attn --no-build-isolation
python chat_stream_long.py --attn flash_attention_2
```

---

### Issue 4: Repetitive Outputs

```
Assistant: BGP is BGP is BGP is...
```

**Solution:**
```bash
# Increase repetition penalty
You: /set rep=1.15 max_new=512

# Or use beam search
You: /set beams=2
```

---

### Issue 5: Answers Too Short

**Solution:**
```bash
# Increase minimum tokens
You: /set min_new=300 max_new=1024

# Or start with higher defaults
python chat_stream_long.py --min-new-tokens 400 --max-new-tokens 1024
```

---

## Performance Metrics

### Expected Inference Speed

| Configuration | Tokens/Second | VRAM Usage |
|--------------|---------------|------------|
| LoRA Mode (A100) | ~15-20 | ~18 GB |
| Merged Mode (A100) | ~20-25 | ~18 GB |
| Flash Attention 2 (A100) | ~25-35 | ~18 GB |
| LoRA Mode (RTX 4090) | ~12-18 | ~18 GB |
| CPU Mode | ~1-2 | 0 GB (uses RAM) |

---

### Expected Answer Quality

**With structured system prompt:**
- Detailed, organized responses
- Clear section headings
- Bullet points and examples
- Professional formatting

**Without (vanilla):**
- Shorter, less structured
- May need follow-up questions

---

## Best Practices

### 1. Start with Defaults

```bash
# Defaults are well-tuned
python chat_stream_long.py
```

### 2. Use Merged Mode for Production

```bash
# Merge once, save, reuse
python chat_stream_long.py --merge
You: /save-merged /path/to/production/model
```

### 3. Tune Parameters Interactively

```bash
# Start default, adjust based on quality
You: /set temp=0.7  # If too random
You: /set temp=1.2  # If too boring
```

### 4. Use Beam Search for Critical Queries

```bash
# For important questions
You: /set beams=3 lp=1.2
You: What are the security implications of...
```

### 5. Monitor VRAM Usage

```bash
# In another terminal
watch -n 1 nvidia-smi
```

---

## Advanced Usage

### Batch Inference (Not Interactive)

For batch processing, see [USAGE.md](USAGE.md) for batch inference examples using the trained model.

---

### Production Deployment

For production deployment (FastAPI, vLLM, Kubernetes), see [USAGE.md](USAGE.md) deployment section.

---

## Summary

| Feature | Command/Flag |
|---------|-------------|
| Basic chat | `python chat_stream_long.py` |
| Faster inference | `--merge` |
| Custom adapter | `--adapter /path/to/adapters` |
| Custom settings | `--temp 0.7 --max-new 512` |
| Adjust on-the-fly | `/set temp=0.7 max_new=512` |
| Save merged model | `/save-merged /path/to/dir` |
| Reset conversation | `/reset` |

---

**Your fine-tuned model is ready to use! Just run `python chat_stream_long.py` and start chatting.**

For more details on training, see [README.md](README.md) and [IMPLEMENTATION.md](IMPLEMENTATION.md).
