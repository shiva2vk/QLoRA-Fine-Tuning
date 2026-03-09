# Usage Guide: LLaMA-3.1 QLoRA Fine-Tuning

Practical examples and common scenarios for using the fine-tuning pipeline.

---

## 📋 Table of Contents

1. [Basic Usage](#basic-usage)
2. [Data Preparation](#data-preparation)
3. [Training Scenarios](#training-scenarios)
4. [Inference Examples](#inference-examples)
5. [Deployment](#deployment)
6. [Troubleshooting](#troubleshooting)

---

## 🚀 Basic Usage

### Minimal Example

```bash
# 1. Prepare data
mkdir -p data/qa_jsonl
cat > data/qa_jsonl/sample.jsonl << 'EOF'
{"contents":[{"role":"user","parts":[{"text":"What is BGP?"}]},{"role":"assistant","parts":[{"text":"BGP (Border Gateway Protocol) is the routing protocol of the Internet..."}]}]}
{"contents":[{"role":"user","parts":[{"text":"Explain OSPF"}]},{"role":"assistant","parts":[{"text":"OSPF (Open Shortest Path First) is a link-state routing protocol..."}]}]}
EOF

# 2. Run smoke test
export SMOKE=1
python llama31_finetune.py

# 3. Check results
ls -lah /var/tmp/llm/runs/llama31-8b-sft/best/
```

---

## 📝 Data Preparation

### Format 1: Vertex AI Format (Recommended)

```jsonl
{
  "contents": [
    {
      "role": "user",
      "parts": [
        {"text": "Diagnose: Router shows 'BGP neighbor down'"}
      ]
    },
    {
      "role": "assistant",
      "parts": [
        {"text": "Check: 1) Interface status 2) ACLs 3) Neighbor config 4) Network connectivity"}
      ]
    }
  ]
}
```

### Format 2: Multi-Turn Conversations

```jsonl
{
  "contents": [
    {"role": "system", "parts": [{"text": "You are a network expert"}]},
    {"role": "user", "parts": [{"text": "What's wrong with my BGP?"}]},
    {"role": "assistant", "parts": [{"text": "Can you provide show bgp summary?"}]},
    {"role": "user", "parts": [{"text": "BGP router identifier 10.0.0.1, State: Active"}]},
    {"role": "assistant", "parts": [{"text": "BGP is in Active state - check neighbor IP reachability"}]}
  ]
}
```

### Converting from Other Formats

#### From Alpaca Format

```python
import json

def alpaca_to_vertex(alpaca_file, output_file):
    with open(alpaca_file) as f_in, open(output_file, "w") as f_out:
        for line in f_in:
            item = json.loads(line)

            # Build user message
            user_text = item["instruction"]
            if item.get("input"):
                user_text += f"\n\nContext:\n{item['input']}"

            # Convert to Vertex format
            vertex = {
                "contents": [
                    {"role": "user", "parts": [{"text": user_text}]},
                    {"role": "assistant", "parts": [{"text": item["output"]}]}
                ]
            }
            f_out.write(json.dumps(vertex) + "\n")

alpaca_to_vertex("alpaca.jsonl", "vertex.jsonl")
```

#### From ShareGPT Format

```python
def sharegpt_to_vertex(sharegpt_file, output_file):
    with open(sharegpt_file) as f_in, open(output_file, "w") as f_out:
        for line in f_in:
            item = json.loads(line)

            contents = []
            for turn in item["conversations"]:
                role = "user" if turn["from"] == "human" else "assistant"
                contents.append({
                    "role": role,
                    "parts": [{"text": turn["value"]}]
                })

            vertex = {"contents": contents}
            f_out.write(json.dumps(vertex) + "\n")

sharegpt_to_vertex("sharegpt.jsonl", "vertex.jsonl")
```

### Data Quality Checks

```python
import json
from collections import Counter

def analyze_dataset(jsonl_file):
    total = 0
    role_counts = Counter()
    length_stats = []

    with open(jsonl_file) as f:
        for line in f:
            item = json.loads(line)
            total += 1

            for turn in item["contents"]:
                role_counts[turn["role"]] += 1
                text = turn["parts"][0]["text"]
                length_stats.append(len(text.split()))

    print(f"Total examples: {total}")
    print(f"Role distribution: {dict(role_counts)}")
    print(f"Avg tokens per turn: {sum(length_stats)/len(length_stats):.1f}")
    print(f"Max tokens in turn: {max(length_stats)}")
    print(f"Min tokens in turn: {min(length_stats)}")

analyze_dataset("data/qa_jsonl/train.jsonl")
```

**Output:**
```
Total examples: 10925
Role distribution: {'user': 12418, 'assistant': 10925}
Avg tokens per turn: 127.3
Max tokens in turn: 2048
Min tokens in turn: 5
```

---

## 🎯 Training Scenarios

### Scenario 1: Quick Prototyping

**Goal:** Test if your data format works

```bash
export SMOKE=1
export TRAIN_MAX=100
export EVAL_MAX=20
export SAVE_STEPS=10
export EVAL_STEPS=10
export DISABLE_GCS_MIRROR=1

python llama31_finetune.py
```

**Expected time:** 5-10 minutes
**Expected result:** Checkpoints at steps 10, 20, 30, ...

---

### Scenario 2: Small Dataset (< 1K examples)

**Goal:** Fine-tune on limited data

```bash
export SMOKE=0
export SAVE_STEPS=50
export EVAL_STEPS=25
export LOGGING_STEPS=5

# Increase epochs for small datasets
# Edit script: num_train_epochs = 5

python llama31_finetune.py
```

**Tips:**
- More epochs needed (3-5)
- Lower learning rate: `learning_rate=1e-4`
- Higher weight decay: `weight_decay=0.05`

---

### Scenario 3: Large Dataset (100K+ examples)

**Goal:** Full-scale production training

```bash
export SMOKE=0
export SAVE_STEPS=500
export EVAL_STEPS=250
export LOGGING_STEPS=50
export MAX_LEN=4096  # Longer context

python llama31_finetune.py
```

**Optimizations:**
```python
# Edit script
per_device_train_batch_size = 2  # Reduce for longer context
gradient_accumulation_steps = 22  # Increase to maintain effective batch
num_train_epochs = 1  # One epoch may be enough
```

---

### Scenario 4: Multi-Node Training (4+ GPUs)

**Config file:** `accelerate_config.yaml`

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
num_machines: 2
num_processes: 4
gpu_ids: all
mixed_precision: bf16
```

**Launch:**

```bash
accelerate launch \
  --config_file accelerate_config.yaml \
  --main_process_ip=10.0.0.1 \
  --main_process_port=29500 \
  llama31_finetune.py
```

---

### Scenario 5: Continue Training

**Goal:** Resume after interruption

```bash
# Just run normally - auto-resumes
python llama31_finetune.py

# Or specify checkpoint manually
# Edit script: resume_path = "/var/tmp/llm/runs/llama31-8b-sft/checkpoint-250"
```

**Verify resume:**
```bash
# Check trainer_state.json exists
ls /var/tmp/llm/runs/llama31-8b-sft/checkpoint-*/trainer_state.json

# Check logs show correct starting step
# Should see: "Continuing training from checkpoint, will skip to global_step=250"
```

---

### Scenario 6: Domain Adaptation

**Goal:** Adapt from general → specialized domain

```python
# Stage 1: General IT knowledge
BASE_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
DATA_PATH = "data/general_it_qa.jsonl"
OUTPUT_DIR = "/var/tmp/llm/runs/general-it"
# Run training...

# Stage 2: Specialized networking
BASE_MODEL = "/var/tmp/llm/runs/general-it/best"  # Use stage 1 output
DATA_PATH = "data/network_diagnostics.jsonl"
OUTPUT_DIR = "/var/tmp/llm/runs/network-specialist"
# Run training with lower LR: 1e-4
```

---

## 🔮 Inference Examples

### Basic Inference

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load model
base = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Meta-Llama-3.1-8B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base, "/var/tmp/llm/runs/llama31-8b-sft/best")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B-Instruct")

# Prepare prompt
messages = [
    {"role": "user", "content": "What causes BGP flapping?"}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to("cuda")

# Generate
outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.1
)

print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### Batch Inference

```python
def batch_generate(model, tokenizer, prompts, batch_size=4):
    results = []

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i+batch_size]

        # Prepare batch
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True
            )
            for p in batch
        ]

        inputs = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")

        # Generate
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,  # Greedy for consistency
            pad_token_id=tokenizer.pad_token_id
        )

        # Decode
        for output, input_ids in zip(outputs, inputs["input_ids"]):
            response = tokenizer.decode(output[len(input_ids):], skip_special_tokens=True)
            results.append(response)

    return results

prompts = [
    "What is OSPF?",
    "Explain BGP route reflection",
    "How does STP prevent loops?"
]
answers = batch_generate(model, tokenizer, prompts)
```

### Streaming Inference

```python
from transformers import TextIteratorStreamer
import threading

def stream_generate(model, tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")

    streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True)

    generation_kwargs = dict(
        inputs,
        streamer=streamer,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

    thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # Stream output
    for new_text in streamer:
        print(new_text, end="", flush=True)

    thread.join()

stream_generate(model, tokenizer, "Explain how VLAN works")
```

---

## 🚢 Deployment

### Option 1: FastAPI Server

```python
from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

app = FastAPI()

# Load model at startup
@app.on_event("startup")
def load_model():
    global model, tokenizer
    base = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Meta-Llama-3.1-8B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    model = PeftModel.from_pretrained(base, "./best_model")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B-Instruct")

class Query(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7

@app.post("/generate")
def generate(query: Query):
    messages = [{"role": "user", "content": query.prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")

    outputs = model.generate(
        **inputs,
        max_new_tokens=query.max_tokens,
        temperature=query.temperature,
        do_sample=True
    )

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return {"response": response}

# Run: uvicorn server:app --host 0.0.0.0 --port 8000
```

**Test:**
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is BGP?", "max_tokens": 128}'
```

---

### Option 2: vLLM (High Throughput)

```python
from vllm import LLM, SamplingParams

# Merge LoRA first
merged_model_path = "./merged_model"

# Load with vLLM
llm = LLM(
    model=merged_model_path,
    dtype="bfloat16",
    tensor_parallel_size=2,  # 2 GPUs
    max_model_len=4096
)

# Sampling params
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=256
)

# Batch inference
prompts = ["What is BGP?", "Explain OSPF", "How does STP work?"]
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Generated: {output.outputs[0].text}\n")
```

**Performance:**
- vLLM: ~50-100 tokens/sec (batch=32)
- Standard HF: ~10-20 tokens/sec (batch=1)
- **5-10x speedup**

---

### Option 3: Kubernetes Deployment

**Dockerfile:**
```dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y python3-pip
RUN pip3 install transformers peft torch accelerate fastapi uvicorn

COPY server.py /app/server.py
COPY best_model/ /app/best_model/

WORKDIR /app
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Deployment YAML:**
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llama-inference
spec:
  replicas: 2
  selector:
    matchLabels:
      app: llama
  template:
    metadata:
      labels:
        app: llama
    spec:
      containers:
      - name: llama
        image: gcr.io/your-project/llama-server:latest
        resources:
          limits:
            nvidia.com/gpu: 1
        ports:
        - containerPort: 8000
---
apiVersion: v1
kind: Service
metadata:
  name: llama-service
spec:
  selector:
    app: llama
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
```

---

## 🐛 Troubleshooting

### Issue: "CUDA out of memory"

**Solution 1:** Reduce batch size
```python
per_device_train_batch_size = 2  # instead of 4
gradient_accumulation_steps = 22  # instead of 11
```

**Solution 2:** Reduce sequence length
```bash
export MAX_LEN=2048  # instead of 3072
```

**Solution 3:** Use gradient checkpointing
```python
gradient_checkpointing = True  # (already enabled)
```

---

### Issue: "No checkpoint found"

**Diagnosis:**
```bash
# Check if checkpoints exist
ls -la /var/tmp/llm/runs/llama31-8b-sft/checkpoint-*

# Check if trainer_state.json exists
ls /var/tmp/llm/runs/llama31-8b-sft/checkpoint-*/trainer_state.json
```

**Solution:**
- EnsureTrainerStateCallback is included → this shouldn't happen
- If it does: manually create empty file

---

### Issue: "Model quality is poor"

**Diagnosis:**
```bash
# Check training loss trend
cat /var/tmp/llm/runs/llama31-8b-sft/training_log.csv

# Should see decreasing loss:
# step,loss
# 10,1.5
# 20,1.3
# 30,1.1
```

**Solutions:**

1. **More training:**
```python
num_train_epochs = 3  # instead of 2
```

2. **Better learning rate:**
```python
learning_rate = 1e-4  # instead of 2e-4 (for small datasets)
learning_rate = 5e-4  # instead of 2e-4 (for large datasets)
```

3. **Data quality:**
```python
# Check for:
# - Diverse examples
# - Correct formatting
# - No duplicates
# - Balanced distribution
```

---

### Issue: "Training is slow"

**Benchmarks:**
- 2x A100 80GB: ~2.5 min/epoch (10K samples)
- 2x A10 24GB: ~5 min/epoch (10K samples)
- 1x V100 32GB: ~15 min/epoch (10K samples)

**Speed up:**

1. **Use Flash Attention 2:**
```python
pip install flash-attn --no-build-isolation
attn_implementation = "flash_attention_2"
```

2. **Increase batch size:**
```python
per_device_train_batch_size = 8
gradient_accumulation_steps = 6
```

3. **Reduce logging:**
```bash
export LOGGING_STEPS=100  # instead of 10
```

---

## 📊 Expected Results

### Training Metrics

**Good training looks like:**
```
Step   Epoch     Loss    EvalLoss   PPL      LR
10     0.04     2.1234    2.0543    7.79    0.0002
50     0.18     1.5432    1.4876    4.43    0.0002
100    0.37     1.2345    1.1987    3.32    0.0002
200    0.73     0.9876    0.9543    2.60    0.0002
400    1.46     0.7654    0.7432    2.11    0.0001
600    2.19     0.6543    0.6321    1.88    0.0000
```

**Observations:**
- ✅ Loss decreases steadily
- ✅ Eval loss tracks train loss (no huge gap)
- ✅ PPL decreases (lower is better)
- ✅ LR decreases with cosine schedule

**Bad training looks like:**
```
Step   Epoch     Loss    EvalLoss   PPL      LR
10     0.04     2.1234    2.0543    7.79    0.0002
50     0.18     1.5432    1.8765    6.53    0.0002  ← eval worse
100    0.37     1.2345    2.1234    8.35    0.0002  ← eval diverging
200    0.73     0.9876    2.5432   12.73    0.0002  ← overfitting!
```

**Fix:** Increase regularization (dropout, weight decay)

---

## 🎓 Best Practices

### 1. Start Small, Scale Up

```
Iteration 1: 100 samples, smoke test (10 min)
Iteration 2: 1K samples, 1 epoch (30 min)
Iteration 3: 10K samples, 2 epochs (2 hours)
Iteration 4: Full dataset, production (8 hours)
```

### 2. Monitor Continuously

```python
# Set up alerts
# If loss > 2.0 after 100 steps: investigate
# If eval_loss increases 3 epochs in row: stop early
# If GPU util < 80%: increase batch size
```

### 3. Version Everything

```
Model v1.0: 10K samples, 2 epochs, LR=2e-4 → PPL=1.85
Model v1.1: Same + weight_decay=0.05 → PPL=1.72
Model v2.0: 50K samples, 1 epoch, LR=5e-4 → PPL=1.51
```

---

**For technical deep dive, see [IMPLEMENTATION.md](IMPLEMENTATION.md)**
