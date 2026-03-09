# Implementation Details: LLaMA-3.1 QLoRA Fine-Tuning

## 🏗️ Architecture Overview

This document provides a technical deep dive into the implementation, explaining design decisions, code structure, and advanced features.

---

## 📐 System Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                    Component Hierarchy                          │
└────────────────────────────────────────────────────────────────┘

1. Environment Layer
   ├─ Multiprocessing: Force 'spawn' before any CUDA init
   ├─ Cache Management: HF_HOME, HF_HUB_CACHE, HF_DATASETS_CACHE
   └─ Workspace: Auto-detect writable location

2. Data Layer
   ├─ GCS Sync: Conditional download from cloud storage
   ├─ Dataset Loading: Concatenate multiple JSONL files
   ├─ Filtering: Ensure final turn is assistant
   ├─ Tokenization: LLaMA chat template + label masking
   └─ Splitting: 98% train, 2% eval

3. Model Layer
   ├─ Base Model: LLaMA-3.1-8B-Instruct (4-bit quantized)
   ├─ QLoRA Adapters: r=16, α=32, dropout=0.05
   ├─ Optimization: Fused AdamW + cosine LR schedule
   └─ Gradient Checkpointing: Memory-efficient backprop

4. Training Layer
   ├─ Custom Trainer: LRInjectingTrainer (adds LR to logs)
   ├─ Callbacks: 6 custom callbacks for monitoring/safety
   ├─ Distributed: 2-GPU with automatic device mapping
   └─ Resume Logic: Auto-detect last valid checkpoint

5. Monitoring Layer
   ├─ Console: Real-time table with step/epoch/loss/PPL/LR
   ├─ CSV: All metrics logged to training_log.csv
   ├─ TensorBoard: Optional (disabled in smoke mode)
   └─ GCS Mirror: Periodic sync to cloud storage

6. Safety Layer
   ├─ Signal Handling: SIGTERM/SIGINT → emergency checkpoint
   ├─ State Persistence: trainer_state.json in all checkpoints
   ├─ Best Model Saver: Continuous tracking of eval_loss
   └─ Graceful Shutdown: Save before exit
```

---

## 🔍 Code Walkthrough

### 1. Environment Setup (Lines 1-85)

#### Multiprocessing Configuration

```python
import torch.multiprocessing as mp
cur = mp.get_start_method(allow_none=True)
if cur != "spawn":
    mp.set_start_method("spawn", force=True)
```

**Why spawn?**
- **fork**: Copies parent process memory → CUDA context corruption
- **spawn**: Starts fresh process → No CUDA conflicts
- **Must set BEFORE** any CUDA/torch imports

#### Cache Path Management

```python
os.environ.setdefault("HF_HOME", f"{DATA_MOUNT}/hf")
os.environ.setdefault("HF_HUB_CACHE", f"{DATA_MOUNT}/hf/hub")
os.environ.setdefault("HF_DATASETS_CACHE", f"{DATA_MOUNT}/hf/datasets")
```

**Why custom paths?**
- Default: `~/.cache/huggingface` (often on boot disk, limited space)
- Custom: Large writable partition (e.g., `/var/tmp/llm`)
- Avoids: Disk space errors during model download

#### Writable Workspace Detection

```python
def first_writable(candidates):
    for p in candidates:
        try:
            Path(p).mkdir(parents=True, exist_ok=True)
            t = Path(p)/".write_test"
            t.write_text("ok"); t.unlink()
            return p
        except Exception:
            pass
    raise RuntimeError("No writable location found")
```

**Fallback hierarchy:**
1. `/var/tmp/llm` (large temporary storage)
2. `~/llm` (user home directory)
3. `/tmp/llm` (system temp)
4. `./runspace` (current directory)

---

### 2. GCS Integration (Lines 86-140)

#### Conditional Download

```python
if os.getenv("FETCH_IF_EMPTY", "1") == "1":
    if not dir_nonempty(BASE_MODEL_LOCAL):
        rsync_gcs(BASE_MODEL_GCS, BASE_MODEL_LOCAL)
    else:
        print("[fetch] model present → skip GCS pull")
```

**Idempotent behavior:**
- Only downloads if local directory is empty
- Subsequent runs skip download (faster restarts)
- Override: `export FETCH_IF_EMPTY=0` to skip entirely

#### GCS Rsync Function

```python
def rsync_gcs(src, dst):
    subprocess.run(["gsutil","-m","rsync","-r", src, dst], check=True)
```

**Flags:**
- `-m`: Multi-threaded parallel upload/download
- `-r`: Recursive (entire directory tree)
- `rsync`: Only transfers changed files (efficient)

---

### 3. Data Processing (Lines 141-230)

#### Chat Template Conversion

```python
def _vertex_to_llama_messages(example):
    msgs = []
    for turn in example.get("contents", []):
        role = (turn.get("role","") or "").lower().strip()
        text = _parts_to_text(turn.get("parts", []))
        if role == "user":
            msgs.append({"role":"user","content":text})
        elif role in ("model","assistant"):
            msgs.append({"role":"assistant","content":text})
    return msgs
```

**Format mapping:**
- Input: Vertex AI format (`{"contents": [{"role": "user", "parts": [...]}]}`)
- Output: LLaMA format (`[{"role": "user", "content": "..."}]`)

#### Label Masking for SFT

```python
def format_and_tokenize_supervised(example):
    msgs = _vertex_to_llama_messages(example)
    prefix_messages = msgs[:-1]  # Everything except last assistant turn
    full_messages   = msgs        # Including last assistant turn

    # Tokenize prompt only
    prefix_text = tokenizer.apply_chat_template(prefix_messages, tokenize=False, add_generation_prompt=True)
    # Tokenize prompt + response
    full_text   = tokenizer.apply_chat_template(full_messages,   tokenize=False, add_generation_prompt=False)

    full_enc = tokenizer(full_text, max_length=MAX_LEN, truncation=True, padding="max_length")
    prefix_ids = tokenizer(prefix_text, max_length=MAX_LEN, truncation=True, padding=False)["input_ids"]

    input_ids = full_enc["input_ids"]
    labels    = input_ids.copy()

    # Mask prompt tokens (don't compute loss on these)
    pref_len = min(len(prefix_ids), len(input_ids))
    for i in range(pref_len):
        labels[i] = -100

    # Mask padding tokens
    for i, m in enumerate(full_enc["attention_mask"]):
        if m == 0:
            labels[i] = -100

    full_enc["labels"] = labels
    return full_enc
```

**Key insight:** Supervised fine-tuning only computes loss on the assistant's response, not the prompt.

**Example:**
```
Input:  "User: What is BGP? Assistant: BGP is..."
                  ↑----------↑  ↑-----------------↑
                   masked      loss computed here
Labels: [-100, -100, -100, ...token_ids for "BGP is..."]
```

#### Gradient Accumulation Steps Calculation

```python
BASE_MAX_LEN   = 2048
BASE_GA        = 16
MAX_LEN = TARGET_MAX_LEN  # e.g., 3072
GA = max(1, round(BASE_GA * BASE_MAX_LEN / TARGET_MAX_LEN))
# GA = round(16 * 2048 / 3072) = round(10.67) = 11
```

**Why scale GA?**
- Longer sequences use more VRAM
- Reduce effective batch size by increasing GA
- Maintains similar gradient quality despite memory constraints

---

### 4. Model Initialization (Lines 520-620)

#### 4-Bit Quantization Config

```python
bnb = BitsAndBytesConfig(
    load_in_4bit=True,                    # Use 4-bit precision
    bnb_4bit_quant_type="nf4",           # NormalFloat4 (better than FP4)
    bnb_4bit_compute_dtype=torch.bfloat16, # Compute in bf16, store in 4-bit
    bnb_4bit_use_double_quant=True,      # Quantize quantization constants too
)
```

**Memory savings:**
- FP16: 16 bits/param → 16 GB for 8B model
- 4-bit: 4 bits/param → 4 GB for 8B model
- **75% reduction** in VRAM usage

#### LoRA Configuration

```python
lora = LoraConfig(
    r=16,                      # Rank of low-rank matrices
    lora_alpha=32,             # Scaling factor (usually 2×r)
    lora_dropout=0.05,         # Prevent overfitting
    bias="none",               # Don't train bias terms
    task_type="CAUSAL_LM",
    target_modules=[           # Which layers get LoRA
        "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
        "gate_proj", "up_proj", "down_proj"       # MLP
    ]
)
```

**Parameter count:**
- Base LLaMA-3.1-8B: ~8 billion parameters
- LoRA adapters: ~37 million parameters
- **Only 0.46% of model** is trainable

**LoRA math:**
```
Original: W ∈ ℝ^{d×k}
LoRA:     W' = W + BA, where B ∈ ℝ^{d×r}, A ∈ ℝ^{r×k}
Params:   d×k vs. (d+k)×r
Savings:  For d=k=4096, r=16: 16M vs. 131K (99.2% reduction per layer)
```

#### Attention Implementation

```python
attn_impl = "sdpa"  # Scaled Dot-Product Attention
model = AutoModelForCausalLM.from_pretrained(
    ...,
    attn_implementation=attn_impl,  # "sdpa" | "flash_attention_2" | "eager"
)
```

**Options:**
- `sdpa`: PyTorch native (stable, no extra dependencies)
- `flash_attention_2`: 2-3x faster but requires compilation
- `eager`: Naive implementation (slow, for debugging)

**Why SDPA?**
- No build errors (Flash Attention requires specific CUDA/PyTorch)
- No fork issues (Flash Attention + spawn can conflict)
- Good enough performance for most use cases

---

### 5. Custom Callbacks (Lines 231-490)

#### 5.1 PerplexityCallback

```python
class PerplexityCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and "eval_loss" in metrics:
            metrics["eval_perplexity"] = math.exp(min(50, metrics["eval_loss"]))
```

**Why perplexity?**
- More interpretable than raw loss
- PPL = exp(loss)
- Lower is better (PPL=1 = perfect prediction)
- Cap at exp(50) to prevent overflow

#### 5.2 EnsureTrainerStateCallback

```python
class EnsureTrainerStateCallback(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        self._write_state_json(os.path.join(ckpt_dir, "trainer_state.json"), state)
        self._write_state_json(os.path.join(args.output_dir, "trainer_state.json"), state)
```

**Critical for resuming:**
- HF Trainer sometimes forgets to write `trainer_state.json`
- Without it, resume fails with "checkpoint not found"
- This callback **guarantees** the file exists

**Writes to:**
1. `checkpoint-{step}/trainer_state.json` (per-checkpoint)
2. `{output_dir}/trainer_state.json` (run-level)

#### 5.3 CheckpointOnSignal

```python
class CheckpointOnSignal(TrainerCallback):
    def __init__(self):
        self._shutdown_evt = threading.Event()

    def install(self, local_rank):
        def _handle(signum, frame):
            print(f"Caught {signal.Signals(signum).name} → will save & stop")
            self._shutdown_evt.set()
        signal.signal(signal.SIGTERM, _handle)
        signal.signal(signal.SIGINT, _handle)

    def on_step_end(self, args, state, control, **kwargs):
        if self._shutdown_evt.is_set():
            out = os.path.join(args.output_dir, f"checkpoint-{state.global_step}-interrupt")
            self.trainer.save_model(out)
            control.should_training_stop = True
        return control
```

**Graceful shutdown sequence:**
1. GCP/K8s sends SIGTERM (60s warning before SIGKILL)
2. Signal handler sets `_shutdown_evt`
3. On next step: save emergency checkpoint
4. Stop training loop
5. Exit cleanly

**Why important:**
- Preemptible VMs get terminated with SIGTERM
- Without this: lose all progress since last checkpoint
- With this: resume from exact step where interrupted

#### 5.4 PeriodicEvalBestSaver

```python
class PeriodicEvalBestSaver(TrainerCallback):
    def __init__(self, eval_dataset, every_steps=200, early_eval_steps=(20, 50, 100)):
        self.every_steps = every_steps
        self.early_eval_steps = set(early_eval_steps or ())
        self.best_val = None

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if step > 0 and (step % self.every_steps == 0 or step in self.early_eval_steps):
            control.should_evaluate = True
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        val = metrics[self.metric]  # e.g., eval_loss
        better = (self.best_val is None) or (val < self.best_val)
        if better:
            self.best_val = val
            self.trainer.model.save_pretrained(self.best_dir)
            print(f"New best {self.metric}={val:.4f}. Saved to {self.best_dir}")
```

**Early evaluation strategy:**
- Steps 20, 50, 100: Check if model is learning (early stopping)
- Every 200 steps: Regular evaluation
- Saves best model to `{output_dir}/best/`

**Why early eval?**
- Detect issues early (e.g., diverging loss)
- Stop bad runs before wasting GPU hours
- Get early signal on hyperparameter quality

#### 5.5 GCSMirrorCallback

```python
class GCSMirrorCallback(TrainerCallback):
    def __init__(self, gcs_dst, min_interval_s=900):  # 15 minutes
        self.gcs_dst = gcs_dst
        self.min_interval_s = min_interval_s
        self.last = 0

    def on_save(self, args, state, control, **kwargs):
        now = time.time()
        if now - self.last >= self.min_interval_s:
            self.last = now
            self._sync(args.output_dir)

    def _sync(self, src):
        cmd = f'gsutil -m rsync -r -x "{self.exclude}" "{src}" "{self.gcs_dst}"'
        subprocess.run(shlex.split(cmd), check=False)
```

**Rate limiting:**
- Only syncs every 15 minutes (900 seconds)
- Prevents excessive GCS API calls
- Balances between backup frequency and cost

**Exclusion pattern:**
```python
exclude = r'(^|/)(consolidated\..*\.pth|.*\.tmp|.*\.part)$'
```
- Skips temporary files
- Skips incomplete checkpoints
- Only uploads complete, useful files

---

### 6. Custom Trainer (Lines 580-590)

#### LRInjectingTrainer

```python
class LRInjectingTrainer(HFTrainer):
    def log(self, logs, start_time: float | None = None):
        # Extract current learning rate
        lr_val = None
        if getattr(self, "lr_scheduler", None) is not None:
            last = self.lr_scheduler.get_last_lr()
            if last:
                lr_val = float(last[0])

        # Inject into logs if missing
        if lr_val is not None and logs.get("learning_rate") is None:
            logs["learning_rate"] = lr_val

        return super().log(logs, start_time)
```

**Why needed?**
- HF Trainer sometimes forgets to log LR
- Console/CSV loggers need LR for complete picture
- This guarantees LR is always present

**LR schedule (cosine):**
```
LR
 │
2e-4├─┐
     │  \
     │   \___
     │       \___
     │           \___
1e-4 │               \___
     │                   \___
     └──────────────────────────> Steps
     0                     N_steps
     ↑ warmup (3%)
```

---

### 7. Resume Logic (Lines 491-519)

#### Latest Valid Checkpoint Detection

```python
def latest_valid_checkpoint(root: str) -> str | None:
    cands = []
    for p in root_path.glob(f"{CKPT_PREFIX}-*"):
        m = re.search(rf"{CKPT_PREFIX}-(\d+)", p.name)
        if not m:
            continue
        if (p / TRAINER_STATE_NAME).exists():  # Must have trainer_state.json
            cands.append((int(m.group(1)), p))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])  # Sort by step number
    return str(cands[-1][1])  # Return latest
```

**Validation criteria:**
1. Directory matches `checkpoint-{digits}` pattern
2. Contains `trainer_state.json` file
3. Returns latest (highest step number)

**Example:**
```
OUTPUT_DIR/
├── checkpoint-100/         # Has trainer_state.json ✓
├── checkpoint-200/         # Has trainer_state.json ✓
├── checkpoint-250/         # Has trainer_state.json ✓
└── checkpoint-260-temp/    # Missing trainer_state.json ✗

→ Returns: checkpoint-250
```

---

### 8. Training Arguments (Lines 600-650)

#### Dynamic Argument Filtering

```python
ta_supported = set(inspect.signature(TrainingArguments.__init__).parameters.keys())

tr_args = dict(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,
    # ... many more args ...
)

# Filter to only supported args (transformers version compatibility)
filtered = {k: v for k, v in tr_args.items() if k in ta_supported}
dropped  = sorted(set(tr_args.keys()) - set(filtered.keys()))
if dropped:
    print(f"[warn] Dropping unsupported TrainingArguments keys: {dropped}")
```

**Why?**
- Different HF Transformers versions support different args
- `eval_strategy` (new) vs `evaluation_strategy` (old)
- Script auto-detects and adapts
- Prevents crashes from unsupported arguments

#### Key Training Arguments

```python
per_device_train_batch_size=4,           # Batch size per GPU
gradient_accumulation_steps=11,          # Accumulate 11 batches before update
# Effective batch size = 4 * 11 * 2 GPUs = 88

num_train_epochs=2,                       # 2 full passes through data
learning_rate=2e-4,                       # Initial LR
lr_scheduler_type="cosine",               # LR decay schedule
warmup_ratio=0.03,                        # 3% of steps for warmup

gradient_checkpointing=True,              # Trade compute for memory
gradient_checkpointing_kwargs={"use_reentrant": False},  # New PyTorch API

bf16=True,                                # Use bfloat16 for training
optim="adamw_torch_fused",                # Fused AdamW (faster than default)
weight_decay=0.01,                        # L2 regularization
max_grad_norm=1.0,                        # Gradient clipping

save_strategy="steps",
save_steps=SAVE_STEPS,                    # Save every N steps
eval_strategy="steps",
eval_steps=EVAL_STEPS,                    # Evaluate every N steps
save_total_limit=2,                       # Keep only 2 latest checkpoints

load_best_model_at_end=True,              # Load best model after training
metric_for_best_model="eval_loss",
greater_is_better=False,                  # Lower eval_loss is better
```

---

### 9. Distributed Training (Lines 652-660)

#### Accelerate Launcher

```python
from accelerate import notebook_launcher

nl_kwargs = dict(num_processes=2)  # 2 GPUs
if "start_method" in signature(notebook_launcher).parameters:
    nl_kwargs["start_method"] = "spawn"

notebook_launcher(training_fn, **nl_kwargs)
```

**What it does:**
1. Spawns 2 processes (one per GPU)
2. Each process runs `training_fn()`
3. Accelerate handles:
   - Device placement (`model.to(local_rank)`)
   - Gradient synchronization across GPUs
   - Checkpoint aggregation

#### Inside training_fn

```python
def training_fn():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device_map = {"": local_rank}

    model = AutoModelForCausalLM.from_pretrained(
        ...,
        device_map=device_map  # Place model on this GPU
    )
```

**Rank assignment:**
- Process 0: `LOCAL_RANK=0`, uses GPU 0
- Process 1: `LOCAL_RANK=1`, uses GPU 1

---

## 🧪 Testing & Validation

### Post-Training Verification

```python
for p in sorted(Path(OUTPUT_DIR).glob(f"{CKPT_PREFIX}-*")):
    ts = p / TRAINER_STATE_JSON
    print(f"{p.name}: trainer_state.json = {'OK' if ts.exists() else 'MISSING'}")
```

**Checks:**
- All checkpoints have `trainer_state.json`
- Run-root has `trainer_state.json`
- Confirms resumability

### Inference Test

```python
# Load base model
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_LOCAL, dtype=torch.bfloat16)

# Load LoRA adapters
mdl = PeftModel.from_pretrained(base, f"{OUTPUT_DIR}/best")

# Merge LoRA into base weights
merged = mdl.merge_and_unload()

# Generate
prompt = "Diagnose network issue..."
inputs = tok(prompt, return_tensors="pt").to("cuda")
outputs = merged.generate(**inputs, max_new_tokens=256, temperature=0.7)
print(tok.decode(outputs[0]))
```

**Merge benefits:**
- No PEFT dependency at inference time
- Faster inference (no adapter overhead)
- Can quantize merged model for deployment

---

## 🔬 Advanced Features

### 1. Smoke Test Mode

**Purpose:** Quick validation before expensive full runs

```python
SMOKE = os.getenv("SMOKE", "1") == "1"

if SMOKE:
    TRAIN_MAX = 512      # Only 512 samples
    EVAL_MAX = 32
    SAVE_STEPS = 20      # Save every 20 steps
    EVAL_STEPS = 20
    KILL_AT_STEP = 25    # Inject SIGTERM to test emergency checkpoint
else:
    TRAIN_MAX = 0        # Full dataset
    EVAL_MAX = 0
    SAVE_STEPS = 200
    EVAL_STEPS = 200
    KILL_AT_STEP = 0     # No forced termination
```

**Workflow:**
```bash
# Step 1: Smoke test (5-10 minutes)
export SMOKE=1
python script.py

# Step 2: Verify all features work
# - Data loading ✓
# - Model initialization ✓
# - Training loop ✓
# - Checkpoint saving ✓
# - Emergency checkpoint ✓
# - GCS mirroring ✓

# Step 3: Full run (2-3 hours)
export SMOKE=0
python script.py
```

### 2. SIGTERM Injection

```python
class SigtermInjector(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if self.at_step > 0 and state.global_step >= self.at_step:
            print(f"[test] injecting SIGTERM at step {state.global_step}")
            os.kill(os.getpid(), signal.SIGTERM)
```

**Tests emergency checkpoint:**
- Simulates preemption
- Verifies graceful shutdown works
- Confirms resume capability

### 3. Adaptive Context Length

```python
TARGET_MAX_LEN = int(os.getenv("MAX_LEN", "3072"))
BASE_MAX_LEN   = 2048
BASE_GA        = 16

MAX_LEN = TARGET_MAX_LEN
GA = max(1, round(BASE_GA * BASE_MAX_LEN / TARGET_MAX_LEN))
```

**Scaling table:**

| MAX_LEN | GA  | Effective Batch | VRAM Usage |
|---------|-----|-----------------|------------|
| 2048    | 16  | 4×16×2 = 128    | ~16 GB     |
| 3072    | 11  | 4×11×2 = 88     | ~20 GB     |
| 4096    | 8   | 4×8×2 = 64      | ~24 GB     |

**Trade-off:**
- Longer context → Better quality for long inputs
- Shorter context → Larger effective batch → Faster training

---

## 🐛 Debugging Guide

### Enable Verbose Logging

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Or for specific loggers
transformers_logger = logging.getLogger("transformers")
transformers_logger.setLevel(logging.DEBUG)
```

### Check GPU Usage

```python
print(f"GPU {local_rank}: {torch.cuda.get_device_name(local_rank)}")
print(f"Memory allocated: {torch.cuda.memory_allocated(local_rank)/1e9:.2f} GB")
print(f"Memory reserved: {torch.cuda.memory_reserved(local_rank)/1e9:.2f} GB")
```

### Inspect Model Sharding

```python
print("hf_device_map:", model.hf_device_map)
# Output: {'': 0}  (all modules on GPU 0)

for name, param in model.named_parameters():
    print(f"{name}: device={param.device}, requires_grad={param.requires_grad}")
```

### Verify LoRA Adapter

```python
from peft import get_peft_model_state_dict

adapter_dict = get_peft_model_state_dict(model)
print(f"LoRA parameters: {len(adapter_dict)} tensors")
print(f"Total params: {sum(p.numel() for p in adapter_dict.values()):,}")
```

---

## 📊 Performance Optimization

### 1. Increase Throughput

```python
# Option A: Larger batch size (if VRAM allows)
per_device_train_batch_size = 8  # vs. 4

# Option B: Reduce gradient accumulation
gradient_accumulation_steps = 6  # vs. 11
# Trade-off: smaller effective batch, potentially noisier gradients

# Option C: Longer sequences in one batch (mixed-length batching)
# Requires custom DataCollator
```

### 2. Reduce Memory

```python
# Option A: Use Flash Attention 2
attn_implementation = "flash_attention_2"
# Requires: pip install flash-attn

# Option B: Smaller LoRA rank
r = 8  # vs. 16
# Trade-off: fewer trainable params, potentially lower quality

# Option C: Freeze more layers
# Only train last N layers + LoRA
```

### 3. Faster Convergence

```python
# Option A: Higher learning rate (with caution)
learning_rate = 5e-4  # vs. 2e-4

# Option B: Longer warmup
warmup_ratio = 0.1  # vs. 0.03 (10% warmup helps stability)

# Option C: Better optimizer
optim = "adamw_bnb_8bit"  # vs. "adamw_torch_fused"
# Uses 8-bit optimizer states (saves memory + slight speedup)
```

---

## 🔒 Security & Best Practices

### 1. Secrets Management

```bash
# Never hardcode credentials
# Use environment variables or secret managers

export GCP_PROJECT_ID="your-project"
export GCS_BUCKET="gs://your-bucket"

# Or use Google Secret Manager
gcloud secrets create hf-token --data-file=token.txt
export HF_TOKEN=$(gcloud secrets versions access latest --secret="hf-token")
```

### 2. Data Validation

```python
# Validate JSONL before training
import json

def validate_jsonl(path):
    with open(path) as f:
        for i, line in enumerate(f):
            try:
                obj = json.loads(line)
                assert "contents" in obj, f"Line {i}: missing 'contents'"
                for turn in obj["contents"]:
                    assert "role" in turn, f"Line {i}: missing 'role'"
                    assert "parts" in turn, f"Line {i}: missing 'parts'"
            except Exception as e:
                raise ValueError(f"Invalid JSONL at line {i}: {e}")

validate_jsonl("data/train.jsonl")
```

### 3. Checkpoint Integrity

```python
# Verify checkpoint can be loaded before deleting old ones
def verify_checkpoint(path):
    try:
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_LOCAL)
        model = PeftModel.from_pretrained(base, path)
        return True
    except Exception as e:
        print(f"Checkpoint {path} is corrupted: {e}")
        return False

if verify_checkpoint(latest_ckpt):
    delete_old_checkpoints()
```

---

## 📈 Monitoring & Alerts

### 1. Training Divergence Detection

```python
class DivergenceDetector(TrainerCallback):
    def __init__(self, threshold=5.0):
        self.threshold = threshold
        self.prev_loss = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if "loss" in logs:
            if self.prev_loss and logs["loss"] > self.prev_loss * self.threshold:
                print(f"[ALERT] Loss spike: {self.prev_loss} → {logs['loss']}")
                # Send alert (email, Slack, PagerDuty)
            self.prev_loss = logs["loss"]
```

### 2. GCS Upload Monitoring

```python
class GCSUploadMonitor(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        if self.gcs_sync_enabled:
            start = time.time()
            self._sync(args.output_dir)
            duration = time.time() - start
            print(f"[GCS] Upload took {duration:.1f}s")
            if duration > 300:  # 5 minutes
                print(f"[WARN] Slow GCS upload: {duration:.1f}s")
```

---

## 🎓 Further Reading

- **QLoRA Paper**: [Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)
- **LoRA Paper**: [Hu et al., 2021](https://arxiv.org/abs/2106.09685)
- **LLaMA-3.1**: [Meta AI Blog](https://ai.meta.com/blog/meta-llama-3-1/)
- **PEFT Library**: [Hugging Face Docs](https://huggingface.co/docs/peft)
- **bitsandbytes**: [GitHub](https://github.com/TimDettmers/bitsandbytes)

---

**For more examples and usage patterns, see [USAGE.md](USAGE.md)**
