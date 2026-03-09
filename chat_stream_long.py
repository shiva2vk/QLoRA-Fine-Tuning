#!/usr/bin/env python3
import os
import argparse
from pathlib import Path
import threading
import sys
import gc

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TextIteratorStreamer,
    StoppingCriteria,
    StoppingCriteriaList,
)

# ---------- Colors (fixed: Assistant=magenta, You=cyan) ----------
try:
    from colorama import init as colorama_init, Fore, Style
    colorama_init(autoreset=True)

    def _colorize(label: str, fore: str) -> str:
        # Don’t emit ANSI when stdout isn’t a TTY (e.g., logs)
        if not sys.stdout.isatty():
            return label
        return f"{Style.BRIGHT}{fore}{label}{Style.RESET_ALL}"
except Exception:
    class _No:
        def __getattr__(self, k): return ""
    Fore = Style = _No()  # type: ignore
    def _colorize(label: str, fore: str) -> str:  # type: ignore
        return label

ASSIST_LBL = _colorize("Assistant:", Fore.MAGENTA)
YOU_LBL    = _colorize("You: ",      Fore.CYAN)

# ---------- Default paths ----------
DEF_BASE   = os.getenv("BASE_MODEL_LOCAL", "/var/tmp/llm/models/llama31-8b")
DEF_OUT    = os.getenv("OUTPUT_DIR",       "/var/tmp/llm/runs/llama31-8b-sft")
DEF_ADAPT  = str(Path(DEF_OUT, "best")) if Path(DEF_OUT, "best").exists() else DEF_OUT
DEF_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DEF_DTYPE  = "bfloat16" if torch.cuda.is_available() else "float32"   # good for A100
DEF_ATTN   = os.getenv("ATTN_IMPL", "sdpa")  # "sdpa" (stable) or "flash_attention_2"

# ---------- Structured-long default system prompt ----------
DEFAULT_STRUCTURED_SYS = (
    "You are a precise, helpful assistant. ALWAYS answer in a structured, long form with clear section "
    "headings and concise bullets. Use this layout when relevant:\n"
    "1) Overview\n"
    "2) Step-by-step / How it works\n"
    "3) Examples (with realistic details)\n"
    "4) Best practices & caveats\n"
    "5) Next steps / actionable checklist\n"
    "Prefer short paragraphs and bullet lists. Include code blocks or tables if helpful. "
    "Avoid fluff, hedging, and repetition."
)

# ---------- Anti chain-of-thought guardrail ----------
ANTI_COT_GUARD = (
    "Never reveal your reasoning or analysis. Do NOT include sections named "
    "'Steps', 'Reasoning', 'Thought process', 'Chain-of-thought', or 'Let's think'. "
    "Provide only the final answer with headings and bullet points. If asked to show reasoning, "
    "politely say you can offer a concise summary instead."
)

# ---------- Argparse ----------
def parse_args():
    ap = argparse.ArgumentParser("Interactive LoRA inference (single GPU) with streaming")
    ap.add_argument("--base",   default=DEF_BASE,   help="Path to base model")
    ap.add_argument("--adapter",default=DEF_ADAPT,  help="Path to LoRA adapter folder (with adapter_config.json)")
    ap.add_argument("--merge",  action="store_true", help="Merge LoRA into base weights at load time")
    ap.add_argument("--device", default=DEF_DEVICE, help="cuda:0 | cpu")
    ap.add_argument("--dtype",  default=DEF_DTYPE,  choices=["float32","float16","bfloat16"])
    ap.add_argument("--attn",   default=DEF_ATTN,   choices=["sdpa","flash_attention_2"])

    # Structured long by default; override via --system "" or at runtime with /system
    ap.add_argument("--system", default=DEFAULT_STRUCTURED_SYS, help="System message (default enforces structured long answers)")

    # Generation knobs (defaults tuned for longer, richer outputs)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--min-new-tokens", type=int, default=220)
    ap.add_argument("--temperature",    type=float, default=0.9)
    ap.add_argument("--top-p",          type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--num-beams", type=int, default=1, help=">1 enables beam search (less creative, often longer/safer)")
    ap.add_argument("--length-penalty", type=float, default=1.0, help="Beam search length bias; >1.0 favors longer")
    return ap.parse_args()

def map_dtype(name: str):
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]

# ---------- Helpers ----------
def clear_cuda_cache():
    try:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()

def build_bad_words_ids(tokenizer):
    phrases = [
        "Steps:", "Reasoning:", "Thought process:", "Chain-of-thought:",
        "Let's think", "Let’s think", "Analysis:"
    ]
    bad = []
    for p in phrases:
        ids = tokenizer(p, add_special_tokens=False).input_ids
        if ids:
            bad.append(ids)
    return bad

class StopOnPhrases(StoppingCriteria):
    def __init__(self, tokenizer, phrases, window=96):
        self.tok = tokenizer
        self.phrases = phrases
        self.window = window
    def __call__(self, input_ids, scores, **kwargs):
        try:
            seq = input_ids[0][-self.window:]
            text = self.tok.decode(seq, skip_special_tokens=True)
            return any(p in text for p in self.phrases)
        except Exception:
            return False

def sanitize_output(text: str) -> str:
    low = text.lower()
    for marker in ("steps:", "reasoning:", "thought process:", "chain-of-thought:", "analysis:"):
        idx = low.find(marker)
        if idx != -1:
            return text[:idx].rstrip()
    return text

# ---------- Loading ----------
def load_tokenizer(base_path: str):
    tok = AutoTokenizer.from_pretrained(base_path, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok

def load_model(base_path: str, adapter_path: str, merge: bool, attn_impl: str, device: str, dtype):
    """
    Load base on CPU, attach LoRA on CPU to avoid GPU spikes, then move to target device.
    """
    clear_cuda_cache()

    # Keep base on CPU first
    kwargs = dict(trust_remote_code=True, dtype=dtype, device_map="cpu", low_cpu_mem_usage=True)

    # attn_implementation is available on recent transformers; fall back if not
    try:
        model = AutoModelForCausalLM.from_pretrained(base_path, attn_implementation=attn_impl, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(base_path, **kwargs)

    # Attach LoRA (expect adapter_config.json present)
    adapter_cfg = Path(adapter_path, "adapter_config.json")
    if not adapter_cfg.exists():
        raise FileNotFoundError(
            f"adapter_config.json not found in '{adapter_path}'. "
            "Pass --adapter to the folder with your trained LoRA (e.g. runs/llama31-8b-sft/best)."
        )
    from peft import PeftModel
    peft_model = PeftModel.from_pretrained(model, adapter_path)

    if merge:
        model = peft_model.merge_and_unload()
    else:
        model = peft_model

    # Now move to the chosen device
    clear_cuda_cache()
    model.to(device).eval()

    # Enable cache for faster generation
    try:
        model.config.use_cache = True
    except Exception:
        pass

    # Ensure generation has pad/eos set
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and getattr(gen_cfg, "pad_token_id", None) is None:
        gen_cfg.pad_token_id = model.config.eos_token_id
    return model

def render_messages(tokenizer, messages):
    # Uses the model’s chat template
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

# ---------- Streaming generation ----------
@torch.inference_mode()
def stream_reply(model, tokenizer, messages, device, gen):
    # Keep min<=max
    max_new = int(gen["max_new_tokens"])
    min_new = int(gen["min_new_tokens"])
    if min_new > max_new:
        min_new = max_new // 2

    prompt = render_messages(tokenizer, messages)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    bad_ids = build_bad_words_ids(tokenizer)
    stoppers = StoppingCriteriaList([
        StopOnPhrases(tokenizer, ["Steps:", "Reasoning:", "Thought process:", "Let's think", "Let’s think", "Analysis:"])
    ])

    do_sample = (gen["num_beams"] == 1)
    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new,
        min_new_tokens=min_new,
        do_sample=do_sample,
        temperature=gen["temperature"] if do_sample else None,
        top_p=gen["top_p"] if do_sample else None,
        num_beams=gen["num_beams"],
        length_penalty=gen["length_penalty"],
        repetition_penalty=gen["repetition_penalty"],
        no_repeat_ngram_size=4,
        bad_words_ids=bad_ids if bad_ids else None,
        stopping_criteria=stoppers,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        streamer=streamer,
    )
    # Drop any None-valued keys to avoid HF complaining
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

    # Kick off generation in a background thread so we can print tokens live
    t = threading.Thread(target=model.generate, kwargs=gen_kwargs)
    t.start()

    # Print assistant label once, then stream tokens
    print(f"\n{ASSIST_LBL} ", end="", flush=True)
    reply_text = ""
    for token_text in streamer:
        print(token_text, end="", flush=True)
        reply_text += token_text
    print()  # newline after the stream finishes
    return sanitize_output(reply_text.strip())

HELP = """\
Commands:
  /reset                 Clear the conversation history
  /system <text>         Set/replace the system message
  /params                Show current generation params
  /set temp=<v> top_p=<v> max_new=<n> min_new=<n> rep=<v> beams=<n> lp=<v>
  /save-merged <DIR>     Save current MERGED weights to DIR (works only if --merge was used)
  /quit                  Exit
"""

def main():
    args = parse_args()
    device = args.device
    dtype  = map_dtype(args.dtype)

    # perf niceties
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass

    print(f"[info] base={args.base}")
    print(f"[info] adapter={args.adapter}  merged={args.merge}")
    print(f"[info] device={device} dtype={dtype} attn={args.attn}")

    tok = load_tokenizer(args.base)
    model = load_model(args.base, args.adapter, args.merge, args.attn, device, dtype)

    # Conversation state
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    # Always append anti-CoT guardrail
    messages.append({"role": "system", "content": ANTI_COT_GUARD})

    gen = {
        "max_new_tokens": args.max_new_tokens,
        "min_new_tokens": args.min_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
        "num_beams": args.num_beams,
        "length_penalty": args.length_penalty,
    }

    print("\n--- Interactive chat ---")
    print("Type your message. Use /help for commands. Ctrl+C to quit.\n")
    print(HELP)

    # Simple REPL
    while True:
        try:
            user = input(YOU_LBL).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[bye]")
            break

        if not user:
            continue

        if user.startswith("/"):
            if user == "/help":
                print(HELP); continue
            if user == "/quit":
                print("[bye]"); break
            if user == "/reset":
                messages = []
                if args.system:
                    messages.append({"role": "system", "content": args.system})
                messages.append({"role": "system", "content": ANTI_COT_GUARD})
                print("[ok] history cleared."); continue
            if user.startswith("/system"):
                new_sys = user[len("/system"):].strip()
                messages = [m for m in messages if m["role"] != "system"]
                if new_sys:
                    messages.insert(0, {"role": "system", "content": new_sys})
                    print("[ok] system message set.")
                else:
                    print("[ok] system message cleared.")
                # Keep guardrail
                messages.append({"role": "system", "content": ANTI_COT_GUARD})
                continue
            if user == "/params":
                print(
                    "[params] "
                    f"max_new_tokens={gen['max_new_tokens']}  min_new_tokens={gen['min_new_tokens']}  "
                    f"temperature={gen['temperature']}  top_p={gen['top_p']}  rep={gen['repetition_penalty']}  "
                    f"num_beams={gen['num_beams']}  length_penalty={gen['length_penalty']}"
                )
                continue
            if user.startswith("/set"):
                # Example: /set temp=0.8 top_p=0.95 max_new=1024 min_new=300 rep=1.05 beams=1 lp=1.0
                rest = user[len("/set"):].strip()
                parts = rest.split()
                for p in parts:
                    if "=" not in p: continue
                    k,v = p.split("=",1)
                    k = k.strip().lower(); v = v.strip()
                    if   k in ("temp","temperature"):         gen["temperature"] = float(v)
                    elif k in ("top_p","topp"):               gen["top_p"] = float(v)
                    elif k in ("max_new","max_new_tokens"):   gen["max_new_tokens"] = int(v)
                    elif k in ("min_new","min_new_tokens"):   gen["min_new_tokens"] = int(v)
                    elif k in ("rep","repetition_penalty"):   gen["repetition_penalty"] = float(v)
                    elif k in ("beams","num_beams"):          gen["num_beams"] = int(v)
                    elif k in ("lp","length_penalty"):        gen["length_penalty"] = float(v)
                print("[ok] updated:", gen)
                continue
            if user.startswith("/save-merged"):
                if not args.merge:
                    print("[warn] You must start with --merge to save merged weights.")
                else:
                    target = user[len("/save-merged"):].strip()
                    if not target:
                        print("[err] Usage: /save-merged /path/to/dir")
                    else:
                        Path(target).mkdir(parents=True, exist_ok=True)
                        print(f"[info] saving merged model to: {target} ...")
                        model.save_pretrained(target, safe_serialization=True)
                        tok.save_pretrained(target)
                        print("[ok] saved.")
                continue

            print("[err] unknown command. Try /help")
            continue

        # Normal chat turn
        messages.append({"role":"user","content":user})
        try:
            reply = stream_reply(model, tok, messages, device, gen)
        except torch.cuda.OutOfMemoryError:
            print("\n[err] CUDA OOM during generation; lowering max tokens and retrying…")
            gen["max_new_tokens"] = max(256, gen["max_new_tokens"] // 2)
            gen["min_new_tokens"] = min(gen["min_new_tokens"], gen["max_new_tokens"] // 2)
            clear_cuda_cache()
            try:
                reply = stream_reply(model, tok, messages, device, gen)
            except Exception as e:
                print(f"[err] generation failed again: {e}")
                messages.pop()
                continue
        except Exception as e:
            print(f"[err] generation failed: {e}")
            messages.pop()
            continue

        messages.append({"role":"assistant","content":reply})

if __name__ == "__main__":
    main()

