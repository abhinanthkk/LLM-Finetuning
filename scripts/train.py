"""Fine-tunes Qwen2.5-1.5B-Instruct with QLoRA on the long-answer QA split and saves the best LoRA adapter,
training log and loss curves (default output: outputs_final/)."""
import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # without it long answers fragment the 4 GB GPU and run out of memory
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT = ROOT / "outputs_final"


def load(split, tok, max_len, data_dir=ROOT / "data/qa/long"):
    """Token ids plus labels: -100 on the prompt (system + question), the answer tokens as targets."""
    rows = []
    for line in open(Path(data_dir) / f"{split}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        p = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
        f = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=True, return_dict=True)["input_ids"]
        assert f[:len(p)] == p, f"prompt is not a prefix of the full example: {r['id']}"
        f = f[:max_len]
        rows.append({"ids": f, "labels": [-100] * len(p) + f[len(p):]})
    return rows


def load_passages(tok, max_len, copies):  # shortcut: windows capped at 96 tokens, the full-vocab logits of longer ones overflow 4 GB
    """Plain-text examples from every chunk (loss on all tokens), cut into windows of at most max_len tokens."""
    rows = []
    for line in open(ROOT / "data/chunks.jsonl", encoding="utf-8"):
        ids, max_len = tok(json.loads(line)["text"])["input_ids"], min(max_len, 96)
        for k in range(0, len(ids), max_len):
            piece = ids[k:k + max_len]
            if len(piece) >= 16:
                rows += [{"ids": piece, "labels": piece}] * copies
    return rows


def batches(rows, size, pad_id, shuffle, rng):
    """Yield padded (input_ids, labels, attention_mask) tensors, `size` examples at a time."""
    order = list(range(len(rows)))
    if shuffle:
        rng.shuffle(order)
    for k in range(0, len(order), size):
        group = [rows[i] for i in order[k:k + size]]
        n = max(len(r["ids"]) for r in group)
        ids = torch.tensor([r["ids"] + [pad_id] * (n - len(r["ids"])) for r in group])
        labels = torch.tensor([r["labels"] + [-100] * (n - len(r["labels"])) for r in group])
        mask = torch.tensor([[1] * len(r["ids"]) + [0] * (n - len(r["ids"])) for r in group])
        yield ids, labels, mask


def answer_loss(model, ids, labels, mask, num_w=None):
    """Mean cross-entropy over answer tokens. Hidden state t predicts token t+1, so shift by one, then project
    only the answer positions through the 151k-token lm_head."""
    inner = model.base_model.model
    h = inner.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    target = labels[:, 1:]
    keep = target != -100
    x, y = h[:, :-1][keep], target[keep]
    w = num_w[y] if num_w is not None else torch.ones(len(y), device=y.device)      # number tokens count more in training
    piece = lambda a, b, c: (F.cross_entropy(inner.lm_head(a).float(), b, reduction="none") * c).sum()
    total = sum(checkpoint(piece, x[k:k + 256], y[k:k + 256], w[k:k + 256], use_reentrant=False) for k in range(0, len(y), 256))
    return total / w.sum()                                 # logits of 256 answer tokens at a time (151k-token vocabulary), recomputed in backward


@torch.no_grad()
def evaluate(model, rows, size, pad_id):
    """Average answer-token loss over a dataset (no gradients), weighted by the number of answer tokens."""
    model.eval()
    total, count = 0.0, 0
    for ids, labels, mask in batches(rows, size, pad_id, False, None):
        n = int((labels[:, 1:] != -100).sum())
        total += answer_loss(model, ids.cuda(), labels.cuda(), mask.cuda()).item() * n
        count += n
    model.train()
    return total / count


def plot(log, path):
    """Draw training loss (raw and 10-step average) and validation loss to a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = [(e["step"], e["train_loss"]) for e in log if "train_loss" in e]
    va = [(e["step"], e["val_loss"]) for e in log if "val_loss" in e]
    plt.figure(figsize=(7, 4))
    plt.plot(*zip(*tr), color="black", alpha=0.25, linewidth=0.8, label="training loss (per batch)")
    k = 10
    if len(tr) > k:
        sm = [(tr[i][0], sum(v for _, v in tr[i - k + 1:i + 1]) / k) for i in range(k - 1, len(tr))]
        plt.plot(*zip(*sm), color="black", label=f"training loss ({k}-step average)")
    if va:
        plt.plot(*zip(*va), "--o", label="validation loss", color="black", markersize=3)
    plt.xlabel("optimizer step")
    plt.ylabel("loss (answer tokens)")
    plt.title("QLoRA fine-tuning: Qwen2.5-1.5B-Instruct on OGMP QA")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)


def main():
    """Load data and the 4-bit model, add LoRA, train with early stopping, save the best adapter, log and curves."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05, help="LoRA dropout")
    ap.add_argument("--passages", type=int, default=0, help="copies of every document chunk added as plain-text examples (0 = none)")
    ap.add_argument("--max-len", type=int, default=256)        # QA examples are at most 195 tokens; 13 long passages get cut
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--patience", type=int, default=4, help="evaluations without improvement before stopping")
    ap.add_argument("--max-steps", type=int, help="stop after N steps (quick check)")
    ap.add_argument("--num-weight", type=float, default=1.0, help="loss weight of tokens that contain a digit (1 = off)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true", help="fp16 with a loss scaler, for GPUs without bf16 (T4, P100); default bf16")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="skip gradient checkpointing: faster, needs about 10 GB at batch 8")
    ap.add_argument("--data", default="data/qa/long", help="folder with train.jsonl and val.jsonl")
    ap.add_argument("--out", default="outputs_final", help="folder for adapter, log and curves")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    global OUT
    OUT = ROOT / args.out
    OUT.mkdir(exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    num_w = None
    if args.num_weight != 1.0:
        n = len(tok)                                          # shortcut: ids above len(tok) never occur as targets
        num_w = torch.tensor([args.num_weight if any(ch.isdigit() for ch in tok.decode([i])) else 1.0 for i in range(n)]).cuda()
    train, val = load("train", tok, args.max_len, ROOT / args.data), load("val", tok, args.max_len, ROOT / args.data)
    if args.passages:
        train += load_passages(tok, args.max_len, args.passages)
    print(f"train {len(train)} examples (incl. passages x{args.passages}), val {len(val)}")

    dt = torch.float16 if args.fp16 else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map={"": 0}, dtype=dt,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt))
    model.config.use_cache = False                     # a KV cache would silently switch off gradient checkpointing
    # not prepare_model_for_kbit_training: it would copy the 151k-token embedding to fp32 (~0.9 GB)
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=args.dropout,
        task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    model.train()

    steps_per_epoch = math.ceil(len(train) / args.batch)
    total = args.max_steps or steps_per_epoch * args.epochs
    warmup = max(1, int(0.03 * total))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup
                                              else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))

    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)      # fp16 gradients underflow without loss scaling; a no-op for bf16
    log, best, bad, step, t0 = [], float("inf"), 0, 0, time.time()
    first_val = evaluate(model, val, args.batch, tok.pad_token_id)
    log.append({"step": 0, "epoch": 0, "val_loss": first_val})
    print(f"step 0: val loss {first_val:.3f} (base model, before training)")
    torch.cuda.reset_peak_memory_stats()
    stop = False
    for epoch in range(1, args.epochs + 1):
        for ids, labels, mask in batches(train, args.batch, tok.pad_token_id, True, rng):
            loss = answer_loss(model, ids.cuda(), labels.cuda(), mask.cuda(), num_w)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()      # update LoRA weights, advance the LR schedule
            step += 1
            entry = {"step": step, "epoch": round(step / steps_per_epoch, 3), "train_loss": loss.item(),
                     "lr": sched.get_last_lr()[0]}
            if step % args.eval_every == 0 or step == total:
                entry["val_loss"] = evaluate(model, val, args.batch, tok.pad_token_id)
                if entry["val_loss"] < best - 1e-4:
                    best, bad = entry["val_loss"], 0
                    model.save_pretrained(OUT / "adapter")       # keep only the best adapter so far
                else:
                    bad += 1
                print(f"step {step}/{total} epoch {entry['epoch']:.2f}: train {loss.item():.3f} val {entry['val_loss']:.3f}"
                      f" (best {best:.3f}) | {time.time() - t0:.0f}s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
                      flush=True)
            log.append(entry)
            if bad >= args.patience:
                print(f"early stop: validation loss has not improved for {args.patience} evaluations")
                stop = True
            if stop or step >= total:
                break
        if stop or step >= total:
            break

    with open(OUT / "train_log.jsonl", "w") as f:
        for e in log:
            f.write(json.dumps(e) + "\n")
    plot(log, OUT / "loss_curves.png")
    print(f"done: {step} steps in {time.time() - t0:.0f}s; best val loss {best:.3f} (base {first_val:.3f}); "
          f"adapter in {(OUT / 'adapter').relative_to(ROOT)}, curves in {(OUT / 'loss_curves.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
