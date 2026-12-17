"""One independent Qwen3.5 LoRA epoch on a single SofaSpace task view."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, set_seed

from .data import TRAIN, VIEWS, config, load_examples
from .supervision import encode


def attach_lora(base, cfg):
    base.config.use_cache = False
    base.config.text_config.use_cache = False
    targets = [name for name, layer in base.named_modules()
               if isinstance(layer, torch.nn.Linear) and name.startswith("model.language_model.layers.")]
    if not targets:
        raise ValueError("No language-model linear projections found")
    model = get_peft_model(base, LoraConfig(**cfg["lora"], target_modules=targets,
                                          bias="none", task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    tuned = [n for n, p in model.named_parameters() if p.requires_grad]
    if not tuned or any("lora_" not in n or "language_model.layers." not in n for n in tuned):
        raise RuntimeError("Expected trainable language adapters only")
    return model


def answer_loss(base, data, labels, chunk_size=64):
    """Causal token mean. Avoid materializing logits for the full image and prompt."""
    hidden = base.model(**data, use_cache=False).last_hidden_state[0]
    positions = (labels != -100).nonzero().flatten()
    if not positions.numel() or int(positions[0]) == 0:
        raise ValueError("Missing context or answer tokens")
    x = hidden.index_select(0, positions - 1)
    y = labels.index_select(0, positions)

    def loss_part(states, ids):
        return torch.nn.functional.cross_entropy(base.lm_head(states).float(), ids, reduction="sum")

    return sum(checkpoint(loss_part, a, b, use_reentrant=False)
               for a, b in zip(x.split(chunk_size), y.split(chunk_size))) / y.numel()


def save_adapter(model, out, step, cfg, seen, full):
    # Publish the directory only once both adapter files and the run metadata are present.
    dest = out / f"step{step:04d}"
    tmp = out / f".step{step:04d}.tmp"
    tmp.mkdir()
    model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
    meta = dict(config=cfg, step=step, examples=seen, complete_epoch=full)
    (tmp / "sofaspace.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp.rename(dest)
    return dest


def train_epoch(model, processor, examples, cfg, out, save_every=25, max_updates=None):
    base = model.get_base_model()
    device = next(base.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    context_length = base.config.text_config.max_position_embeddings
    accum = cfg["gradient_accumulation"]
    set_seed(cfg["seed"] + 1)
    model.train()
    with (out / "training.jsonl").open("x", encoding="utf-8") as log:
        for step, start in enumerate(range(0, len(examples), accum), 1):
            batch = examples[start:start + accum]
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for ex in batch:
                data, labels = encode(processor, cfg["system"], ex, context_length)
                data = {k: x.to(device, dtype=base.dtype if x.is_floating_point() else x.dtype)
                        for k, x in data.items()}
                autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                            if device.type == "cuda" else nullcontext())
                with autocast:
                    loss = answer_loss(base, data, labels.to(device)) * (ex.weight / len(batch))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss on {ex.scene_id}")
                loss.backward()
                loss_sum += loss.detach().item()
            norm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            seen = start + len(batch)
            record = dict(step=step, examples=seen, loss=loss_sum, gradient_norm=float(norm),
                          ids=[x.scene_id for x in batch])
            print(json.dumps(record), file=log, flush=True)
            print(f"step={step} examples={seen} loss={loss_sum:.5f}", flush=True)
            done = seen == len(examples)
            if step % save_every == 0 or done or step == max_updates:
                dest = save_adapter(model, out, step, cfg, seen, done)
                if done or step == max_updates:
                    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--view", choices=VIEWS, required=True)
    p.add_argument("--train-dir", type=Path, default=TRAIN)
    p.add_argument("--model-dir", type=Path, help="Local copy of Qwen3.5-9B, including its processor")
    p.add_argument("--output", type=Path, required=True, help="A new directory for one adapter run")
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--max-updates", type=int, help="Stop early for a pipeline check")
    args = p.parse_args()
    if args.save_every < 1 or (args.max_updates is not None and args.max_updates < 1):
        p.error("Update counts must be positive")
    if args.output.exists():
        p.error("Choose a new --output directory to preserve previous runs")
    cfg = config(args.view)
    try:
        examples = load_examples(cfg, args.train_dir)
    except (FileNotFoundError, ValueError) as error:
        p.error(str(error))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("Training requires a CUDA device with BF16 support")
    source = args.model_dir or cfg["model"]
    kwargs = {"local_files_only": True} if args.model_dir else {"revision": cfg["revision"]}
    processor = AutoProcessor.from_pretrained(source, **kwargs)
    set_seed(cfg["seed"])
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        source, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa", **kwargs)
    model = attach_lora(base, cfg)
    model.print_trainable_parameters()
    args.output.mkdir(parents=True)
    dest = train_epoch(model, processor, examples, cfg, args.output, args.save_every, args.max_updates)
    print(f"Saved adapter to {dest}")


if __name__ == "__main__":
    main()
