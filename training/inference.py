"""Generate one answer from an exported adapter, a prompt, and a PNG."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from devkit.inputs import iter_inputs
from scripts.download import HASHES
from .data import CHALLENGE, ROOT, sha256
from .supervision import messages


def development_input(view, scene_id, root=ROOT):
    """Use the adapter's view to select one input archive. Never open the reference ZIP."""
    if view not in CHALLENGE:
        raise ValueError("Development inputs are available for S and GP.")
    name = f"dev/SofaSpace_{view}_Dev100.zip"
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}. Run python scripts/download.py dev.")
    if sha256(path) != HASHES[name]:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    for task_id, prompt, png in iter_inputs(path):
        if task_id == scene_id:
            with Image.open(BytesIO(png)) as image:
                return prompt, image.convert("RGB")
    raise ValueError(f"Unknown {view} development ID: {scene_id}")


def final_text(tokenizer, ids, thinking):
    """Reject truncated generations and retain the final channel verbatim."""
    if not ids or ids[-1] != tokenizer.convert_tokens_to_ids("<|im_end|>"):
        raise ValueError("Incomplete response. No prediction written.")
    text = tokenizer.decode(ids[:-1], skip_special_tokens=False)
    if thinking:
        _, sep, text = text.partition("</think>")
        if not sep:
            raise ValueError("Missing end of reasoning. No prediction written.")
    if not text.strip():
        raise ValueError("Empty answer. No prediction written.")
    return text


@torch.inference_mode()
def generate(model, processor, system, prompt, image, max_tokens, thinking):
    text = processor.apply_chat_template(messages(system, prompt), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=thinking)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    n = inputs["input_ids"].shape[1]
    if n + max_tokens > model.config.text_config.max_position_embeddings:
        raise ValueError("Prompt and generation budget exceed the model context")
    inputs = inputs.to(device=model.device, dtype=model.dtype)
    output = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens, use_cache=True)
    return final_text(processor.tokenizer, output[0, n:].tolist(), thinking)


def predict(cfg, adapter, model_dir, prompt, image, max_tokens, thinking):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The 9B inference example requires a CUDA device with BF16 support")
    source = model_dir or cfg["model"]
    kwargs = {"local_files_only": True} if model_dir else {"revision": cfg["revision"]}
    processor = AutoProcessor.from_pretrained(source, **kwargs)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        source, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa", **kwargs)
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
    return generate(model, processor, cfg["system"], prompt, image, max_tokens, thinking)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=Path, required=True, help="A step directory produced by train_sft")
    p.add_argument("--model-dir", type=Path)
    source_group = p.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--dev-id", help="Use the matching S or GP development input")
    source_group.add_argument("--prompt", type=Path, help="A plain text file or public task.json")
    p.add_argument("--image", type=Path, help="Required with --prompt")
    p.add_argument("--output", type=Path, help="New file. Defaults to predictions/<view>/<id>.txt for --dev-id")
    p.add_argument("--max-new-tokens", type=int, default=32768)
    p.add_argument("--thinking", action="store_true")
    args = p.parse_args()
    if args.max_new_tokens < 1:
        p.error("Provide a positive generation budget")
    if args.dev_id is not None and args.image:
        p.error("--dev-id already supplies the matching image")
    if args.prompt and not (args.image and args.output):
        p.error("--prompt requires --image and --output")
    if not (args.adapter / "sofaspace.json").is_file():
        p.error("Use the step directory from training.train_sft containing sofaspace.json")
    cfg = json.loads((args.adapter / "sofaspace.json").read_text("utf-8"))["config"]
    if args.dev_id is not None:
        try:
            prompt, image = development_input(cfg["view"], args.dev_id)
        except (FileNotFoundError, ValueError) as error:
            p.error(str(error))
        if args.output is None:
            args.output = ROOT / "predictions" / cfg["view"] / f"{args.dev_id}.txt"
    else:
        prompt = args.prompt.read_text("utf-8")
        if args.prompt.suffix == ".json":
            prompt = json.loads(prompt)["prompt"]
        with Image.open(args.image) as im:
            image = im.convert("RGB")
    if args.output.exists():
        p.error(f"File already exists: {args.output}. Choose a new --output path.")
    answer = predict(cfg, args.adapter, args.model_dir, prompt, image, args.max_new_tokens, args.thinking)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        f.write(answer)
    print(f"Saved {cfg['view']} response to {args.output}")


if __name__ == "__main__":
    main()
