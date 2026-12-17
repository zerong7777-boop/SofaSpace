"""Check the full training path on CPU with a tiny random Qwen and synthetic tasks."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import PeftModel, get_peft_model_state_dict
from PIL import Image
from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration

from .data import Example, config
from .inference import generate
from .train_sft import attach_lora, train_epoch


def tiny_model(arch):
    torch.manual_seed(11)
    return Qwen3_5ForConditionalGeneration(arch).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Use local processor files and config.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = config("S")
    source = args.model_dir or cfg["model"]
    kwargs = {"local_files_only": True} if args.model_dir else {"revision": cfg["revision"]}
    processor = AutoProcessor.from_pretrained(source, **kwargs)
    arch = Qwen3_5Config.from_pretrained(source, **kwargs)
    arch.text_config.update(dict(
        num_hidden_layers=2, hidden_size=32, intermediate_size=48, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=16, linear_value_head_dim=16, layer_types=["linear_attention", "full_attention"]))
    arch.text_config.rope_parameters.update(partial_rotary_factor=1.0, mrope_section=[2, 3, 3])
    arch.vision_config.update(dict(depth=1, num_heads=2, hidden_size=32, intermediate_size=48,
                                   out_hidden_size=32, num_position_embeddings=64))
    buf = BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, "PNG")
    motion = {"poses": [{"x": x, "y": 2, "theta_deg": 0} for x in (1, 2)]}
    layout = {"free": {"type": "Polygon", "coordinates": [[[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]]]},
              "gates": []}
    targets = {"S": motion, "R": layout, "G": layout, "GP": {"layout": layout, "answer": motion}}
    for view, obj in targets.items():
        cfg = config(view)
        model = attach_lora(tiny_model(arch), cfg)
        initial = {k: p.detach().clone() for k, p in get_peft_model_state_dict(model).items()}
        target = json.dumps(obj, separators=(",", ":"), sort_keys=True)
        example = Example("synthetic", "Return the requested JSON.", buf.getvalue(), target, "0", 1.0)
        with TemporaryDirectory() as tmp:
            dest = train_epoch(model, processor, [example], cfg, Path(tmp))
            weights = get_peft_model_state_dict(model)
            if not any(not torch.equal(p, initial[k]) for k, p in weights.items()):
                raise RuntimeError("No adapter tensors changed")
            restored = PeftModel.from_pretrained(tiny_model(arch), dest, is_trainable=False).eval()
            actual = get_peft_model_state_dict(restored)
            if weights.keys() != actual.keys() or any(not torch.equal(p, actual[k]) for k, p in weights.items()):
                raise RuntimeError("Reloaded adapter differs")
            try:
                generate(restored, processor, cfg["system"], example.prompt, example.image(), 2, False)
            except ValueError as err:
                if not str(err).startswith("Incomplete response"):
                    raise
        print(view, "CPU training, adapter reload and generation passed")


if __name__ == "__main__":
    main()
