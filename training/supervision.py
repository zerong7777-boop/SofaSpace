"""Use the public prompt and image as context. Score only the answer and end token."""
import torch


def messages(system, prompt):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
    ]


def encode(processor, system, example, context_length):
    image = example.image()
    inputs = messages(system, example.prompt)
    reply = {"role": "assistant", "content": [{"type": "text", "text": example.target}]}
    template = processor.apply_chat_template
    prefix = template(inputs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = template(inputs + [reply], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    end = "<|im_end|>"
    if full != prefix + example.target + end + "\n":
        raise ValueError(f"Unexpected chat template for {example.scene_id}")
    data = processor(text=[full], images=[image], return_tensors="pt")
    prompt = processor(text=[prefix], images=[image], return_tensors="pt")
    ids = data["input_ids"][0]
    n = prompt["input_ids"].shape[1]
    if ids.numel() > context_length or n == 0 or not torch.equal(ids[:n], prompt["input_ids"][0]):
        raise ValueError(f"Context overflow or mismatched prefix for {example.scene_id}")
    tok = processor.tokenizer
    ends = (ids[n:] == tok.convert_tokens_to_ids(end)).nonzero().flatten()
    if ends.numel() != 1:
        raise ValueError(f"Expected a single answer terminator for {example.scene_id}")
    stop = n + int(ends[0]) + 1
    if tok.decode(ids[n:stop-1], skip_special_tokens=False) != example.target:
        raise ValueError(f"Target token mismatch for {example.scene_id}")
    labels = torch.full_like(ids, -100)
    labels[n:stop] = ids[n:stop]
    return data, labels
