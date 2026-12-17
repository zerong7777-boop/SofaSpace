"""Run an optional local VLM with a chat-completions interface on development PNGs."""
import argparse
from base64 import b64encode
import json
from pathlib import Path
import sys
from urllib.request import HTTPRedirectHandler, Request, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from devkit.inputs import iter_inputs


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("The local inference endpoint redirected the request")


def payload(model, prompt, png, tokens):
    image = "data:image/png;base64," + b64encode(png).decode("ascii")
    return {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "text", "text": prompt}
        ]}],
        "max_tokens": tokens,
        "temperature": 0,
        "stream": False
    }


def complete(data, port):
    request = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    client = build_opener(ProxyHandler({}), LocalOnly())
    with client.open(request, timeout=1200) as response:
        msg = json.load(response)["choices"][0]["message"]
    if not isinstance(msg.get("content"), str):
        raise ValueError("Expected text in choices[0].message.content")
    return msg["content"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B", help="Name served by your local VLM")
    parser.add_argument("--view", choices=["S", "GP"], required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--out", type=Path, default=Path("predictions"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--id", help="One development ID, for example SS3K-DV0001")
    group.add_argument("--all", action="store_true", help="Run the entire selected view")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.max_tokens <= 0:
        parser.error("Invalid port or token limit")
    path = ROOT / "dev" / f"SofaSpace_{args.view}_Dev100.zip"
    if not path.exists():
        parser.error("Download the development archives first with python scripts/download.py dev")
    found = False
    for task_id, prompt, png in iter_inputs(path):
        if args.id and task_id != args.id:
            continue
        found = True
        output = args.out / args.view / (task_id + ".txt")
        if output.exists():
            print("Already saved", output)
            continue
        text = complete(payload(args.model, prompt, png, args.max_tokens), args.port)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="") as f:
            f.write(text)
        print("Saved", output)
    if not found:
        parser.error("Unknown development ID")


if __name__ == "__main__":
    main()
