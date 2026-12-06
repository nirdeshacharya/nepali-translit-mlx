"""Hugging Face Space: Romanised Nepali -> Devanagari on a free CPU.

Runs the same v4 model as the MLX version, as standard (bf16) weights with PyTorch, and reuses
the speculative decoding of server.py: a cheap lexicon draft is verified by the model several
tokens per forward pass, so the output is exactly what greedy decoding would give, only faster.

server.py and common.py are copied next to this file when the Space is published
(see space/publish.py in https://github.com/nirdeshacharya/nepali-translit-mlx).
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

# In the Space, server.py and common.py sit next to this file; in the repository, one folder up.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common import build_messages, normalize_roman
from server import DraftBuilder, split_long_line

MODEL_ID = os.environ.get("MODEL_ID", "nirdeshacharya/nepali-translit-0.5b")
DRAFT_K = 10
MAX_INPUT_CHARS = 1000

torch.set_num_threads(max(1, os.cpu_count() or 1))
model_dir = Path(MODEL_ID) if Path(MODEL_ID).is_dir() else Path(snapshot_download(MODEL_ID))
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
drafter = DraftBuilder.from_paths(model_dir / "draft_lexicon.json")
eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
lock = threading.Lock()  # one generation at a time on a 2-vCPU machine


def _propose(out: list[int], draft: list[int], hint: int) -> tuple[list[int], int]:
    """Find the latest generated n-gram in the draft and propose the tokens after it."""
    for n in (3, 2, 1):
        if len(out) < n:
            continue
        pat = out[-n:]
        for start in (hint, 0):
            for i in range(start, len(draft) - n):
                if draft[i:i + n] == pat:
                    j = i + n
                    return draft[j:j + DRAFT_K], j
    return [], hint


@torch.inference_mode()
def generate_line(line: str) -> tuple[str, int, int]:
    ids = tokenizer.apply_chat_template(build_messages(line), add_generation_prompt=True,
                                        tokenize=True, return_dict=False)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    draft = tokenizer.encode(drafter.build(line), add_special_tokens=False)
    max_tokens = min(768, 3 * len(line) + 16)

    res = model(torch.tensor([list(ids)]), use_cache=True)
    cache = res.past_key_values
    tok = int(res.logits[0, -1].argmax())
    out: list[int] = []
    passes, hint = 1, 0
    while len(out) < max_tokens and tok not in eos:
        out.append(tok)
        proposal, hint = _propose(out, draft, hint)
        proposal = proposal[: max(0, max_tokens - len(out))]
        res = model(torch.tensor([[tok] + proposal]), past_key_values=cache, use_cache=True)
        cache = res.past_key_values
        preds = res.logits[0].argmax(-1).tolist()
        passes += 1
        accepted = 0
        while accepted < len(proposal) and preds[accepted] == proposal[accepted] and proposal[accepted] not in eos:
            accepted += 1
        out.extend(proposal[:accepted])
        if len(proposal) > accepted:
            cache.crop(-(len(proposal) - accepted))  # drop the rejected draft tokens
        tok = preds[accepted]
    text = tokenizer.decode(out, skip_special_tokens=True).split("\n", 1)[0].strip()
    return text, len(out), passes


def transliterate(text: str) -> tuple[str, str]:
    text = (text or "")[:MAX_INPUT_CHARS]
    if not text.strip():
        return "", ""
    t0 = time.perf_counter()
    tokens = passes = 0
    lines = []
    with lock:
        for raw in text.splitlines():
            line = normalize_roman(raw)
            if not line:
                lines.append("")
                continue
            pieces = []
            for chunk in split_long_line(line):
                nep, n, p = generate_line(chunk)
                pieces.append(nep)
                tokens += n
                passes += p
            lines.append(" ".join(pieces))
    ms = (time.perf_counter() - t0) * 1000
    return "\n".join(lines), f"{ms:.0f} ms · {tokens} tokens in {passes} model passes"


EXAMPLES = [
    "oe bhai k gardai? bhat khais ta?",
    "timiharu kata ho aile",
    "usle rato saya kinyo re",
    "bro recharge garde na, data sakiyo",
    "assignment ko deadline bholi ho yaar, sakkai chaina",
    "aama le khana khanu bhayo? ma ali dhilo aauchu",
]

if __name__ == "__main__":
    import gradio as gr

    with gr.Blocks(title="Nepalish → Devanagari") as demo:
        gr.Markdown(
            "# Nepalish → देवनागरी\n"
            "Type Nepali the way you text it (`k cha`, `xa`, `bhayo`, English words…) and get Devanagari. "
            "A 0.5B model fine-tuned for chat-style Romanised Nepali; it uses the whole sentence for "
            "context (`ma` → म or -मा). This free CPU demo is slower than running it on a Mac. "
            "[Model](https://huggingface.co/nirdeshacharya/nepali-translit-0.5b-mlx) · "
            "[Code & findings](https://github.com/nirdeshacharya/nepali-translit-mlx)"
        )
        inp = gr.Textbox(label="Romanised Nepali", lines=3, placeholder="k cha bro, bhat khayau?")
        btn = gr.Button("Convert", variant="primary")
        out = gr.Textbox(label="Devanagari", lines=3, buttons=["copy"])
        info = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=inp)
        btn.click(transliterate, inp, [out, info], api_name="transliterate")
        inp.submit(transliterate, inp, [out, info])
    demo.queue(default_concurrency_limit=1).launch()
