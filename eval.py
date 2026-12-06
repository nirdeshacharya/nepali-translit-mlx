"""Score fused models on the held-out chat messages (the test set in FINDINGS.md).

    python eval.py models/nepali-translit-0.5b [other model folders ...]

The test set is every message in sents_05 and later whose Devanagari hashes into the held-out
tenth (generate_dataset.is_held_out). generate_dataset.py never trains on these, so any model
built from this repository's data can be scored on them.
"""
import argparse
import sys
from pathlib import Path

import generate_dataset as g
from server import Transliterator, levenshtein, strip_punct


def held_out(chat_dir: Path, first_batch: int = 5) -> list[tuple[str, str]]:
    pairs = []
    for f in sorted(chat_dir.glob("sents_*.txt")):
        if int(f.name.split("_")[1]) < first_batch:
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if "|||" not in line:
                continue
            r, d = (x.strip() for x in line.split("|||", 1))
            r, d = g.normalize_roman(r), g.normalize_devanagari(d)
            if r and d and g.is_held_out(d):
                pairs.append((r, d))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="fused model folders")
    ap.add_argument("--chat-dir", default=None, help="chat data folder (default: data/gemini if present, else chat_data)")
    ap.add_argument("--show-errors", type=int, default=0, help="print the first N wrong outputs")
    args = ap.parse_args()
    chat_dir = Path(args.chat_dir) if args.chat_dir else g.default_chat_dir()
    test = held_out(chat_dir)
    if not test:
        sys.exit(f"no held-out messages found in {chat_dir}")
    print(f"{len(test)} held-out messages from {chat_dir}")
    for m in args.models:
        t = Transliterator(m)
        t.load()
        t.corrections.words = {}  # judge the model alone, without saved word fixes
        errs = chars = exact = shown = 0
        for rom, ref in test:
            out = t.transliterate(rom, use_cache=False).nepali
            a, b = strip_punct(out), strip_punct(ref)
            errs += levenshtein(a, b)
            chars += len(b)
            exact += a == b
            if a != b and shown < args.show_errors:
                shown += 1
                print(f"   {rom}\n     got  {out}\n     want {ref}")
        print(f"{m}: CER {100 * errs / chars:.1f}%  exact {exact}/{len(test)}")
        t.close()


if __name__ == "__main__":
    main()
