#!/usr/bin/env python3
"""Warm local daemon: Romanized Nepali -> Devanagari with a fused MLX model.

  python server.py                      # serve on 127.0.0.1:8765
  python server.py --uds /tmp/np.sock   # serve on a Unix domain socket
  python server.py --benchmark          # latency/accuracy benchmark, no server
  python server.py --text "k cha bro"   # one-off conversion

API
  POST /transliterate        {"text": "..."} -> {"nepali": "...", "latency_ms": ..., ...}
  POST /transliterate/plain  raw UTF-8 text body -> raw UTF-8 Devanagari (for shell scripts)
  GET  /health
  GET  /                     small web page (for phones, e.g. through ./tunnel.sh)

Remote access: set NEPALI_TOKEN (or create .nepali_token, which ./tunnel.sh does). Requests from
this Mac (loopback, not via a tunnel) need no key; everything else must send the key as
"Authorization: Bearer <key>", "X-Api-Key: <key>" or "?key=<key>".
"""

import argparse
import asyncio
import hmac
import json
import os
import re
import statistics
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from common import build_messages, normalize_roman

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = os.environ.get("NEPALI_MODEL", str(ROOT / "models" / "nepali-translit-0.5b"))
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_INPUT_CHARS = 4000
TOKEN_FILE = ROOT / ".nepali_token"
# Headers a tunnel or reverse proxy adds; their presence means the request is not from this Mac.
_PROXY_HEADERS = ("cf-ray", "cf-connecting-ip", "x-forwarded-for", "x-real-ip", "forwarded")


CORRECTIONS_FILE = ROOT / "data" / "corrections.txt"     # "roman ||| corrected devanagari" (used in training)
OVERRIDES_FILE = ROOT / "data" / "word_overrides.txt"    # "roman | devanagari" (applied instantly)
_ROMAN_TOKEN_RE = re.compile(r"[a-z0-9']+")
_TRAIL_PUNCT_RE = re.compile(r"^(.*?)([।॥?!,.;:…\"'()]*)$")


# Romanised words that map to different Devanagari words depending on context.
AMBIGUOUS_ROMAN = frozenset({"ma", "ho", "saya", "pani", "k", "ta", "na", "la", "hai", "ni", "ra"})


def _split_punct(word: str) -> tuple[str, str]:
    m = _TRAIL_PUNCT_RE.match(word)
    return (m.group(1), m.group(2)) if m else (word, "")


class Corrections:
    """User fixes: whole-message corrections for retraining, word overrides applied instantly.

    A word override replaces the model's word only when the romanised line and the output have
    the same number of words (so the alignment is certain); otherwise the line is left alone.
    """

    def __init__(self, corrections_file: Path = CORRECTIONS_FILE, overrides_file: Path = OVERRIDES_FILE):
        self.corrections_file = corrections_file
        self.overrides_file = overrides_file
        self.words: dict[str, str] = {}
        self._lock = threading.Lock()
        if overrides_file.is_file():
            for line in overrides_file.read_text(encoding="utf-8").splitlines():
                if "|" in line and not line.lstrip().startswith("#"):
                    rom, dev = (x.strip() for x in line.split("|", 1))
                    if rom and dev:
                        self.words[rom.lower()] = dev

    def apply(self, roman_line: str, nepali_line: str) -> str:
        if not self.words:
            return nepali_line
        rws = _ROMAN_TOKEN_RE.findall(roman_line.lower())
        nws = nepali_line.split()
        if len(rws) != len(nws) or not any(r in self.words for r in rws):
            return nepali_line
        out = []
        for r, n in zip(rws, nws):
            if r in self.words:
                _, punct = _split_punct(n)
                out.append(self.words[r] + punct)
            else:
                out.append(n)
        return " ".join(out)

    def add(self, roman: str, model_out: str, fixed: str) -> list[tuple[str, str]]:
        """Save a corrected message; learn word overrides where the alignment is clear."""
        # One record per line, and keep the "|" separators unambiguous.
        roman = normalize_roman(" ".join(roman.split())).replace("|", " ")
        fixed = " ".join(fixed.replace("|", " ").split())
        learned: list[tuple[str, str]] = []
        rws = _ROMAN_TOKEN_RE.findall(roman)
        fws = [_split_punct(w)[0] for w in fixed.split()]
        mws = [_split_punct(w)[0] for w in model_out.split()]
        # Learn a word only when roman, model output and fix line up word for word, so we
        # know exactly which word was wrong. Context-dependent words (ma = म / -मा) are never
        # pinned globally; the whole message still goes to corrections.txt for training.
        if len(rws) == len(fws) == len(mws):
            for r, f, m in zip(rws, fws, mws):
                if f and f != m and r not in AMBIGUOUS_ROMAN and self.words.get(r) != f:
                    learned.append((r, f))
        with self._lock:
            self.corrections_file.parent.mkdir(parents=True, exist_ok=True)
            with self.corrections_file.open("a", encoding="utf-8") as fh:
                fh.write(f"{roman} ||| {fixed}\n")
            if learned:
                for r, f in learned:
                    self.words[r] = f
                with self.overrides_file.open("w", encoding="utf-8") as fh:
                    fh.write("# roman | devanagari  (edit freely; restart the server to reload)\n")
                    for r in sorted(self.words):
                        fh.write(f"{r} | {self.words[r]}\n")
        return learned


def load_token() -> str | None:
    tok = os.environ.get("NEPALI_TOKEN", "").strip()
    if not tok and TOKEN_FILE.is_file():
        tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
    return tok or None


WEB_PAGE = """<!doctype html>
<html lang="ne"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nepali transliterate</title>
<style>
 :root{color-scheme:light dark;--b:#8884}
 body{font:17px/1.5 -apple-system,system-ui,sans-serif;max-width:640px;margin:0 auto;padding:16px}
 h1{font-size:20px;margin:0 0 12px}
 textarea{width:100%;box-sizing:border-box;font:inherit;padding:10px;border:1px solid var(--b);border-radius:10px;min-height:110px}
 #out{white-space:pre-wrap;font-size:21px;min-height:60px;padding:10px;border:1px solid var(--b);border-radius:10px;margin-top:10px}
 .row{display:flex;gap:8px;margin-top:10px;align-items:center;flex-wrap:wrap}
 button{font:inherit;padding:8px 16px;border-radius:10px;border:1px solid var(--b);cursor:pointer}
 #go{background:#2563eb;color:#fff;border:0}
 small{opacity:.65} #key{font:inherit;padding:6px;border:1px solid var(--b);border-radius:8px;flex:1;min-width:0}
 #keyrow{display:none} #fix{background:#16a34a;color:#fff;border:0} #out:focus{outline:2px solid #2563eb55}
</style></head><body>
<h1>Romanised Nepali &rarr; देवनागरी</h1>
<textarea id="in" placeholder="k cha khabar? bhat khayau?" autocapitalize="off" autocorrect="off" spellcheck="false"></textarea>
<div class="row"><button id="go">Convert</button><button id="copy">Copy</button><small id="st"></small></div>
<div id="out" contenteditable="true" spellcheck="false"></div>
<div class="row"><button id="fix" style="display:none">Save fix</button><small id="hint">Wrong word? Tap the result, correct it, then press Save fix.</small></div>
<div class="row" id="keyrow"><input id="key" type="password" placeholder="access key" autocomplete="off"><button id="savekey">Save key</button></div>
<script>
const $=id=>document.getElementById(id);
const m=location.hash.match(/key=([^&]+)/);
if(m){localStorage.setItem("npkey",decodeURIComponent(m[1]));history.replaceState(null,"",location.pathname);}
let key=localStorage.getItem("npkey")||"", timer=null, seq=0, lastRoman="", lastOut="";
function askKey(msg){$("keyrow").style.display="flex";$("st").textContent=msg;}
$("savekey").onclick=()=>{key=$("key").value.trim();localStorage.setItem("npkey",key);$("keyrow").style.display="none";run();};
async function run(){
  const text=$("in").value; if(!text.trim()){$("out").textContent="";return;}
  const my=++seq; $("st").textContent="…";
  try{
    const r=await fetch("transliterate",{method:"POST",headers:{"Content-Type":"application/json","X-Api-Key":key},body:JSON.stringify({text})});
    if(my!==seq)return;
    if(r.status===401){askKey("Enter the access key printed by tunnel.sh");return;}
    if(!r.ok){$("st").textContent="error "+r.status;return;}
    const j=await r.json(); lastRoman=text; lastOut=j.nepali; $("out").textContent=j.nepali; $("fix").style.display="none";
    $("st").textContent=Math.round(j.latency_ms)+" ms";
  }catch(e){if(my===seq)$("st").textContent="server not reachable";}
}
$("go").onclick=run;
$("out").addEventListener("input",()=>{const t=$("out").innerText.trim(); $("fix").style.display=(lastOut&&t&&t!==lastOut.trim())?"inline-block":"none";});
$("fix").onclick=async()=>{
  const fixed=$("out").innerText.trim(); if(!fixed||!lastRoman)return;
  try{
    const r=await fetch("correct",{method:"POST",headers:{"Content-Type":"application/json","X-Api-Key":key},body:JSON.stringify({roman:lastRoman,model:lastOut,fixed})});
    if(r.status===401){askKey("Enter the access key printed by tunnel.sh");return;}
    if(!r.ok){$("st").textContent="could not save ("+r.status+")";return;}
    const j=await r.json(); lastOut=fixed; $("fix").style.display="none";
    $("st").textContent=j.learned.length?"saved, learned: "+j.learned.map(x=>x.roman+" → "+x.nepali).join(", "):"saved for the next training run";
  }catch(e){$("st").textContent="server not reachable";}
};
$("in").addEventListener("input",()=>{clearTimeout(timer);timer=setTimeout(run,450);});
$("copy").onclick=async()=>{try{await navigator.clipboard.writeText($("out").textContent);$("st").textContent="copied";}catch(e){$("st").textContent="copy failed";}};
</script></body></html>
"""

WARMUP_TEXTS = [
    "oe bhai k gardai? bhat khais ta?",
    "ma aile office ma chu, pachi phone garchu hai",
]

# (romanised input, reference Devanagari) - deliberately ambiguous / slangy.
BENCHMARK_CASES: list[tuple[str, str]] = [
    ("oe bhai k gardai? bhat khais ta?",
     "ओए भाइ, के गर्दै? भात खाइस् त?"),
    ("k re asti maile talai saya rupya dinuthyo",
     "के रे, अस्ति मैले तँलाई सय रुपैयाँ दिनुथियो।"),
    ("ma talai aile esewa handinchu hai ta... la ta moj gar..",
     "म तँलाई अहिले ई-सेवा हान्दिन्छु है त... ल त मोज गर।"),
    ("esso basnu parni barasinghe sahit kaile ho ta",
     "यसो बस्नुपर्ने बाह्रसिङ्गे सहित कहिले हो त?"),
    ("timiharu aile kata ho? ma ghar ma chu",
     "तिमीहरू अहिले कता हौ? म घरमा छु।"),
    ("usle rato saya kinyo re, kasto ramro xa",
     "उसले रातो साया किन्यो रे, कस्तो राम्रो छ।"),
    ("dai ekxin parkhinu na, ma aaudai chu",
     "दाइ, एकछिन पर्खिनु न, म आउँदैछु।"),
    ("k ho yo? malai ta kei thaha chaina yaar",
     "के हो यो? मलाई त केही थाहा छैन यार।"),
    ("bholi office janu parxa, mobile ma balance pani xaina",
     "भोलि अफिस जानु पर्छ, मोबाइलमा ब्यालेन्स पनि छैन।"),
    ("maile astinai achi khako bhaneko talai maile birseko chaina bujhis ma talai choddina pakh muji",
     "मैले अस्ति नै आची खाको भनेको तँलाई मैले बिर्सेको छैन, बुझिस्? म तँलाई छोड्दिन, पख् मुजी।"),
    ("oe bhai k gardai? bhat khais ta? k re asti maile talai saya rupya dinuthyo "
     "ma talai aile esewa handinchu hai ta... la ta moj gar.. esso basnu parni "
     "barasinghe sahit kaile ho ta",
     "ओए भाइ, के गर्दै? भात खाइस् त? के रे, अस्ति मैले तँलाई सय रुपैयाँ दिनुथियो, "
     "म तँलाई अहिले ई-सेवा हान्दिन्छु है त... ल त मोज गर। यसो बस्नुपर्ने बाह्रसिङ्गे "
     "सहित कहिले हो त?"),
]


@dataclass
class Result:
    nepali: str
    latency_ms: float
    prompt_tokens: int
    generation_tokens: int
    forward_passes: int = 0
    cached: bool = False


class DraftBuilder:
    """Cheap word-level Roman -> Devanagari guess used as the speculative draft.

    Known words come from draft_lexicon.json (built by generate_dataset.py from
    aligned training pairs); unknown words go through indic-transliteration's
    ITRANS decoder after mapping casual spellings onto ITRANS. The draft only
    has to be *often* right: the model verifies every drafted token.
    """

    _ITRANS_REWRITES = (("chh", "Ch"), ("x", "Ch"), ("aa", "A"), ("ee", "I"), ("oo", "U"),
                        ("w", "v"), ("f", "ph"), ("q", "k"), ("z", "j"))

    def __init__(self, lexicon: dict[str, str]):
        self.lexicon = lexicon
        try:
            from indic_transliteration import sanscript
            from indic_transliteration.sanscript import transliterate
            self._itrans = lambda s: transliterate(s, sanscript.ITRANS, sanscript.DEVANAGARI)
        except ImportError:
            self._itrans = None

    @classmethod
    def from_paths(cls, *paths: Path) -> "DraftBuilder":
        for p in paths:
            if p.is_file():
                try:
                    return cls(json.loads(p.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
        return cls({})

    def _rule(self, word: str) -> str:
        if self._itrans is None or not word.isascii():
            return ""
        s = re.sub(r"[^a-z]", "", word)
        for a, b in self._ITRANS_REWRITES:
            s = s.replace(a, b)
        s = re.sub(r"c(?!h)", "ch", s)
        try:
            out = self._itrans(s)
        except Exception:
            return ""
        return out[:-1] if out.endswith("्") else out  # Nepali drops the final halant

    def build(self, roman: str) -> str:
        parts = []
        for tok in roman.split():
            m = _ROMAN_PUNCT_RE.match(tok)
            core, punct = (m.group(1), m.group(2)) if m else (tok, "")
            dev = self.lexicon.get(core) or self._rule(core)
            if punct.startswith("..."):
                dev += "..."
            elif "?" in punct:
                dev += "?"
            elif "!" in punct:
                dev += "!"
            elif "." in punct:
                dev += "।"
            elif "," in punct:
                dev += ","
            if dev:
                parts.append(dev)
        return " ".join(parts)


_ROMAN_PUNCT_RE = re.compile(r"^(.*?)([?!,.]*)$")  # Latin punctuation in typed input
_SENTENCE_END_RE = re.compile(r"(?<=[?!.])\s+")
LONG_LINE_WORDS = 12


def split_long_line(line: str) -> list[str]:
    """Split a long message at sentence punctuation (?, !, ., .., ...).

    A 0.5B model copying a long input can skip from one occurrence of a repeated
    word ("talai ... talai") to the next and silently drop a clause. Short pieces
    look like the training data and avoid that; short lines are left whole so the
    model keeps full context for ambiguous words.
    """
    if len(line.split()) <= LONG_LINE_WORDS:
        return [line]
    chunks: list[str] = []
    for piece in _SENTENCE_END_RE.split(line):
        piece = piece.strip()
        if not piece:
            continue
        # Glue very short fragments ("la ta moj gar..") onto the previous chunk.
        if chunks and len(chunks[-1].split()) < 4:
            chunks[-1] = f"{chunks[-1]} {piece}"
        else:
            chunks.append(piece)
    return chunks or [line]


class Transliterator:
    """Owns the model. Every MLX call runs on one dedicated thread, because MLX
    streams are thread-local and the model must not be driven concurrently.

    Decoding is greedy (temp 0) with two latency tricks:
      * the KV cache of the fixed chat-template prefix (system prompt) is computed
        once and rolled back to after every request, so only the user's text is prefilled;
      * speculative decoding against a lexicon draft: up to `draft_k` drafted tokens
        are verified in one forward pass. Accepted tokens are exactly the ones greedy
        decoding would have produced, so output quality is unchanged.
    """

    def __init__(self, model_path: str, cache_size: int = 2048, max_tokens_cap: int = 768,
                 draft_k: int = 10):
        self.model_path = model_path
        self.cache_size = cache_size
        self.max_tokens_cap = max_tokens_cap
        self.draft_k = draft_k
        self.ready = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        self._cache: OrderedDict[str, Result] = OrderedDict()
        self.corrections = Corrections()
        self._cache_lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> float:
        """Load + warm up (blocking). Returns seconds taken."""
        return self._executor.submit(self._load).result()

    def _load(self) -> float:
        t0 = time.perf_counter()
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache

        self._mx = mx
        self._make_cache = make_prompt_cache
        self._trim_cache = trim_prompt_cache
        # Keep the allocator's free-buffer cache small so resident memory stays low.
        set_cache_limit = getattr(mx, "set_cache_limit", None) or mx.metal.set_cache_limit
        set_cache_limit(64 * 1024 * 1024)

        self.model, self.tokenizer = load(self.model_path)
        self._eos = set(getattr(self.tokenizer, "eos_token_ids", None) or [self.tokenizer.eos_token_id])
        model_dir = Path(self.model_path)
        if not model_dir.is_dir():
            # A Hugging Face repo id: mlx_lm.load has already downloaded it to the local cache.
            try:
                from huggingface_hub import snapshot_download
                model_dir = Path(snapshot_download(self.model_path, local_files_only=True))
            except Exception:
                pass
        self.drafter = DraftBuilder.from_paths(model_dir / "draft_lexicon.json",
                                               ROOT / "data" / "draft_lexicon.json")

        # Shared prompt prefix = longest common prefix of two different prompts.
        a, b = self._prompt_ids("a"), self._prompt_ids("zq x")
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        self._prefix = a[:n]
        self._kv = make_prompt_cache(self.model)
        self._kv_reusable = can_trim_prompt_cache(self._kv) and n > 0
        if self._kv_reusable:
            self.model(mx.array(self._prefix)[None], cache=self._kv)
            mx.eval([c.state for c in self._kv])
        else:
            self.draft_k = 0  # speculative rollback needs a trimmable cache

        for text in WARMUP_TEXTS:  # compiles kernels for both decode shapes
            self._generate_line(normalize_roman(text))
        self.ready = True
        return time.perf_counter() - t0

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def peak_memory_mb(self) -> float:
        def _peak() -> float:
            get_peak = getattr(self._mx, "get_peak_memory", None) or self._mx.metal.get_peak_memory
            return get_peak() / 1e6
        return self._executor.submit(_peak).result()

    # -- inference ---------------------------------------------------------
    def _prompt_ids(self, line: str) -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            build_messages(line), add_generation_prompt=True, tokenize=True, return_dict=False
        )
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        return list(ids)

    def _propose(self, out: list[int], draft: list[int], hint: int) -> tuple[list[int], int]:
        """Prompt-lookup over the draft: find the latest generated n-gram in the
        draft (searching forward from the last match first), propose what follows."""
        if not draft or self.draft_k <= 0:
            return [], hint
        for n in (3, 2, 1):
            if len(out) < n:
                continue
            pat = out[-n:]
            for start in (hint, 0):
                for i in range(start, len(draft) - n):
                    if draft[i:i + n] == pat:
                        j = i + n
                        return draft[j:j + self.draft_k], j
        return [], hint

    def _generate_line(self, line: str) -> tuple[str, int, int, int]:
        mx = self._mx
        ids = self._prompt_ids(line)
        draft = self.tokenizer.encode(self.drafter.build(line)) if self.draft_k > 0 else []
        # Devanagari output is roughly as long as the Latin input; cap runaway loops.
        max_tokens = min(self.max_tokens_cap, 3 * len(line) + 16)

        p = len(self._prefix)
        if self._kv_reusable and ids[:p] == self._prefix:
            cache = self._kv
            offset = cache[0].offset
            if offset > p:
                self._trim_cache(cache, offset - p)  # roll back to the warm system prefix
            feed = ids[p:]
        else:
            cache = self._make_cache(self.model)
            feed = ids

        logits = self.model(mx.array(feed)[None], cache=cache)
        tok = int(mx.argmax(logits[0, -1]).item())
        out: list[int] = []
        passes, hint = 1, 0
        while len(out) < max_tokens and tok not in self._eos:
            out.append(tok)
            proposal, hint = self._propose(out, draft, hint)
            proposal = proposal[: max(0, max_tokens - len(out))]
            logits = self.model(mx.array([tok] + proposal)[None], cache=cache)
            preds = mx.argmax(logits[0], axis=-1).tolist()
            passes += 1
            accepted = 0
            while (accepted < len(proposal) and preds[accepted] == proposal[accepted]
                   and proposal[accepted] not in self._eos):
                accepted += 1
            out.extend(proposal[:accepted])
            if len(proposal) > accepted:
                self._trim_cache(cache, len(proposal) - accepted)
            tok = preds[accepted]

        text = self.tokenizer.decode(out).split("\n", 1)[0].strip()
        return text, len(ids), len(out), passes

    def _run(self, text: str) -> Result:
        t0 = time.perf_counter()
        out_lines: list[str] = []
        prompt_tokens = gen_tokens = passes = 0
        for raw_line in text.splitlines() or [""]:
            line = normalize_roman(raw_line)
            if not line:
                out_lines.append("")
                continue
            pieces = []
            for chunk in split_long_line(line):
                nep, p, g, f = self._generate_line(chunk)
                pieces.append(nep)
                prompt_tokens += p
                gen_tokens += g
                passes += f
            out_lines.append(self.corrections.apply(line, " ".join(pieces)))
        latency = (time.perf_counter() - t0) * 1000
        return Result("\n".join(out_lines), round(latency, 2), prompt_tokens, gen_tokens, passes)

    def transliterate(self, text: str, use_cache: bool = True) -> Result:
        """Blocking call, for CLI / benchmark use."""
        if use_cache:
            hit = self._cached(text)
            if hit:
                return hit
        res = self._executor.submit(self._run, text).result()
        if use_cache:
            self._store(text, res)
        return res

    async def atransliterate(self, text: str) -> Result:
        hit = self._cached(text)
        if hit:
            return hit
        t0 = time.perf_counter()
        res = await asyncio.wrap_future(self._executor.submit(self._run, text))
        # Report wall time including any queueing behind other requests.
        res.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        self._store(text, res)
        return res

    def add_correction(self, roman: str, model_out: str, fixed: str) -> list[tuple[str, str]]:
        learned = self.corrections.add(roman, model_out, fixed)
        with self._cache_lock:
            self._cache.clear()
        return learned

    def _cached(self, text: str) -> Result | None:
        key = text.strip()
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is None:
                return None
            self._cache.move_to_end(key)
        return Result(hit.nepali, 0.0, hit.prompt_tokens, hit.generation_tokens, 0, cached=True)

    def _store(self, text: str, res: Result) -> None:
        if self.cache_size <= 0:
            return
        key = text.strip()
        with self._cache_lock:
            self._cache[key] = res
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------
def create_app(engine: Transliterator):
    from fastapi import FastAPI, HTTPException, Request
    from fastapi import Depends
    from fastapi.responses import HTMLResponse, PlainTextResponse
    from pydantic import BaseModel, Field

    app = FastAPI(title="Nepali transliteration daemon", docs_url=None, redoc_url=None, openapi_url=None)
    token = load_token()

    def require_key(request: Request) -> None:
        """Local requests pass; anything remote or proxied must carry the access key."""
        host = request.client.host if request.client else ""
        local = host in ("127.0.0.1", "::1", "localhost") or request.url.scheme == "unix" or not host
        proxied = any(h in request.headers for h in _PROXY_HEADERS)
        if local and not proxied:
            return
        if token is None:
            raise HTTPException(status_code=403, detail="remote access disabled: no access key configured")
        auth = request.headers.get("authorization", "")
        given = (auth[7:].strip() if auth.lower().startswith("bearer ") else "") \
            or request.headers.get("x-api-key", "").strip() or request.query_params.get("key", "")
        if not given or not hmac.compare_digest(given.encode(), token.encode()):
            raise HTTPException(status_code=401, detail="missing or wrong access key")

    class TransliterateRequest(BaseModel):
        text: str = Field(..., max_length=MAX_INPUT_CHARS)

    class TransliterateResponse(BaseModel):
        nepali: str
        latency_ms: float
        prompt_tokens: int
        generation_tokens: int
        forward_passes: int
        cached: bool

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(WEB_PAGE, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @app.post("/transliterate", response_model=TransliterateResponse, dependencies=[Depends(require_key)])
    async def transliterate(req: TransliterateRequest) -> TransliterateResponse:
        res = await engine.atransliterate(req.text)
        return TransliterateResponse(**asdict(res))

    @app.post("/transliterate/plain", response_class=PlainTextResponse, dependencies=[Depends(require_key)])
    async def transliterate_plain(request: Request) -> PlainTextResponse:
        body = await request.body()
        if len(body) > MAX_INPUT_CHARS * 4:
            raise HTTPException(status_code=413, detail="input too long")
        res = await engine.atransliterate(body.decode("utf-8", errors="replace"))
        return PlainTextResponse(
            res.nepali,
            media_type="text/plain; charset=utf-8",
            headers={"X-Latency-Ms": f"{res.latency_ms:.1f}", "X-Cached": str(res.cached).lower()},
        )

    class CorrectionRequest(BaseModel):
        roman: str = Field(..., max_length=MAX_INPUT_CHARS)
        model: str = Field("", max_length=MAX_INPUT_CHARS * 2)
        fixed: str = Field(..., min_length=1, max_length=MAX_INPUT_CHARS * 2)

    @app.post("/correct", dependencies=[Depends(require_key)])
    async def correct(req: CorrectionRequest) -> dict:
        if re.search(r"[A-Za-z]", req.fixed):
            raise HTTPException(status_code=422, detail="the corrected text must be Devanagari")
        learned = engine.add_correction(req.roman, req.model, req.fixed)
        return {"saved": True, "learned": [{"roman": r, "nepali": d} for r, d in learned]}

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok" if engine.ready else "loading", "remote_key": token is not None}

    return app


def serve(engine: Transliterator, host: str, port: int, uds: str | None) -> None:
    import uvicorn

    app = create_app(engine)
    if uds:
        if os.path.exists(uds):
            os.unlink(uds)
        print(f"[server] listening on unix:{uds}", flush=True)
        uvicorn.run(app, uds=uds, log_level="warning", access_log=False)
    else:
        print(f"[server] listening on http://{host}:{port}"
              f" (remote access key {'set' if load_token() else 'not set'})", flush=True)
        uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def strip_punct(s: str) -> str:
    return " ".join("".join(ch for ch in s if ch not in "।॥?!,.;:'\"").split())


def _bench_pass(engine: Transliterator, runs: int, verbose: bool) -> dict:
    if verbose:
        print(f"\n{'#':>2} {'in_tok':>6} {'out_tok':>7} {'passes':>6} {'ms':>8} {'ms/tok':>7} {'CER':>6}  output")
        print("-" * 100)
    latencies, per_token, cers, cers_np, exact, toks, passes = [], [], [], [], 0, 0, 0
    for i, (roman, ref) in enumerate(BENCHMARK_CASES, 1):
        times = []
        res = None
        for _ in range(runs):
            res = engine.transliterate(roman, use_cache=False)
            times.append(res.latency_ms)
        assert res is not None
        ms = statistics.median(times)
        latencies.append(ms)
        per_token.append(ms / max(1, res.generation_tokens))
        toks += res.generation_tokens
        passes += res.forward_passes
        cer = levenshtein(res.nepali, ref) / max(1, len(ref))
        ref_np, out_np = strip_punct(ref), strip_punct(res.nepali)
        cers.append(cer)
        cers_np.append(levenshtein(out_np, ref_np) / max(1, len(ref_np)))
        exact += out_np == ref_np
        if verbose:
            print(f"{i:>2} {res.prompt_tokens:>6} {res.generation_tokens:>7} {res.forward_passes:>6} "
                  f"{ms:>8.1f} {per_token[-1]:>7.2f} {cer:>6.1%}  {res.nepali}")
            print(f"{'':>48}in : {roman}")
            if out_np != ref_np:
                print(f"{'':>48}ref: {ref}")
    lat_sorted = sorted(latencies)
    return {
        "latencies": latencies,
        "median": statistics.median(latencies),
        "mean": statistics.mean(latencies),
        "p95": lat_sorted[min(len(lat_sorted) - 1, int(round(0.95 * (len(lat_sorted) - 1))))],
        "ms_per_tok": statistics.median(per_token),
        "tok_per_pass": toks / max(1, passes),
        "cer": statistics.mean(cers),
        "cer_np": statistics.mean(cers_np),
        "exact": exact,
    }


def benchmark(engine: Transliterator, runs: int, compare: bool) -> None:
    k = engine.draft_k
    label = f"speculative (draft_k={k})" if k > 0 else "plain greedy"
    print(f"\n=== {label} ===")
    r = _bench_pass(engine, runs, verbose=True)
    n = len(BENCHMARK_CASES)
    print("-" * 100)
    print(f"median {r['median']:.1f} ms | mean {r['mean']:.1f} ms | p95 {r['p95']:.1f} ms | "
          f"min {min(r['latencies']):.1f} ms | max {max(r['latencies']):.1f} ms")
    print(f"{r['ms_per_tok']:.2f} ms/token (median) | {r['tok_per_pass']:.2f} tokens per forward pass | "
          f"CER {r['cer']:.1%} with punctuation, {r['cer_np']:.1%} without | "
          f"exact (ignoring punctuation) {r['exact']}/{n}")
    print(f"under 60 ms: {sum(l < 60 for l in r['latencies'])}/{n} | peak MLX memory "
          f"{engine.peak_memory_mb():.0f} MB | median of {runs} run(s) per sentence")
    if compare and k > 0:
        engine.draft_k = 0
        base = _bench_pass(engine, runs, verbose=False)
        engine.draft_k = k
        print(f"\n=== plain greedy (draft_k=0) for comparison ===")
        print(f"median {base['median']:.1f} ms | mean {base['mean']:.1f} ms | p95 {base['p95']:.1f} ms | "
              f"{base['ms_per_tok']:.2f} ms/token | exact {base['exact']}/{n}")
        print(f"speed-up from speculative decoding: {base['mean'] / r['mean']:.2f}x (mean latency)")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="fused model directory (or HF repo)")
    ap.add_argument("--host", default=os.environ.get("NEPALI_HOST", DEFAULT_HOST))
    ap.add_argument("--port", type=int, default=int(os.environ.get("NEPALI_PORT", DEFAULT_PORT)))
    ap.add_argument("--uds", default=os.environ.get("NEPALI_SOCKET"), help="serve on this Unix socket path")
    ap.add_argument("--benchmark", action="store_true", help="run the latency benchmark and exit")
    ap.add_argument("--runs", type=int, default=3, help="benchmark repetitions per sentence")
    ap.add_argument("--compare", action="store_true", help="benchmark: also time plain greedy decoding")
    ap.add_argument("--text", help="transliterate this text once and exit")
    ap.add_argument("--cache-size", type=int, default=2048, help="LRU result cache entries (0 = off)")
    ap.add_argument("--draft-k", type=int, default=int(os.environ.get("NEPALI_DRAFT_K", 10)),
                    help="speculative draft tokens verified per forward pass (0 = plain greedy)")
    args = ap.parse_args()

    if not Path(args.model).exists() and args.model.startswith((".", "/", "models")):
        sys.exit(f"error: model not found at {args.model}\nRun ./train_and_fuse.sh first.")

    engine = Transliterator(args.model, cache_size=args.cache_size, draft_k=args.draft_k)
    print(f"[server] loading {args.model} ...", flush=True)
    secs = engine.load()
    print(f"[server] model loaded and warm in {secs:.1f}s (peak {engine.peak_memory_mb():.0f} MB)", flush=True)

    try:
        if args.text is not None:
            res = engine.transliterate(args.text, use_cache=False)
            print(res.nepali)
            print(f"[{res.latency_ms:.1f} ms, {res.prompt_tokens} prompt + {res.generation_tokens} generated tokens]",
                  file=sys.stderr)
        elif args.benchmark:
            benchmark(engine, max(1, args.runs), compare=args.compare)
        else:
            serve(engine, args.host, args.port, args.uds)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
