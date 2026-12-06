# Nepalish → Devanagari (local, MLX)

Converts casual Romanised Nepali to Devanagari entirely on your Mac:

```
oe bhai k gardai? bhat khais ta? k re asti maile talai saya rupya dinuthyo ...
→ ओए भाइ, के गर्दै? भात खाइस् त? के रे, अस्ति मैले तँलाई सय रुपैयाँ दिनुथियो ...
```

It works as a LoRA fine-tune of `mlx-community/Qwen2.5-0.5B-Instruct-4bit`, fused into a
standalone 4-bit model (~276 MB on disk, ~400 MB peak RAM). A warm FastAPI daemon serves it, and
a shell script lets you bind it to a global hotkey.

**See [FINDINGS.md](FINDINGS.md)** for results across all versions and base models, what worked,
and evaluation caveats. The chat training data is in [`chat_data/`](chat_data/README.md) (with
rough slurs removed); model weights and downloaded corpora are not included, and the scripts
re-create them.

## Just want to use it?

**Try it in your browser, no install:** [nirdeshacharya/nepalish-to-devanagari](https://huggingface.co/spaces/nirdeshacharya/nepalish-to-devanagari) (the model runs on your own
device; ~450 MB download on the first visit).

The trained model (v4) is on Hugging Face:
[nirdeshacharya/nepali-translit-0.5b-mlx](https://huggingface.co/nirdeshacharya/nepali-translit-0.5b-mlx).
Skip training and run:

```bash
./setup.sh && source .venv/bin/activate
python server.py --model nirdeshacharya/nepali-translit-0.5b-mlx
```

Not on a Mac? Use the standard-weights version,
[nirdeshacharya/nepali-translit-0.5b](https://huggingface.co/nirdeshacharya/nepali-translit-0.5b),
with PyTorch. `space/app.py` is a small web demo for it that runs on any computer's CPU:
`pip install -r space/requirements.txt gradio`, then `python space/app.py`.

## Requirements

- Apple Silicon Mac (M1 or later), macOS 14+
- Python 3.10+ (`brew install python@3.12`; macOS's built-in 3.9 is too old)
- ~2 GB free disk (model, HF cache, venv), internet for the first run only

## Quick start

```bash
./setup.sh
```

```bash
source .venv/bin/activate
```

```bash
python generate_dataset.py
```

```bash
./train_and_fuse.sh
```

```bash
python server.py --benchmark --compare
```

```bash
python server.py
```

Then, from any terminal:

```bash
curl -s localhost:8765/transliterate -H 'Content-Type: application/json' -d '{"text":"k cha bro, bhat khayau?"}'
```

## Files

| File | What it does |
|---|---|
| `setup.sh`, `requirements.txt` | Creates `.venv`, installs `mlx-lm`, `fastapi`, `uvicorn`, `datasets`, `indic-transliteration` |
| `common.py` | System prompt and text normalisation. Training and inference both use it, so the prompts match exactly |
| `generate_dataset.py` | Builds `data/train.jsonl` (24 000 by default; v4 used 32 000), `data/valid.jsonl`, `data/draft_lexicon.json` |
| `train_and_fuse.sh` | `mlx_lm lora` fine-tune, then `mlx_lm fuse` into `models/nepali-translit-0.5b` |
| `server.py` | Warm daemon (`POST /transliterate`), benchmark, one-shot CLI |
| `macos_shortcut.sh` | Hotkey glue: Automator / Raycast / Karabiner / Shortcuts |
| `eval.py` | Scores model folders on the held-out chat messages (the FINDINGS.md test set) |
| `chat_data/` | Chat words and messages used for v3/v4 training and the test set |
| `web/` | The browser demo (`index.html`) and `export_onnx.py`, which builds its ONNX model |
| `tunnel.sh` | Share the server over HTTPS (free Cloudflare quick tunnel) with an access key |

## 1. Dataset (`generate_dataset.py`)

Sources:

1. **342 curated conversational seed sentences**: greetings, money/eSewa/Khalti talk, college,
   office, food, festivals, arguments, phone/internet slang. They include deliberate
   ambiguity pairs: `सय` vs `साया` (both typed *saya*), `हो` vs `हौ` (*ho*), `के` vs `क` (*k*),
   `त` particle vs `ट` words (*ta*/*tikat*).
2. **A 365-entry lexicon** of how people actually type words: particles (`ta re hai la ni po hagi`),
   pronouns (`ma, ta, timi, tapai`), contractions (`handinchu, khais, gardai, parni, kaile, aile`),
   loanwords (`esewa, mobile, bike, office, plan, wifi, balance`), and multiple spellings for each
   (`छ → cha / chha / xa / 6`).
3. **Nepali Wikipedia** (`wikimedia/wikipedia`, config `20231101.ne`), streamed from Hugging Face.
   The generator keeps 9 000 clean, digit-free sentences of 3–16 words and caches them in
   `data/corpus_ne.txt`. If the download fails, it continues with seed + lexicon data only.
4. **AI4Bharat Aksharantar** (Nepali, CC BY 4.0): real human romanisations of ~2.4 M words,
   downloaded automatically (`nep.zip`, ~70 MB) into `data/aksharantar/`. Spellings that clash
   with the curated chat lexicon are skipped. `--no-aksharantar` turns it off.
5. **Chat data in [`chat_data/`](chat_data/README.md)**: 2,132 chat words and slang entries and
   2,687 realistic chat messages generated with Gemini, with rough slurs removed. This was the
   biggest accuracy gain. A `data/gemini/` folder of your own takes its place if present;
   `--gemini-dir` picks another, `--no-gemini` skips it.
6. **Your saved fixes** (`data/corrections.txt`, `data/word_overrides.txt`, see section 6).

**Noisy reverse transliterator.** The generator romanises each Devanagari sentence with a randomly
sampled *typing style* that stays consistent within one message:

| Habit | Variants |
|---|---|
| `छ` | `ch` / `chh` / `x` (`garxa`, `chaina`, `chhito`) |
| long vowels | `aa`/`a`, `ee`/`i`, `oo`/`u` |
| `श ष` · `फ` · `व` · `भ` | `s`/`sh` · `f`/`ph` · `w`/`b`/`v` · `bh`/`v` (`vai`, `vayo`) |
| schwa | word-final dropped (`गर → gar`); medial syncope `VC(a)CV` (`उनले → unle`); some styles keep it |
| `ँ ं ः` | `n` or dropped (`तँलाई → talai/tanlai`) |
| postpositions | attached or split (`gharma` / `ghar ma`) |
| punctuation | kept, partly kept or dropped. `।` → `.`/`..`; the model learns to restore it |
| baseline | ~15 % of styles route some words through `indic-transliteration` (ITRANS, flattened) |

Rows are sampled by weight (`build_split`): seed sentences 0.45 (Gemini chat sentences join the
seeds), chat bursts of 2–5 seeds 0.20, Wikipedia 0.25 (`--corpus-ratio`), Gemini messages with
their own romanisation 0.12 (`--gem-ratio`), Aksharantar words 0.10 (`--aksh-ratio`), lexicon
words and phrases 0.08, and saved corrections 0.04 (`--fix-ratio`). Kinds with no data drop out.
Validation uses held-out Wikipedia sentences and Gemini messages (a stable hash keeps 1 in 10 out
of training) and never repeats an exact training pair.

The generator also writes `data/draft_lexicon.json`. It maps about 4 600 Roman words to Devanagari
words, learned from word-aligned training pairs. The server uses it for speculative decoding
(see below).

Useful flags: `--no-hf`, `--max-corpus N`, `--corpus-ratio 0.25`, `--hf-dataset/--hf-config`,
`--refresh-corpus`, `--seed`.

## 2. Training (`train_and_fuse.sh`)

| Setting | Value | Why |
|---|---|---|
| updates / batch | 2200 / 8 × 2 grad-accumulation | ~1.5 epochs over 24 k short pairs. Micro-batches of 8 avoid a Metal out-of-memory error that batch 16 hit on a 16 GB M4 |
| LoRA layers (`--num-layers`) | 24 (all) | character-level mapping touches every layer. Older mlx-lm called this flag `--lora-layers` |
| rank / scale / dropout | 16 / 20 / 0.05 | adapters on q,k,v,o and the MLP projections |
| LR | 1e-4, 200-update warmup, cosine decay to 1e-6 | 2e-4 diverged to NaN after ~150 updates on the 24 k Aksharantar mix |
| `--mask-prompt` | on | loss only on the Devanagari answer |
| `--max-seq-length` | 384 | the longest chat-burst rows are ~250 tokens |

Override any of these with environment variables, e.g. `ITERS=3000 LORA_RANK=32 ./train_and_fuse.sh`.
`SKIP_TRAIN=1` re-fuses an existing adapter. If training is interrupted, continue from the last
checkpoint (saved every 300 updates) with
`RESUME_ADAPTER=adapters/nepali-translit/0000300_adapters.safetensors ITERS=1200 ./train_and_fuse.sh`
(a resume restarts the optimizer, so it warms up again over 100 updates; lower `LEARNING_RATE` if
the loss drifts upward. The script refuses to fuse an adapter that contains NaN).
On an 8 GB Mac add `GRAD_CHECKPOINT=1`. On an M4 (16 GB), training takes about 1.75 h.

`mlx_lm fuse` merges the adapter and keeps the 4-bit quantisation, so
`models/nepali-translit-0.5b` loads like any MLX model with zero adapter overhead. The script
copies `draft_lexicon.json` into the model folder so the folder is self-contained.

## 3. Server (`server.py`)

```bash
python server.py                          # http://127.0.0.1:8765
```

```bash
python server.py --uds /tmp/nepali.sock   # Unix domain socket (no TCP)
```

```bash
python server.py --text "aile kata xau?"  # one-off conversion
```

| Endpoint | Body | Returns |
|---|---|---|
| `POST /transliterate` | `{"text": "..."}` | `{"nepali", "latency_ms", "prompt_tokens", "generation_tokens", "forward_passes", "cached"}` |
| `POST /transliterate/plain` | raw UTF-8 text | raw UTF-8 Devanagari (header `X-Latency-Ms`) |
| `POST /correct` | `{"roman", "model", "fixed"}` | `{"saved", "learned"}` (see section 6) |
| `GET /` | – | the web page |
| `GET /health` | – | `{"status": "ok", "remote_key": true/false}` once warm |

Multi-line input is converted line by line, and line breaks are kept.

### How it gets its latency

- **Loaded once, warmed up.** The weights stay in unified memory. Warm-up passes compile the Metal
  kernels for both decode shapes.
- **Greedy decoding** (`temp=0`): deterministic, with no sampling overhead.
- **Prefix KV-cache reuse.** The KV cache for the fixed chat-template prefix (system prompt) is
  computed once. After every request the cache is trimmed back to that prefix, so only the user's
  ~10–50 tokens are prefilled.
- **Speculative decoding with a lexicon draft.** `DraftBuilder` makes a cheap word-by-word guess
  from `draft_lexicon.json`, with ITRANS rules for unknown words. A prompt-lookup matcher proposes
  up to `--draft-k` (default 10) of those tokens, and the model checks them all in **one** forward
  pass. Every accepted token is one the model would have picked anyway, so **output is the same as
  plain greedy decoding** (apart from rare float-rounding ties between kernel shapes). A wrong
  guess costs one extra pass, never accuracy. `--draft-k 0` turns it off.
- **LRU result cache** (2 048 entries) for text you convert repeatedly.
- All MLX work runs on one dedicated thread, because MLX streams are thread-local. FastAPI stays
  async, and requests queue in order.

### Measured results (M4, 16 GB, after warm-up)

`python server.py --benchmark` on the 11 test sentences (median of 3 runs each). v1 was the
first model (synthetic data only); v2 adds Aksharantar spellings and the slang/pronoun seeds:

| | v2 | v1 |
|---|---|---|
| Median latency per sentence | **71 ms** | 67 ms |
| Short chat lines (30–40 output tokens) | 43–87 ms, 4 of 11 under 60 ms | 43–91 ms |
| The long multi-clause example (160 tokens) | 227 ms | 220 ms |
| Time per output token | 1.5 ms | 1.5 ms |
| Tokens per forward pass | 4.9 | 4.9 |
| Exact match (ignoring punctuation) | **10 / 11** | 9 / 11 |
| Character error rate (ignoring punctuation) | **0.3 %** | 1.4 % |
| Peak memory | ~400 MB | ~400 MB |

Plain greedy decoding (`--compare`) gives the same output about 3× slower (≈5 ms per token).
Training v2: validation loss ≈0.08 at the end of 2200 updates. Fused model: 276 MB.

v2's only benchmark miss is punctuation (`आउँदै छु` vs `आउँदैछु` plus a `।`/`,` choice). It fixes
v1's `हो`/`हौ` plural miss and the slang sentence
`maile astinai achi khako ... bujhis ma talai choddina pakh muji`, which v1 rendered as
`... अचि ... तलाई ... बुझिसमा ... चोड्डिन पख ...` and v2 renders word-for-word correctly
(`... आची ... तँलाई ... बुझिस्? म तँलाई छोड्दिन। पख् मुजी।`). Parts of that sentence are in the
training seeds, so on 8 unseen chat sentences v2 was also clearly better than v1, though not
perfect: typical remaining slips are `hijo ma` → `म` (should be `मा`), `gako` → `गको`,
`na gar` → `न गर`, and an occasional extra sentence break.

**v3: + Gemini chat vocabulary.** The chat data (now in `chat_data/`) held 2,155 chat words and slang entries
(9 categories) and 480 realistic chat messages collected from Gemini; `generate_dataset.py` merges
them automatically (`--no-gemini` to skip). On the 48 held-out Gemini chat messages, v3 has a
character error rate of 8.8% vs 14.5% for v2, with 14/48 exact matches vs 6/48. Typical fixes:
`khatey` → खाते (v2: खटेय), `gako` → गएको, `choti` → चोटि. On the 11-sentence benchmark v3 is
faster (median 58 ms, 6/11 under 60 ms) but slips on two ambiguity cases v2 got right
(`timiharu … ho` → हो instead of हौ, and `rato saya` → सय instead of साया), so exact match is 8/11.

**v4 (current): 2,716 Gemini chat messages, corrections support, 3000 updates on 32 k rows.**
On 198 held-out chat messages from the newer Gemini batches (no model saw them), v4 has a character
error rate of 7.0% vs 13.1% for v3, with 88/198 exact matches vs 55/198. It fixes v3's ambiguity
slips (`timiharu … ho` → हौ, `rato saya` → साया) and English words (`recharge` → रिचार्ज,
`deadline` → डेडलाइन, `screenshot` → स्क्रिनसट, `pubg` → पब्जी). On the 11-sentence benchmark it
scores 5/11 exact: most misses are spacing conventions (`बस्नु पर्ने`, `आउँदै छु`), but it also
garbles one rare word (`barasinghe` → बार्सिङ्गे) and produced `तँसालाई` once for `talai saya`.
Median latency 73 ms.

**Experiment: Gemma 3 270M (QAT 4-bit) instead of Qwen.** Gemma's tokenizer needs 2.6× fewer tokens
for Devanagari (2.7 characters per token vs 1.0), so it is fast: median 31 ms, 9/11 benchmark
sentences under 60 ms, 322 MB peak, and training took 59 min. But on the same 198 held-out chat
messages its error rate was 14.8% (55/198 exact) vs 7.0% (88/198) for v4, and it sometimes leaves
Latin letters in the output. Gemma 3 1B (QAT 4-bit) did better but still not better than v4: 8.3% error rate (76/198 exact),
median 79 ms, 830 MB peak, 731 MB on disk, and it needed batch 4 × 4 (batch 8 ran out of GPU
memory on 16 GB because of its 262 k-token vocabulary) and LR 5e-5 (1e-4 drifted upward).
v4 (Qwen) stays the default. Any fused model folder works with `python server.py --model <folder>`.
To train a different base model: `BASE_MODEL=… NUM_LAYERS=<blocks> ADAPTER_PATH=… FUSED_PATH=… ./train_and_fuse.sh`.

Sub-60 ms holds for short messages. Each forward pass of the 4-bit model has a fixed cost, so
total time still grows with the length of the message.

**Long messages are split.** Lines over 12 words are cut at sentence punctuation (`?` `!` `.`)
and converted piece by piece. Without this, the 0.5B model sometimes skipped from one occurrence
of a repeated word (`talai … talai`) to the next and silently dropped a clause.

## 4. Global hotkey (`macos_shortcut.sh`)

The script has three modes:

```bash
./macos_shortcut.sh             # copy selection (⌘C) → convert → paste (⌘V) → restore clipboard
```

```bash
./macos_shortcut.sh --stdin     # stdin → stdout (Automator "replaces selected text")
```

```bash
./macos_shortcut.sh --clipboard # convert clipboard contents in place
```

If the daemon isn't running, the script starts it (`NEPALI_AUTOSTART=0` turns that off). It talks
to `NEPALI_TRANSLIT_URL` (default `http://127.0.0.1:8765`), or to `NEPALI_SOCKET` if you serve on
a Unix socket. On any failure it leaves your text and clipboard untouched.

**Option A: Automator Quick Action (no extra apps).** This is the most reliable option: no
synthetic key presses.
1. Open Automator → New → **Quick Action**.
2. Set "Workflow receives current **text** in **any application**" and tick **Output replaces selected text**.
3. Add **Run Shell Script**, shell `/bin/bash`, pass input **to stdin**, with the contents:
   `"/full/path/to/macos_shortcut.sh" --stdin`
4. Save it as "Nepali Devanagari".
5. Go to System Settings → Keyboard → Keyboard Shortcuts → Services → Text and assign a hotkey,
   e.g. ⌃⌥N.

**Option B: Raycast.** The script already contains Raycast Script Command metadata. In Raycast →
Settings → Extensions → Script Commands → Add Directories, pick this folder. Then assign a hotkey
to "Nepali: Roman to Devanagari".

**Option C: Karabiner-Elements.** Add a complex modification:

```json
{
  "description": "Ctrl+Opt+N: Romanised Nepali → Devanagari",
  "manipulators": [{
    "type": "basic",
    "from": {"key_code": "n", "modifiers": {"mandatory": ["control", "option"]}},
    "to": [{"shell_command": "'/full/path/to/macos_shortcut.sh'"}]
  }]
}
```

Options B and C, and the default selection mode, send ⌘C/⌘V through System Events. The first
time, macOS asks you to give **Accessibility** permission to Raycast, Karabiner's
`karabiner_console_user_server`, or your terminal. Allow it under System Settings → Privacy &
Security → Accessibility.

### Keep the daemon running (launchd)

Save the following as `~/Library/LaunchAgents/com.local.nepali-translit.plist`, replacing
`/full/path/to` with this folder's path:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.local.nepali-translit</string>
  <key>ProgramArguments</key>
  <array>
    <string>/full/path/to/.venv/bin/python</string>
    <string>/full/path/to/server.py</string>
  </array>
  <key>WorkingDirectory</key><string>/full/path/to</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardErrorPath</key><string>/tmp/nepali-translit.log</string>
</dict>
</plist>
```

```bash
launchctl load ~/Library/LaunchAgents/com.local.nepali-translit.plist
```

## 5. Use it from your phone (`tunnel.sh`)

Your Mac keeps doing the work. A free Cloudflare quick tunnel (no account needed, `brew install
cloudflared`) gives it a temporary `https://….trycloudflare.com` address.

```bash
./tunnel.sh
```

The script creates an access key in `.nepali_token`, starts `server.py` if it is not already
running, opens the tunnel and prints a link like `https://…trycloudflare.com/#key=…`. Open that
link on your phone: the page stores the key, converts as you type and has a Copy button. Use
"Add to Home Screen" to make it feel like an app. Round trips take about 150–300 ms.

- **Access key.** Requests from this Mac need no key, so the hotkey keeps working. Requests through
  the tunnel need the key, sent as `X-Api-Key`, `Authorization: Bearer …` or `?key=`. The part of
  the link after `#` never reaches any server. `./tunnel.sh --new-key` replaces the key, and old
  links stop working.
- **The address changes on every start.** For a fixed address, use a free Cloudflare account and a
  named tunnel (requires your own domain), or Tailscale for private access from your devices.
- If a server is already running without a key, stop it first; `tunnel.sh` then starts its own.
- Your Mac must be awake: keep the terminal open, and consider `caffeinate -s` while on power.

## 6. Fixing mistakes (corrections)

In the web page, tap the result, correct the wrong word(s), and press **Save fix**.

- **Instant:** when the romanised message, the model's output and your fix all have the same
  number of words, each word you changed is saved to `data/word_overrides.txt` (`roman | देवनागरी`)
  and applied from then on, in every sentence, with no retraining. Words whose meaning depends on
  context (`ma`, `ho`, `saya`, `pani`, `k`, `ta` …) are never pinned this way; they only go to
  training. You can edit the file by hand (restart the server to reload).
- **Next training run:** the whole corrected message goes to `data/corrections.txt`
  (`roman ||| देवनागरी`). `generate_dataset.py` gives these extra weight (`--fix-ratio`), and word
  overrides become the preferred spelling of their word.
- `POST /correct` with `{"roman": "...", "model": "...", "fixed": "..."}` does the same from scripts.
  Remote use needs the access key, like every other endpoint.

Anyone with your tunnel link can save corrections too, so check `data/corrections.txt` before
retraining if you shared the link widely.

## Improving accuracy

- Add your own sentences to `SEED_TEXT` and spellings to `LEXICON_TEXT` in `generate_dataset.py`,
  then re-run `generate_dataset.py` and `train_and_fuse.sh`. Real chat logs you transcribe yourself
  help the most.
- Raise `--max-corpus` / `--corpus-ratio` for vocabulary breadth, or `ITERS` for fit (watch
  `val_loss`).
- A larger draft lexicon raises tokens-per-pass and therefore speed. The same retraining loop
  improves it.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `setup.sh`: Python 3.10+ not found | `brew install python@3.12`, or `PYTHON=/path/to/python3.12 ./setup.sh` |
| HF download fails / offline | `python generate_dataset.py --no-hf`. `data/corpus_ne.txt` is reused once downloaded |
| Garbled `?????` from the hotkey | the script forces `LANG=en_US.UTF-8`. If you call `pbcopy` yourself, do the same |
| Hotkey does nothing | grant Accessibility permission (see above). Check `$TMPDIR/nepali-translit-daemon.log` |
| `There is no Stream(gpu, 0) in current thread` | only call the model through `Transliterator`, which pins MLX to one thread |
