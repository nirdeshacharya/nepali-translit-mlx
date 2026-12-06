# Findings: a local Romanised-Nepali → Devanagari transliterator on a Mac

Notes from building a small, fully local model that turns chat-style Romanised Nepali
("Nepalish") into Devanagari, e.g.

```
maile astinai achi khako bhaneko talai maile birseko chaina bujhis ma talai choddina pakh muji
→ मैले अस्ति नै आची खाको भनेको तँलाई मैले बिर्सेको छैन बुझिस्? म तँलाई छोड्दिन। पख् मुजी।
```

Everything ran on one **MacBook Pro M4, 16 GB**, with [MLX](https://github.com/ml-explore/mlx) and
`mlx-lm` 0.32 (LoRA fine-tuning, then fusing the adapter into a standalone 4-bit model).

The trained model is on Hugging Face: [nirdeshacharya/nepali-translit-0.5b-mlx](https://huggingface.co/nirdeshacharya/nepali-translit-0.5b-mlx)
(4-bit MLX, Apple Silicon) and [nirdeshacharya/nepali-translit-0.5b](https://huggingface.co/nirdeshacharya/nepali-translit-0.5b)
(standard bf16 weights for PyTorch, any platform), and [nirdeshacharya/nepali-translit-0.5b-onnx](https://huggingface.co/nirdeshacharya/nepali-translit-0.5b-onnx)
(for browsers). **Live demo, running in your browser:** <https://huggingface.co/spaces/nirdeshacharya/nepalish-to-devanagari>.

## TL;DR

1. **Data quality beat model choice.** Going from synthetic data (v1) to realistic chat messages
   (v4) cut the character error rate on unseen chat from **19.0% to 7.0%** with the same
   0.5B model. Swapping in other base models never beat that.
2. **Qwen2.5-0.5B (4-bit) was the best base model we tried**, ahead of Gemma 3 1B (8.3%) and
   Gemma 3 270M (14.8%) on the same data.
3. **Tokenizers matter a lot for speed.** Qwen spends ~1 token per Devanagari character; Gemma
   needs 2.6× fewer. Gemma 270M ran at a 31 ms median, but was not accurate enough.
4. **Speculative decoding with a cheap lexicon draft** plus reuse of the system-prompt KV cache
   made Qwen ~3× faster with identical output (≈1.5 ms per output token, ~60–75 ms per chat line).
5. **Training stability needs care:** LR 2e-4 diverged to NaN once the data got more varied;
   1e-4 with a 200-step warmup was stable. Gemma 1B needed 5e-5 and smaller micro-batches.

## Results

All models were trained on the same final dataset except where noted, and evaluated on
**198 held-out chat messages** that no model saw in training (see *Evaluation* below for caveats).
CER = character error rate ignoring punctuation; exact = whole message correct ignoring punctuation.
Latency is the median over an 11-sentence benchmark, after warm-up, with speculative decoding.

| Model | Training data | CER ↓ | Exact ↑ | Median latency | Peak memory | On disk |
|---|---|---|---|---|---|---|
| v1: Qwen2.5-0.5B | synthetic (seed sentences + Wikipedia, noisy romaniser) | 19.0% | 26/198 | 67 ms | ~400 MB | 276 MB |
| v2: Qwen2.5-0.5B | + Aksharantar real spellings, slang seeds | 18.6% | 32/198 | 72 ms | ~400 MB | 276 MB |
| v3: Qwen2.5-0.5B | + 2.2 k chat words, 480 chat messages | 13.1% | 55/198 | 58 ms | ~400 MB | 277 MB |
| **v4: Qwen2.5-0.5B** | + 2.7 k chat messages, 32 k rows, 3 000 updates | **7.0%** | **88/198** | 73 ms | 394 MB | 277 MB |
| v4, fused at bf16 instead of 4-bit | same as v4 | **5.9%** | **92/198** | ~440 ms on M4 CPU (PyTorch) | | 988 MB |
| v4, ONNX for browsers (4-bit weights, 8-bit embedding) | same as v4 | 6.8% | 88/198 | ~0.6–0.9 s WebGPU, ~2.5 s WASM (M4) | | 447 MB |
| Gemma 3 270M (QAT 4-bit) | same as v4 | 14.8% | 55/198 | **31 ms** | 322 MB | 266 MB |
| Gemma 3 1B (QAT 4-bit) | same as v4 | 8.3% | 76/198 | 79 ms | 830 MB | 731 MB |

Examples on words the earlier versions got wrong (v4 output):

| Input | v3 | v4 |
|---|---|---|
| `usle rato saya kinyo re` | रातो **सय** | रातो **साया** |
| `bro recharge garde na` | **क्यारेसन** | **रिचार्ज** |
| `assignment ko deadline bholi ho` | **डिडियो** | **डेडलाइन** |
| `screenshot pathaide na group ma` | **सेक्चान्स तपाईदे** | **स्क्रिनसट पठाइदे** |
| `pubg kheldai thiye` | **पब्लिङ** | **पब्जी** |

## What we learned

### 1. Realistic chat data is the biggest lever

- **v1** used a few hundred hand-written seed sentences and Nepali Wikipedia text, romanised by a rule-based
  "noisy romaniser" (random `chh/ch/x`, `aa/a`, `w/b/v`, dropped schwas, glued particles…).
  It learned the mechanics but failed on real chat ("बुझिसमा" for `bujhis ma`, made-up spellings).
- **v2** added real human spellings from [AI4Bharat Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar)
  (Nepali word pairs) and more slang. It fixed specific words but barely moved the chat error rate
  (19.0% → 18.6%), because Aksharantar is mostly formal vocabulary and some of its spellings clash
  with chat usage (`talai` → तलाई rather than तँलाई).
- **v3/v4** added chat vocabulary and **realistic chat messages written by an LLM (Gemini)** in
  roman ⇄ Devanagari pairs, themed around friends, family, romance, gaming, work abroad, social
  media comments, arguments, short replies, and *targeted ambiguity* (`ma` = म / -मा,
  `ho` = हो / हौ, `saya` = सय / साया, `pani` = पनि / पानी …). Half the time the model sees the
  LLM's own romanisation, half the time a fresh noisy romanisation of the same sentence. This is
  what moved the error rate from 18.6% to 7.0%.
- A deliberately **ambiguity-focused batch** and a **subject–verb agreement batch** fixed
  context errors (हो/हौ, सय/साया) that v3 had regressed on.

### 2. Tokenizer efficiency for Devanagari (speed)

Tokens needed for the same 400 Devanagari validation sentences:

| Tokenizer | Tokens | Characters per token |
|---|---|---|
| Qwen2.5 / Qwen3 | 17 973 | 1.04 |
| SmolLM2 | 21 777 | 0.85 |
| Llama 3.2 | 10 829 | 1.72 |
| Phi-4-mini | 7 308 | 2.55 |
| Gemma 3 | 7 000 | 2.66 |

Decoding is one step per token, so Gemma writes the same sentence in ~2.6× fewer steps. That made
Gemma 270M 2.4× faster than Qwen 0.5B. But **Gemma 270M was clearly less accurate** (it even left
Latin letters in some outputs), and **Gemma 1B** was close to but still behind Qwen 0.5B while using
twice the memory and being no faster (each step costs more). For this task, at this size, Qwen 0.5B
learned the most per parameter.

### 3. Making a 0.5B model fast

Plain greedy decoding was ~5 ms per output token (≈1 token per character), too slow for long lines.

- **Prefix KV-cache reuse:** the system prompt's KV cache is computed once and trimmed back after
  every request, so only the user's tokens are prefilled.
- **Speculative decoding with a lexicon draft:** a word-level lexicon (roman → Devanagari, built from
  the training data) plus simple ITRANS rules produces a cheap guess; a prompt-lookup matcher
  proposes up to 10 tokens and the model verifies them in one forward pass. Output is identical to
  greedy decoding; ~5 tokens are accepted per pass → **~1.5 ms per token, ~3× faster**.
- **Chunking long inputs** at sentence boundaries stopped the small model from skipping a clause
  between repeated words.

Sub-60 ms holds for short chat lines; a 150-token paragraph takes ~220 ms.

### 4. Training stability on a 16 GB Mac

- LR **2e-4** was fine on the small synthetic set but **diverged to NaN** after ~150 updates on the
  larger, more varied v2 data. **1e-4 with a 200-update warmup** and cosine decay was stable for
  every Qwen run.
- Resuming from a checkpoint restarts AdamW, so resumes need a lower LR and a warmup again.
- Batch 16 hit a Metal out-of-memory error; **8 × 2 gradient accumulation** fixed it.
- **Gemma 1B** ran out of memory even at batch 8: its 262 k-token vocabulary makes the logits huge.
  **4 × 4** fixed it, and LR 1e-4 drifted upward, so it was finished at **5e-5**.
- A NaN check before fusing (`train_and_fuse.sh`) prevents shipping a broken model.

### 5. Re-quantising after fusing costs accuracy

`mlx_lm fuse` on a 4-bit base merges the LoRA update into the weights and rounds the result back
to 4 bits, which also rounds the learned change. Fusing the same v4 adapter with `--dequantize`
(bf16 weights, 988 MB) scored **5.9% CER and 92/198 exact versus 7.0% and 88/198** for the 4-bit
fused model. The 4-bit model stays the default on the Mac for speed and memory; on other platforms
the bf16 version is both portable and more accurate. Keeping the adapter unfused at inference
(`mlx_lm.load(base, adapter_path=...)`) would probably recover most of this on MLX too, at some
speed cost; we did not measure it.

### 6. A correction loop beats chasing the last errors in training

The web page lets the user edit a wrong output and press **Save fix**. Word-level fixes apply
instantly (`data/word_overrides.txt`) when the alignment is certain; whole corrected messages go to
`data/corrections.txt` and get extra weight in the next training run. Word overrides are
context-free, so words whose meaning depends on context (`ma` = म / -मा, `ho`, `saya` …) are only
learned through training, never pinned.

## Evaluation caveats

- **The 198 test messages and their references were written by an LLM (Gemini)**, in the same
  style as the training messages (held out by a stable hash, never trained on). They are in
  `chat_data/` (none were among the removed slur lines), and `python eval.py <model folders>`
  reproduces the CER and exact-match numbers above. They are realistic
  but not real user data, and the references carry Gemini's spelling and spacing habits
  (e.g. `अस्तिनै` vs `अस्ति नै`, `आउँदै छु` vs `आउँदैछु`), which count as errors here.
- The **11-sentence benchmark** is hand-written and small; v4 scores 5/11 exact on it, mostly due
  to spacing conventions, versus 10/11 for v2. Treat it as a latency test and smoke test.
- Numbers come from a single training run per model; Gemma 1B's run was interrupted and resumed.

## Data sources and licences

| Source | Used for | Licence |
|---|---|---|
| Hand-written seed sentences and lexicon (`generate_dataset.py`) | core examples, including informal and vulgar slang | this repo |
| [Nepali Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.ne`) | formal sentences | CC BY-SA 4.0 |
| [AI4Bharat Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar) (Nepali) | real romanised spellings | CC BY 4.0 |
| Gemini-generated chat words and messages ([`chat_data/`](chat_data/README.md)) | v3/v4 chat data and the test set | included, with 57 lines of rough slurs removed |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | base model | Apache 2.0 |
| [Gemma 3](https://ai.google.dev/gemma) | experiments | Gemma Terms of Use |

The downloaded corpora, generated training files and model weights are not committed; the scripts
re-create them. The chat data is in `chat_data/` (`words_*.txt`: `देवनागरी | spelling1, spelling2`;
`sents_*.txt`: `roman as typed ||| देवनागरी`). It was collected by asking Gemini for ~150 realistic
messages per theme, "exactly as Nepali people type them on Messenger/WhatsApp/TikTok", with messy
romanisation (`xa/cha/chha`, `k` for के, dropped vowels, merged particles, `ma` both as म and -मा)
and correct standard Devanagari with joined postpositions and English words in Devanagari.

## Reproduce

```bash
./setup.sh && source .venv/bin/activate
python generate_dataset.py --train-size 32000      # uses chat_data/ automatically
ITERS=3000 ./train_and_fuse.sh                     # ~2.5 h on an M4 for Qwen 0.5B
python server.py --benchmark --compare
python eval.py models/nepali-translit-0.5b         # CER / exact match on the held-out chat messages
```

Other base models (Gemma 1B needs smaller micro-batches and a lower LR on a 16 GB Mac):

```bash
BASE_MODEL=mlx-community/gemma-3-270m-it-qat-4bit NUM_LAYERS=18 ADAPTER_PATH=adapters/g270 FUSED_PATH=models/g270 ./train_and_fuse.sh
BASE_MODEL=mlx-community/gemma-3-1b-it-qat-4bit NUM_LAYERS=26 BATCH_SIZE=4 GRAD_ACCUM=4 LEARNING_RATE=5e-5 ADAPTER_PATH=adapters/g1b FUSED_PATH=models/g1b ./train_and_fuse.sh
python server.py --model models/g270 --benchmark
```
