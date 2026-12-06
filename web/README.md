---
title: Nepalish to Devanagari
emoji: 🔤
colorFrom: red
colorTo: blue
sdk: static
pinned: false
license: apache-2.0
models:
- nirdeshacharya/nepali-translit-0.5b-onnx
short_description: Romanised Nepali to Devanagari, runs in your browser
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
---

Type Nepali the way you text it and get Devanagari. The model
([nirdeshacharya/nepali-translit-0.5b-onnx](https://huggingface.co/nirdeshacharya/nepali-translit-0.5b-onnx),
~450 MB, downloaded once) runs entirely in your browser with ONNX Runtime Web: WebGPU where
available, otherwise multi-threaded WebAssembly. Nothing you type leaves your device.

Code, data and findings: <https://github.com/nirdeshacharya/nepali-translit-mlx>
