"""Build the browser model (web/index.html) from the standard-weights model.

    pip install optimum-onnx onnxruntime onnx onnx_ir   # transformers 4.x, in a separate venv
    optimum-cli export onnx --model nirdeshacharya/nepali-translit-0.5b \
        --task text-generation-with-past --dtype fp32 onnx_fp32
    python web/export_onnx.py onnx_fp32 onnx_web

Steps: 4-bit weight-only quantisation of every MatMul (block 32, symmetric), then the token
embedding as int8 with one scale per row, looked up with standard Gather/Cast/Mul ops.
ONNX Runtime Web's WebAssembly backend has no 4-bit embedding kernel (GatherBlockQuantized),
so this keeps one file that runs on both WebGPU and WebAssembly (~450 MB).
Copy tokenizer.json, draft_lexicon.json and config files next to onnx/, and use a
tokenizer_config.json with the chat template embedded (transformers.js reads it from there).
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
(dst / "onnx").mkdir(parents=True, exist_ok=True)

# 1. 4-bit MatMuls (attention, MLP, lm_head).
axes = (("MatMul", 0),)
cfg = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, op_types_to_quantize=("MatMul",), quant_axes=axes)
q = MatMulNBitsQuantizer(onnx.load(src / "model.onnx"), block_size=32, is_symmetric=True,
                         op_types_to_quantize=("MatMul",), quant_axes=axes, algo_config=cfg)
q.process()
m = q.model.model

# 2. int8 embedding with per-row scales.
g = m.graph
emb = next(t for t in g.initializer if t.name == "model.embed_tokens.weight")
if emb.data_location == TensorProto.EXTERNAL:
    onnx.external_data_helper.load_external_data_for_tensor(emb, str(src))
W = numpy_helper.to_array(emb).astype(np.float32)
scale = np.maximum(np.abs(W).max(axis=1, keepdims=True), 1e-8) / 127.0
Q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
node = next(n for n in g.node if n.op_type == "Gather" and n.input[0] == emb.name)
ids, out = node.input[1], node.output[0]
idx = list(g.node).index(node)
g.node.remove(node)
for k, n in enumerate([
    helper.make_node("Gather", ["emb_q8", ids], ["emb_rows_q8"], name="emb_gather_q8", axis=0),
    helper.make_node("Cast", ["emb_rows_q8"], ["emb_rows_f"], name="emb_cast", to=TensorProto.FLOAT),
    helper.make_node("Gather", ["emb_scale", ids], ["emb_rows_scale"], name="emb_gather_scale", axis=0),
    helper.make_node("Mul", ["emb_rows_f", "emb_rows_scale"], [out], name="emb_dequant"),
]):
    g.node.insert(idx + k, n)
keep = [t for t in g.initializer if t.name != emb.name]
del g.initializer[:]
g.initializer.extend(keep)
g.initializer.extend([numpy_helper.from_array(Q, "emb_q8"), numpy_helper.from_array(scale.astype(np.float32), "emb_scale")])
onnx.checker.check_model(m)
onnx.save_model(m, dst / "onnx" / "model_q4e8.onnx")
print("wrote", dst / "onnx" / "model_q4e8.onnx")
