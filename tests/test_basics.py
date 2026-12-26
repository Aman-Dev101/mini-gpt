import torch
from tokenizer import CharTokenizer
from quantize import quantize, dequantize

def test_tokenizer_roundtrip():
    tok = CharTokenizer("hello world")
    assert tok.decode(tok.encode("hello")) == "hello"

def test_quantize_error_is_small():
    w = torch.randn(8, 8)
    packed = quantize({"w": w})
    restored = dequantize(packed)["w"]
    scale = packed["w"][1]
    assert ((w - restored).abs() <= scale / 2 + 1e-6).all()

def test_quantize_keeps_vectors():
    v = torch.randn(8)
    assert torch.equal(dequantize(quantize({"v": v}))["v"], v)