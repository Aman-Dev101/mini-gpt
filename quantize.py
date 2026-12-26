import os
import torch

def quantize(state):
    packed = {}
    for name, w in state.items():
        if w.dim() == 2:
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
            packed[name] = ((w / scale).round().to(torch.int8), scale)
        else:
            packed[name] = w
    return packed

def dequantize(packed):
    return {name: v[0].float() * v[1] if isinstance(v, tuple) else v
            for name, v in packed.items()}

if __name__ == "__main__":
    state = torch.load("gpt.pt", map_location="cpu")["model"]
    torch.save(quantize(state), "gpt_int8.pt")
    for f in ("gpt.pt", "gpt_int8.pt"):
        print(f, round(os.path.getsize(f) / 1e6, 2), "MB")