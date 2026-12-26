import time
import torch
from model import GPT
from dataset import tok

model = GPT(tok.vocab_size)
model.load_state_dict(torch.load("gpt.pt", map_location="cpu")["model"])
model.eval()

@torch.no_grad()
def run(use_cache):
    idx = torch.tensor([tok.encode("ROMEO:")])
    cache = model.new_cache() if use_cache else None
    for i in range(model.block_size - 6):
        inp = idx[:, -1:] if use_cache and i > 0 else idx
        logits, _ = model(inp, cache=cache)
        idx = torch.cat([idx, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return idx

assert torch.equal(run(False), run(True)), "cache changes the output"
tokens = model.block_size - 6
for use_cache in (False, True):
    start = time.perf_counter()
    for _ in range(20):
        run(use_cache)
    speed = 20 * tokens / (time.perf_counter() - start)
    print(f"{'with' if use_cache else 'without'} cache: {speed:.0f} tokens/s")