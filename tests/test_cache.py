import torch
from model import GPT

def test_cache_matches_full_forward():
    torch.manual_seed(0)
    model = GPT(65).eval()
    ids = torch.randint(65, (1, 10))
    full = model(ids)[0]
    cache = model.new_cache()
    model(ids[:, :5], cache=cache)
    for i in range(5, 10):
        step = model(ids[:, i:i + 1], cache=cache)[0]
        assert torch.allclose(step[:, 0], full[:, i], atol=1e-5)