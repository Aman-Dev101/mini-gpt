import torch
import torch.nn as nn
import torch.nn.functional as F

class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x, cache=None):
        T = x.shape[1]
        k, q, v = self.key(x), self.query(x), self.value(x)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=1)
                v = torch.cat([cache["v"], v], dim=1)
            cache["k"], cache["v"] = k, v
        scores = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        if T > 1:
            scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        return F.softmax(scores, dim=-1) @ v 
class MultiHead(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(n_embd, n_embd // n_head, block_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x, cache=None):   # MultiHead
        caches = cache or [None] * len(self.heads)
        return self.proj(torch.cat([h(x, c) for h, c in zip(self.heads, caches)], dim=-1))
class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHead(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
                                nn.Linear(4 * n_embd, n_embd))

    def forward(self, x, cache=None):   # Block
        x = x + self.attn(self.ln1(x), cache)
        return x + self.ff(self.ln2(x))
    
class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd=128, n_head=4, n_layer=4, block_size=64):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def new_cache(self):
        return [[{} for _ in b.attn.heads] for b in self.blocks]

    def forward(self, idx, targets=None, cache=None):
        start = cache[0][0]["k"].shape[1] if cache and "k" in cache[0][0] else 0
        positions = torch.arange(start, start + idx.shape[1], device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)
        for i, block in enumerate(self.blocks):
            x = block(x, cache[i] if cache else None)
        logits = self.head(self.ln(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss
if __name__ == "__main__":
    head = Head(n_embd=32, head_size=16, block_size=64)
    x = torch.randn(2, 8, 32)
    print(head(x).shape)
    changed = x.clone()
    changed[:, -1] = 0
    print("No peeking ahead:", torch.allclose(head(x)[:, :-1], head(changed)[:, :-1]))
    block = Block(n_embd=32, n_head=4, block_size=64)
    print(block(x).shape)
    model = GPT(vocab_size=65)
    ids = torch.randint(65, (2, 8))
    logits, loss = model(ids, ids)
    print(logits.shape, loss.item())
    print("parameters:", sum(p.numel() for p in model.parameters()))