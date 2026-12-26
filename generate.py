import torch
import torch.nn.functional as F
from model import GPT
from dataset import tok

model = GPT(tok.vocab_size)
model.load_state_dict(torch.load("gpt.pt", map_location="cpu")["model"])
model.eval()

@torch.no_grad()
def generate(prompt, max_new=300, temperature=1.0, top_k=None):
    idx = torch.tensor([tok.encode(prompt)])
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.block_size:])
        logits = logits[:, -1] / temperature
        if top_k:
            smallest_kept = torch.topk(logits, top_k).values[:, -1:]
            logits = logits.masked_fill(logits < smallest_kept, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    return tok.decode(idx[0].tolist())

if __name__ == "__main__":
    for t in (0.5, 1.0, 1.5):
        print(f"\n--- temperature {t} ---")
        print(generate("ROMEO:", max_new=150, temperature=t, top_k=10))