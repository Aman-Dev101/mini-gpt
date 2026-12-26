import torch
import torch.nn.functional as F
from model import GPT
from dataset import tok

model = GPT(tok.vocab_size)
model.load_state_dict(torch.load("gpt.pt", map_location="cpu")["model"])
model.eval()

@torch.no_grad()
def generate(prompt, max_new=300):
    idx = torch.tensor([tok.encode(prompt)])
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.block_size:])
        probs = F.softmax(logits[:, -1], dim=-1)
        idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    return tok.decode(idx[0].tolist())

if __name__ == "__main__":
    print(generate("ROMEO:"))