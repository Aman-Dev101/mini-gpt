import argparse
import torch
from model import GPT
from dataset import get_batch, tok

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=300)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = GPT(tok.vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

@torch.no_grad()
def val_loss():
    model.eval()
    losses = []
    for _ in range(20):
        x, y = get_batch("val", batch_size=32)
        losses.append(model(x.to(device), y.to(device))[1].item())
    model.train()
    return sum(losses) / len(losses)

for step in range(args.steps + 1):
    if step % 100 == 0:
        print(f"step {step}: val loss {val_loss():.3f}")
        torch.save({"model": model.state_dict()}, "gpt.pt")
    x, y = get_batch("train", batch_size=32)
    _, loss = model(x.to(device), y.to(device))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()