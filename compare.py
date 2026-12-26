import torch
from model import GPT
from dataset import get_batch, tok
from quantize import dequantize

def val_loss(state):
    model = GPT(tok.vocab_size)
    model.load_state_dict(state)
    model.eval()
    torch.manual_seed(0)
    with torch.no_grad():
        losses = [model(*get_batch("val", batch_size=32))[1].item() for _ in range(100)]
    return sum(losses) / len(losses)

full = torch.load("gpt.pt", map_location="cpu")["model"]
small = dequantize(torch.load("gpt_int8.pt", map_location="cpu"))
print(f"float32 loss: {val_loss(full):.4f}")
print(f"int8 loss:    {val_loss(small):.4f}")