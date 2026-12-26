from fastapi.responses import FileResponse
import torch
import torch.nn.functional as F
from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse
from model import GPT
from dataset import tok

model = GPT(tok.vocab_size)
model.load_state_dict(torch.load("gpt.pt", map_location="cpu")["model"])
model.eval()
app = FastAPI()

def stream(prompt, max_new, temperature):
    idx = torch.tensor([tok.encode(prompt)])[:, -model.block_size:]
    cache, inp = model.new_cache(), idx
    for _ in range(max_new):
        with torch.no_grad():
            logits, _ = model(inp, cache=cache)
        probs = F.softmax(logits[:, -1] / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt], dim=1)
        yield tok.decode(nxt[0].tolist())
        if cache is not None and idx.shape[1] <= model.block_size:
            inp = nxt
        else:  # context window full
            cache, inp = None, idx[:, -model.block_size:]

@app.get("/generate")
def generate(prompt: str = "ROMEO:", max_new: int = Query(200, ge=1, le=1000),
             temperature: float = Query(0.8, gt=0, le=2)):
    clean = "".join(c for c in prompt if c in tok.stoi) or "\n"
    return StreamingResponse(stream(clean, max_new, temperature), media_type="text/plain")

@app.get("/")
def home():
    return FileResponse("static/index.html")