from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch
import tiktoken
from model import MiniGPT

app = FastAPI(title="TinyStories MiniGPT API")

device = "cuda" if torch.cuda.is_available() else "cpu"
enc = tiktoken.get_encoding("gpt2")

model = MiniGPT().to(device)
model.load_state_dict(torch.load("tinystories_gpt_v2.zip", map_location=device, weights_only=True))
model.eval()

class StoryRequest(BaseModel):
    prompt: str = "Once Upon a time"
    max_tokens: int = 180
    temperature: float = 0.75
    top_k: int = 40

@app.get("/")
def home():
    return FileResponse("index.html")

@app.post("/generate")
def generate_story(req: StoryRequest):
    prompt_text = req.prompt.strip() or "Once upon a time"
    tokens = enc.encode(prompt_text, allowed_special={"<|endoftext|>"})
    context = torch.tensor([tokens], dtype=torch.long, device=device) 

    output_ids = model.generate(
        context,
        max_new_tokens=req.max_tokens,
        temperature=req.temperature,
        top_k=req.top_k
    )[0].tolist()

    story = enc.decode(output_ids).split("<|endoftext|>")[0]
    return {"story": story}
