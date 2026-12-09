import os
import urllib.request
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import torch
import tiktoken
import uvicorn
from model import MiniGPT

app = FastAPI(title="TinyStories MiniGPT API")

WEIGHTS_PATH = "tinystories_gpt_v2.zip"
HF_WEIGHTS_URL = "https://huggingface.co" + "/spaces/2-13aahana/tinystories-minigpt/resolve/main/tinystories_gpt_v2.zip"

if not os.path.exists(WEIGHTS_PATH):
    print("Downloading model weights from Hugging Face...")
    urllib.request.urlretrieve(HF_WEIGHTS_URL, WEIGHTS_PATH)
    print("Download complete!")

enc = tiktoken.get_encoding("gpt2")
device = "cuda" if torch.cuda.is_available() else "cpu"

model = MiniGPT()
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
model.to(device)
model.eval()

class StoryRequest(BaseModel):
    prompt: str = Field(default="Once upon a time, a curious little fox")
    temperature: float = Field(default=0.75, ge=0.1, le=2.0)
    max_tokens: int = Field(default=180, ge=10, le=500)

@app.get("/")
def serve_frontend():
    return FileResponse("index.html")

@app.post("/generate")
def generate_story(req: StoryRequest):
    prompt_text = req.prompt.strip() or "Once upon a time"
    tokens = enc.encode(prompt_text, allowed_special={"<|endoftext|>"})
    context = torch.tensor([tokens], dtype=torch.long, device=device)

    with torch.no_grad():
        output_ids = model.generate(
            context,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_k=40
        )[0].tolist()

    story = enc.decode(output_ids).split("<|endoftext|>")[0]
    return {
        "prompt": prompt_text,
        "story": story,
        "tokens_generated": len(output_ids) - len(tokens)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
