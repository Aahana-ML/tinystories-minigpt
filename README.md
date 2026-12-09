# 📖 TinyStories MiniGPT

A **17.6M-parameter Decoder-Only Transformer** built and trained from scratch in **PyTorch** on the **TinyStories** dataset to generate coherent, creative short stories.

---

## 🚀 Live Deployments

* **🌟 Primary Live Demo (Hugging Face ZeroGPU — Fast GPU Inference):**  
  👉 **[huggingface.co/spaces/2-13aahana/tinystories-minigpt](https://huggingface.co/spaces/2-13aahana/tinystories-minigpt)**  
  *Interactive Gradio web interface powered by NVIDIA H200 ZeroGPU for near-instant story generation.*

* **⚡ Full-Stack Web App & REST API (Render — FastAPI + Custom Frontend):**  
  👉 **[tinystories-minigpt-1.onrender.com](https://tinystories-minigpt-1.onrender.com)**  
  *Serves a custom `index.html` frontend alongside a FastAPI JSON endpoint (`POST /generate`) and interactive Swagger docs at `/docs`. (Note: Hosted on Render's free CPU tier—first request after idle may take ~30–50s to spin up.)*

---

## 🧠 Model Architecture & Details

* **Architecture:** Decoder-Only Transformer (GPT-style) implemented from scratch in PyTorch
* **Parameters:** ~17.6 Million
* **Tokenizer:** GPT-2 BPE (`tiktoken`, vocab size `50,257`)
* **Dataset:** [TinyStories](https://huggingface.co)
* **Sampling Strategy:** Temperature scaling + Top-k filtering (`top_k=40`)

---

## 🛠️ Tech Stack

* **Deep Learning & Tokenization:** PyTorch, `tiktoken`, NumPy
* **Demos & Serving:**
  * **Hugging Face Spaces:** Gradio + `@spaces.GPU` (ZeroGPU)
  * **Render Web Service:** FastAPI, Uvicorn, Pydantic, HTML/CSS/JS (`index.html`)

---

## 💻 Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/Aahana-ML/tinystories-minigpt
cd tinystories-minigpt
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Start the FastAPI Server
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```
*Note: On first run, `app.py` automatically downloads the trained checkpoint (`tinystories_gpt_v2.zip`) from Hugging Face if it is not already in your local folder.*

* **Web UI:** Open `http://localhost:8000`
* **API Docs (Swagger UI):** Open `http://localhost:8000/docs`

---

## 🔌 REST API Usage

Send a `POST` request to `/generate` on the Render deployment or local server:

```bash
curl -X POST "https://onrender.com" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Once upon a time, a curious little fox",
    "temperature": 0.75,
    "max_tokens": 120
  }'
```

**Sample Response:**
```json
{
  "prompt": "Once upon a time, a curious little fox",
  "story": "Once upon a time, a curious little fox lived in a big green forest...",
  "tokens_generated": 120
}
```

---

## 📂 Project Structure

```text
├── app.py               # FastAPI backend serving index.html & POST /generate
├── index.html           # Custom web interface for story generation
├── model.py             # Decoder-Only Transformer (MiniGPT) PyTorch definition
├── requirements.txt     # Python dependencies (CPU PyTorch, FastAPI, tiktoken)
└── README.md            # Project documentation
```

---

## 🙌 Acknowledgments

* Built and deployed with the help of **Google Gemini**.

