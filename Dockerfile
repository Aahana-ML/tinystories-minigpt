FROM python:3.11-slim

WORKDIR /app

# Install lightweight CPU PyTorch from the official wheel index
RUN pip install --no-cache-dir torch --index-url https://pytorch.org
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your app, model classes, frontend, and saved weights
COPY model.py app.py index.html tinoystories_gpt_v2.zip ./

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
