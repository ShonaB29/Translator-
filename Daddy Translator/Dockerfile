# Step 1: download the model and compress it (needs torch, only here)
FROM python:3.11-slim AS build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the model, then re-save its old-format weights
RUN python -c "from huggingface_hub import snapshot_download as d; d('Helsinki-NLP/opus-mt-en-dra', local_dir='/src', allow_patterns=['*.json','*.spm','pytorch_model.bin'])"
RUN python -c "import torch; f='/src/pytorch_model.bin'; torch.save(torch.load(f, map_location='cpu', weights_only=False), f)"

RUN ct2-transformers-converter --model /src --output_dir /model --quantization int8
RUN python -c "from transformers import AutoTokenizer as T; T.from_pretrained('/src').save_pretrained('/model')"

# Step 2: the small image that actually runs
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=build /model /model
COPY . .
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}
