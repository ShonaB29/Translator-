# Step 1: download the model and compress it (needs torch, only here)
FROM python:3.11-slim AS build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN ct2-transformers-converter --model Helsinki-NLP/opus-mt-en-dra --output_dir /model --quantization int8
RUN python -c "from transformers import AutoTokenizer as T; T.from_pretrained('Helsinki-NLP/opus-mt-en-dra').save_pretrained('/model')"

# Step 2: the small image that actually runs
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=build /model /model
COPY . .
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}
