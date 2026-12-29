import os
import re
import threading
from pathlib import Path

import ctranslate2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

BASE = Path(__file__).parent
MODEL_DIR = os.getenv("MODEL_DIR", "/model")

# Compressed (int8) copy of opus-mt-en-dra, made while the Docker image is built
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
translator = ctranslate2.Translator(MODEL_DIR, device="cpu", compute_type="int8",
                                    inter_threads=1, intra_threads=1)
lock = threading.Lock()

app = FastAPI(title="Shona Bhaskar Translator")


class Request(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def translate_sentence(sentence: str) -> str:
    # >>tam<< tells the model to output Tamil
    ids = tokenizer.encode(f">>tam<< {sentence}", truncation=True, max_length=512)
    source = tokenizer.convert_ids_to_tokens(ids)
    result = translator.translate_batch([source], beam_size=2, max_decoding_length=512)
    target = tokenizer.convert_tokens_to_ids(result[0].hypotheses[0])
    return tokenizer.decode(target, skip_special_tokens=True)


def translate_text(text: str) -> str:
    lines = []
    for line in text.split("\n"):
        # One sentence at a time, so that sentences are not dropped
        parts = [s for s in re.split(r"(?<=[.!?])\s+", line.strip()) if s]
        lines.append(" ".join(translate_sentence(s) for s in parts))
    return "\n".join(lines)


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.post("/api/translate")
def translate(req: Request):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Please type something to translate.")
    with lock:
        return {"translation": translate_text(text)}
