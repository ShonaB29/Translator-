from pathlib import Path

from deep_translator import GoogleTranslator
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE = Path(__file__).parent
app = FastAPI(title="Shona Bhaskar Translator")


class Request(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.post("/api/translate")
def translate(req: Request):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Please type something to translate.")
    try:
        result = GoogleTranslator(source="en", target="ta").translate(text)
    except Exception as error:
        print("Translation failed:", error)
        raise HTTPException(502, "Translation service is unavailable.")
    return {"translation": result}
