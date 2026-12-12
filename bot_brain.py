from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from typing import List, Optional
import io, re, edge_tts
from pypdf import PdfReader

app = FastAPI(title="Bot Learning — Python AI Brain")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

VOICES = {
    ("bn-BD", "boy"): "bn-BD-PradeepNeural",
    ("bn-BD", "girl"): "bn-BD-NabanitaNeural",
    ("en-US", "boy"): "en-US-GuyNeural",
    ("en-US", "girl"): "en-US-JennyNeural",
}


class MemoryItem(BaseModel):
    question: Optional[str] = ""
    answer: Optional[str] = ""
    logic: Optional[str] = ""
    text: Optional[str] = ""
    keywords: Optional[List[str]] = []


class AskReq(BaseModel):
    query: str
    lang: str = "bn-BD"
    memory: List[MemoryItem] = []


class TtsReq(BaseModel):
    text: str
    lang: str = "bn-BD"
    char: str = "boy"


@app.get("/")
def health():
    return {"status": "online", "engine": "Bot Learning Python AI Brain"}


@app.post("/api/ask")
def ask_brain(req: AskReq):
    q = (req.query or "").strip().lower()
    words = [w for w in re.findall(r"\w+", q) if len(w) >= 2]
    best, best_score = None, 0.0
    for item in req.memory:
        qt = (item.question or "").lower()
        at = (item.answer or item.text or "").lower()
        lt = (item.logic or "").lower()
        kws = [k.lower() for k in (item.keywords or [])]
        score = 0.0
        if qt and (q in qt or qt in q):
            score += 10.0
        for w in words:
            stem = w[:-1] if len(w) > 4 else w
            if w in qt or (len(stem) >= 3 and stem in qt):
                score += 4.5
            if any(w in k or k in w or (len(stem) >= 3 and stem in k) for k in kws):
                score += 3.5
            if w in lt or (len(stem) >= 3 and stem in lt):
                score += 2.5
            if w in at:
                score += 1.0
        if score > best_score:
            best_score, best = score, item
    if best and best_score >= 2.0:
        return {"matched": True, "score": best_score, "reply": best.answer or best.text[:260]}
    fallback = (
        "আমি আপনার কথাটা পুরোপুরি বুঝতে পারিনি, আরেকটু স্পষ্ট করে বলবেন?"
        if req.lang == "bn-BD"
        else "I didn't quite catch that. Could you ask again?"
    )
    return {"matched": False, "score": 0, "reply": fallback}


@app.post("/api/tts")
async def neural_tts(req: TtsReq):
    voice = VOICES.get((req.lang, req.char), "bn-BD-PradeepNeural")
    comm = edge_tts.Communicate(req.text, voice)
    audio = bytearray()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    return Response(content=bytes(audio), media_type="audio/mpeg")


@app.post("/api/pdf-read")
async def read_pdf(file: UploadFile = File(...)):
    data = await file.read()
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for idx, page in enumerate(reader.pages, 1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append({"page": idx, "text": txt})
    return {"filename": file.filename, "total_pages": len(pages), "pages": pages}
