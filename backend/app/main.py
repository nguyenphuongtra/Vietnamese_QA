from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.qa import router as qa_router

app = FastAPI(
    title="Vietnamese Question Answering System",
    description="Document Retrieval + fine-tuned XLM-RoBERTa Extractive QA",
    version="2.0.0",
)

app.include_router(qa_router)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/css", StaticFiles(directory=str(STATIC_DIR / "css")), name="css")
app.mount("/js", StaticFiles(directory=str(STATIC_DIR / "js")), name="js")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "service": "Vietnamese QA"}
