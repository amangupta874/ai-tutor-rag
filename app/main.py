"""FastAPI server implementing the assignment endpoints: POST /upload, POST /chat, GET /images/{topic_id}."""
import os
import tempfile
import uuid
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from . import config as C, extract, chunker, llm, store, rag, images

app = FastAPI(title="AI Tutor (RAG + Images)")

os.makedirs(C.STATIC_IMAGES_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chat_model": C.CHAT_MODEL,
        "embed_model": C.EMBED_MODEL,
        "fake_models": C.FAKE_MODELS,
        "top_k": C.TOP_K,
        "min_sim": C.MIN_SIM,
        "img_min_sim": C.IMG_MIN_SIM,
    }


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")

    data = await file.read()
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        t.write(data)
        path = t.name

    topic_id = uuid.uuid4().hex[:12]
    try:
        pages = extract.extract_pages(path)
        pdf_images = extract.extract_images_from_pdf(path, topic_id)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    finally:
        if os.path.exists(path):
            os.unlink(path)

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")

    try:
        vecs = []
        for i in range(0, len(chunks), 16):  # batch to stay inside model limits
            vecs.append(llm.embed([c["text"] for c in chunks[i : i + 16]], mode="document"))
        matrix = np.vstack(vecs)

        if pdf_images:
            img_vecs = []
            for i in range(0, len(pdf_images), 16):
                img_vecs.append(images.build_image_index(pdf_images[i : i + 16]))
            store.save_images(topic_id, pdf_images, np.vstack(img_vecs))
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e

    store.save(topic_id, chunks, matrix)
    return {
        "topicId": topic_id,
        "pages": len(pages),
        "chunks": len(chunks),
        "images": len(pdf_images),
    }


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)


@app.post("/chat")
def chat(body: ChatIn):
    try:
        t = store.load(body.topicId)
    except ValueError as e:
        raise HTTPException(400, "Invalid topicId") from e

    if t is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")

    chunks, vecs = t
    q = body.question.strip()
    if not q:
        raise HTTPException(422, "Empty question")

    try:
        res = rag.answer(q, chunks, vecs)

        # Collect source pages from the top 2 retrieved chunks for figure page-alignment
        source_pages = set()
        for src in res["sources"][:2]:
            source_pages.update(src.get("pages", []))

        # Match only diagrams extracted from this uploaded PDF (works for any PDF)
        pdf_imgs, pdf_img_vecs = store.load_images(body.topicId)
        img = (
            images.pick_image(
                q,
                res["answer"],
                pdf_imgs,
                pdf_img_vecs,
                grounded=res["grounded"],
                source_pages=source_pages,
            )
            if (pdf_imgs and pdf_img_vecs is not None)
            else None
        )
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e

    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "grounded": res["grounded"],
        "debug": {"top_score": round(res["top_score"], 3)},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    try:
        t = store.load(topic_id)
    except ValueError as e:
        raise HTTPException(400, "Invalid topicId") from e

    if t is None:
        raise HTTPException(404, "Unknown topicId")

    pdf_imgs, _ = store.load_images(topic_id)
    return pdf_imgs


@app.get("/topics/{topic_id}/images/{filename}")
def serve_extracted_image(topic_id: str, filename: str):
    try:
        base_dir = os.path.join(store.tdir(topic_id), "images")
    except ValueError as e:
        raise HTTPException(400, "Invalid topicId") from e

    safe_name = os.path.basename(filename)
    if safe_name != filename or not safe_name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        raise HTTPException(400, "Invalid filename")

    file_path = os.path.join(base_dir, safe_name)
    if not os.path.exists(file_path):
        raise HTTPException(404, "Image not found")

    return FileResponse(file_path)
