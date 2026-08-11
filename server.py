from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np
from insightface.app import FaceAnalysis
import sqlite3
import pickle

app = FastAPI()
face_app = FaceAnalysis(providers=['CPUExecutionProvider'])
face_app.prepare(ctx_id=-1, det_size=(640, 640))

conn = sqlite3.connect('faces.db', check_same_thread=False)
conn.execute('CREATE TABLE IF NOT EXISTS faces (name TEXT, embedding BLOB)')
conn.commit()

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

@app.post("/enroll")
async def enroll(name: str, file: UploadFile = File(...)):
    img_bytes = await file.read()
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    faces = face_app.get(img)
    if not faces:
        return {"error": "лицо не найдено"}
    emb = faces[0].embedding
    conn.execute('INSERT INTO faces VALUES (?, ?)', (name, pickle.dumps(emb)))
    conn.commit()
    return {"status": "ok", "name": name}

@app.post("/recognize")
async def recognize(file: UploadFile = File(...)):
    img_bytes = await file.read()
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    faces = face_app.get(img)
    if not faces:
        return {"error": "лицо не найдено"}
    face = faces[0]
    query_emb = face.embedding

    best_name, best_score = None, -1
    for name, emb_blob in conn.execute('SELECT name, embedding FROM faces'):
        emb = pickle.loads(emb_blob)
        score = cosine_sim(query_emb, emb)
        if score > best_score:
            best_name, best_score = name, score

    bbox = face.bbox.tolist()

    if best_score > 0.5:
        return {"match": best_name, "confidence": float(best_score), "bbox": bbox}
    return {"match": None, "confidence": float(best_score), "bbox": bbox}
