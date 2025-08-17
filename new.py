import base64
import json
import os
import time
import hashlib
from datetime import datetime
from io import BytesIO
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from fastapi import FastAPI, HTTPException, Depends, Body
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator  # ✅ updated for Pydantic v2

from sqlalchemy import (
    create_engine, Column, Integer, String, LargeBinary, DateTime, ForeignKey, Boolean, Text, Float
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, Session

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# ----------------------------- Config -----------------------------
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./patients.db")
ACTIVE_KEY_ID = os.getenv("ACTIVE_KEY_ID")
BIOMETRIC_KEYS = os.getenv("BIOMETRIC_KEYS")
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.38"))  # tune via ROC on your data
TOP_K_DEFAULT = int(os.getenv("TOP_K", "3"))

# Parsed keyring
try:
    _KEYRING = {k: base64.b64decode(v) for k, v in json.loads(BIOMETRIC_KEYS).items()}
except Exception:
    _KEYRING = {}

if ACTIVE_KEY_ID and ACTIVE_KEY_ID not in _KEYRING:
    # Allow startup but warn in logs; encryption will fail until keys set
    print("[WARN] ACTIVE_KEY_ID not present in BIOMETRIC_KEYS. Set env vars before registering new data.")

# ----------------------------- DB Setup -----------------------------
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

class Patient(Base):
    __tablename__ = "patients"
    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(String, unique=True, index=True)  # hospital MRN or internal ID
    name_enc = Column(LargeBinary, nullable=False)
    name_key_id = Column(String, nullable=False)
    consent = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    templates = relationship("FaceTemplate", back_populates="patient", cascade="all, delete-orphan")

class FaceTemplate(Base):
    __tablename__ = "face_templates"
    id = Column(Integer, primary_key=True, index=True)
    patient_pk = Column(Integer, ForeignKey("patients.id", ondelete="CASCADE"))
    enc = Column(LargeBinary, nullable=False)  # AES-GCM blob (nonce|tag|ct)
    key_id = Column(String, nullable=False)
    model = Column(String, default="unknown")
    dim = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    patient = relationship("Patient", back_populates="templates")

class AuditLog(Base):
    __tablename__ = "audit_log"
    id = Column(Integer, primary_key=True, index=True)
    actor = Column(String, default="system")  # TODO: replace with authenticated user id
    action = Column(String)  # register|identify|consent|delete
    ts = Column(DateTime, default=datetime.utcnow)
    ip = Column(String, default="-")
    details = Column(Text)  # JSON string (no sensitive raw data)
    payload_hash = Column(String, index=True)  # SHA256 of input image or patient_id

Base.metadata.create_all(bind=engine)

# ----------------------------- Crypto Helpers (AES-GCM) -----------------------------

def _get_key(key_id: str) -> bytes:
    if key_id not in _KEYRING:
        raise HTTPException(status_code=500, detail=f"Key id {key_id} not available")
    key = _KEYRING[key_id]
    if len(key) not in (16, 24, 32):
        raise HTTPException(status_code=500, detail="Invalid AES key length")
    return key


def encrypt_aead(plaintext: bytes, key_id: Optional[str] = None) -> Tuple[str, bytes]:
    kid = key_id or ACTIVE_KEY_ID
    key = _get_key(kid)
    aes = AESGCM(key)
    nonce = os.urandom(12)
    ct = aes.encrypt(nonce, plaintext, None)  # returns ct|tag
    return kid, nonce + ct  # store as one blob


def decrypt_aead(blob: bytes, key_id: str) -> bytes:
    key = _get_key(key_id)
    aes = AESGCM(key)
    nonce, rest = blob[:12], blob[12:]
    return aes.decrypt(nonce, rest, None)

# ----------------------------- Embedding Backend -----------------------------
# We prefer InsightFace (ArcFace). If unavailable, fallback to face_recognition.

_EMBEDDING_BACKEND = "unknown"

try:
    import insightface  # type: ignore
    from insightface.app import FaceAnalysis  # type: ignore
    _insight_app: Optional[FaceAnalysis] = None

    def _init_insight():
        global _insight_app
        if _insight_app is None:
            _insight_app = FaceAnalysis(name="buffalo_l")  # good default
            _insight_app.prepare(ctx_id=0 if os.getenv("GPU", "0") == "1" else -1)

    def image_to_embedding(img: Image.Image) -> Tuple[np.ndarray, str]:
        _init_insight()
        arr = np.asarray(img.convert("RGB"))
        faces = _insight_app.get(arr)
        if not faces:
            raise ValueError("No face detected")
        # Use the largest face
        face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
        return face.normed_embedding.astype(np.float32), "insightface_arcface_512"

    _EMBEDDING_BACKEND = "insightface"
except Exception:
    try:
        import face_recognition  # type: ignore

        def image_to_embedding(img: Image.Image) -> Tuple[np.ndarray, str]:
            arr = np.asarray(img.convert("RGB"))
            boxes = face_recognition.face_locations(arr, model="hog")
            if not boxes:
                raise ValueError("No face detected")
            encs = face_recognition.face_encodings(arr, boxes, num_jitters=1, model="large")
            if not encs:
                raise ValueError("No face encoding produced")
            return np.asarray(encs[0], dtype=np.float32), "dlib_face_recognition_128"

        _EMBEDDING_BACKEND = "face_recognition"
    except Exception:
        def image_to_embedding(img: Image.Image) -> Tuple[np.ndarray, str]:
            raise RuntimeError("No embedding backend available. Install insightface or face_recognition.")

# ----------------------------- Utils -----------------------------

def b64_to_bytes(b64str: str) -> bytes:
    if "," in b64str:
        b64str = b64str.split(",", 1)[1]
    return base64.b64decode(b64str)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)

# ----------------------------- Schemas -----------------------------
class RegisterRequest(BaseModel):
    patient_id: str = Field(..., description="Hospital record number or unique ID")
    name: str = Field(..., description="Full name (will be encrypted at rest)")
    consent: bool = Field(..., description="Patient has provided consent")
    images: List[str] = Field(..., description="List of base64-encoded face images (data URLs allowed)")

    @field_validator("images")  # ✅ migrated to Pydantic v2
    def at_least_one(cls, v):
        if not v:
            raise ValueError("Provide at least one image")
        return v

class IdentifyRequest(BaseModel):
    image: str
    top_k: int = TOP_K_DEFAULT
    threshold: Optional[float] = None  # override default if provided
    include_name: bool = False

class ConsentRequest(BaseModel):
    patient_id: str
    consent: bool

class DeleteResponse(BaseModel):
    deleted: bool

# ----------------------------- FastAPI App -----------------------------
app = FastAPI(title="AI-Driven Patient Identification (Thesis-Grade)", version="1.0.0")

# Dependency to get DB session

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Simple audit helper

def audit(db: Session, action: str, payload_hash: str, details: dict):
    log = AuditLog(action=action, payload_hash=payload_hash, details=json.dumps(details))
    db.add(log)
    db.commit()

# ----------------------------- Endpoints -----------------------------
@app.get("/")
def root():
    return {
        "message": "Welcome to the AI Facial Biometrics API (FastAPI)",
        "embedding_backend": _EMBEDDING_BACKEND,
        "endpoints": {
            "POST /register": "Register a patient with consent and multiple images",
            "POST /identify": "Identify a patient from a face image",
            "POST /consent": "Update patient consent",
            "DELETE /patients/{patient_id}": "Delete patient and their templates",
            "GET /metrics": "Basic counts",
            "GET /audit": "View audit logs (demo)"
        }
    }

@app.post("/register")
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    if not _KEYRING or ACTIVE_KEY_ID not in _KEYRING:
        raise HTTPException(status_code=500, detail="Encryption keys not configured")
    # Enforce consent
    if not req.consent:
        raise HTTPException(status_code=400, detail="Consent is required for enrollment")

    # Check existing
    existing = db.query(Patient).filter(Patient.patient_id == req.patient_id).first()
    if existing:
        raise HTTPException(status_code=409, detail="Patient already exists. Use a different patient_id or delete first.")

    # Encrypt and store name
    name_key_id, name_blob = encrypt_aead(req.name.encode("utf-8"))
    patient = Patient(patient_id=req.patient_id, name_enc=name_blob, name_key_id=name_key_id, consent=True)
    db.add(patient)
    db.commit()
    db.refresh(patient)

    # Process images → embeddings
    saved = 0
    model_name = None
    for b64 in req.images:
        try:
            raw = b64_to_bytes(b64)
            payload_h = sha256_hex(raw)
            img = Image.open(BytesIO(raw)).convert("RGB")
            emb, model_name = image_to_embedding(img)
            # Normalize for cosine (especially if using dlib)
            if np.linalg.norm(emb) > 0:
                emb = emb / np.linalg.norm(emb)
            emb_bytes = emb.astype(np.float32).tobytes()
            kid, blob = encrypt_aead(emb_bytes)
            tpl = FaceTemplate(patient_pk=patient.id, enc=blob, key_id=kid, model=model_name or "unknown", dim=int(emb.shape[0]))
            db.add(tpl)
            db.commit()
            saved += 1
            audit(db, action="register", payload_hash=payload_h, details={"patient_id": req.patient_id, "model": model_name, "dim": int(emb.shape[0])})
        except Exception as e:
            # skip bad images but continue
            audit(db, action="register_error", payload_hash="-", details={"patient_id": req.patient_id, "error": str(e)})
            continue

    if saved == 0:
        # cleanup patient if nothing saved
        db.delete(patient)
        db.commit()
        raise HTTPException(status_code=400, detail="No valid face embeddings extracted from provided images")

    return {"message": "Patient registered", "patient_id": req.patient_id, "templates_saved": saved, "model": model_name}

@app.post("/identify")
def identify(req: IdentifyRequest, db: Session = Depends(get_db)):
    threshold = req.threshold if req.threshold is not None else MATCH_THRESHOLD
    try:
        raw = b64_to_bytes(req.image)
        payload_h = sha256_hex(raw)
        img = Image.open(BytesIO(raw)).convert("RGB")
        q_emb, model_name = image_to_embedding(img)
        if np.linalg.norm(q_emb) > 0:
            q_emb = q_emb / np.linalg.norm(q_emb)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    # Load all templates (for production: use vector DB / ANN index!)
    templates = db.query(FaceTemplate).all()
    if not templates:
        return {"identified": False, "reason": "no_templates"}

    # Compute similarities
    scores = []  # (patient_pk, template_id, score)
    for t in templates:
        try:
            emb_bytes = decrypt_aead(t.enc, t.key_id)
            emb = np.frombuffer(emb_bytes, dtype=np.float32)
            if t.dim and t.dim != emb.shape[0]:
                # dimension mismatch (different model) → skip or handle per-model index
                continue
            score = cosine_similarity(q_emb, emb)
            scores.append((t.patient_pk, t.id, score))
        except Exception:
            continue

    if not scores:
        return {"identified": False, "reason": "no_comparable_templates"}

    # Aggregate by patient: best-of-N policy
    by_patient = {}
    for pk, tid, s in scores:
        if pk not in by_patient or s > by_patient[pk][1]:
            by_patient[pk] = (tid, s)

    # Rank patients by best score
    ranked = sorted([(pk, tid, s) for pk, (tid, s) in by_patient.items()], key=lambda x: x[2], reverse=True)
    top_k = ranked[: max(1, req.top_k)]

    # Prepare response
    out = []
    best_match = None
    for pk, tid, s in top_k:
        pat = db.query(Patient).filter(Patient.id == pk).first()
        name = None
        if req.include_name and pat is not None:
            try:
                name = decrypt_aead(pat.name_enc, pat.name_key_id).decode("utf-8")
            except Exception:
                name = None
        item = {
            "patient_id": pat.patient_id if pat else None,
            "template_id": tid,
            "score": s,
        }
        if name:
            item["name"] = name
        out.append(item)
        if best_match is None:
            best_match = item

    identified = bool(best_match and best_match["score"] >= threshold)

    audit(db, action="identify", payload_hash=payload_h, details={"identified": identified, "best_score": best_match["score"] if best_match else None})

    return {
        "identified": identified,
        "threshold": threshold,
        "top_k": out,
        "backend": _EMBEDDING_BACKEND,
        "model": model_name,
    }

@app.post("/consent")
def update_consent(req: ConsentRequest, db: Session = Depends(get_db)):
    pat = db.query(Patient).filter(Patient.patient_id == req.patient_id).first()
    if not pat:
        raise HTTPException(status_code=404, detail="Patient not found")
    pat.consent = bool(req.consent)
    db.commit()
    audit(db, action="consent", payload_hash=sha256_hex(req.patient_id.encode()), details={"patient_id": req.patient_id, "consent": pat.consent})
    return {"patient_id": req.patient_id, "consent": pat.consent}

@app.delete("/patients/{patient_id}", response_model=DeleteResponse)
def delete_patient(patient_id: str, db: Session = Depends(get_db)):
    pat = db.query(Patient).filter(Patient.patient_id == patient_id).first()
    if not pat:
        raise HTTPException(status_code=404, detail="Patient not found")
    db.delete(pat)
    db.commit()
    audit(db, action="delete", payload_hash=sha256_hex(patient_id.encode()), details={"patient_id": patient_id})
    return DeleteResponse(deleted=True)

@app.get("/metrics")
def metrics(db: Session = Depends(get_db)):
    pc = db.query(Patient).count()
    tc = db.query(FaceTemplate).count()
    ac = db.query(AuditLog).count()
    return {"patients": pc, "templates": tc, "audits": ac}

@app.get("/audit")
def get_audit(db: Session = Depends(get_db)):
    # WARNING: In production, protect this with admin auth
    logs = db.query(AuditLog).order_by(AuditLog.ts.desc()).limit(200).all()
    return [{
        "id": l.id,
        "action": l.action,
        "ts": l.ts.isoformat(),
        "details": json.loads(l.details or "{}"),
    } for l in logs]
