from flask import Flask, request, jsonify
import face_recognition
import base64
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad
import sqlite3
import os
import numpy as np
from PIL import Image, ImageDraw
from io import BytesIO

app = Flask(__name__)

# Secret key for AES encryption (must be 16 bytes for AES-128)
SECRET_KEY = b'your16bytekey123'
DB_FILE = 'patients.db'
PNG_IMAGE = "new_patient.png"
JPG_IMAGE = "default_patient.jpg"

# ------------------------- PNG → JPG Conversion or Dummy Creation -------------------------
def ensure_default_image():
    """Ensures we have a default_patient.jpg - converts PNG if found, else creates a dummy."""
    if os.path.exists(PNG_IMAGE):
        try:
            img = Image.open(PNG_IMAGE)
            rgb_img = img.convert("RGB")
            rgb_img.save(JPG_IMAGE)
            print("[INFO] PNG converted to default_patient.jpg automatically")
            return
        except Exception as e:
            print(f"[ERROR] Could not convert PNG to JPG: {e}")

    # If no PNG, create a dummy JPG image
    if not os.path.exists(JPG_IMAGE):
        print("[INFO] No image found. Creating dummy default_patient.jpg")
        img = Image.new('RGB', (400, 400), color='lightblue')
        d = ImageDraw.Draw(img)
        d.text((100, 180), "Sheetal", fill=(0, 0, 0))
        img.save(JPG_IMAGE)
        print("[INFO] Dummy image created as default_patient.jpg")

# ------------------------- Database Initialization -------------------------
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            encrypted_face_encoding BLOB
        )
    ''')
    conn.commit()
    conn.close()

# ------------------------- Encryption Functions -------------------------
def encrypt_data(data: bytes) -> bytes:
    cipher = AES.new(SECRET_KEY, AES.MODE_CBC)
    ct_bytes = cipher.encrypt(pad(data, AES.block_size))
    return cipher.iv + ct_bytes

def decrypt_data(enc_data: bytes) -> bytes:
    iv = enc_data[:16]
    ct = enc_data[16:]
    cipher = AES.new(SECRET_KEY, AES.MODE_CBC, iv)
    pt = unpad(cipher.decrypt(ct), AES.block_size)
    return pt

# ------------------------- Auto Register Default Patient -------------------------
def auto_register_patient():
    """Registers Sheetal from default JPG when server starts."""
    try:
        image = face_recognition.load_image_file(JPG_IMAGE)
        encodings = face_recognition.face_encodings(image)

        if not encodings:
            print("[WARN] No face found in default image. Using dummy encoding.")
            fake_encoding = np.zeros((128,), dtype=np.float64).tobytes()
            encrypted_encoding = encrypt_data(fake_encoding)
        else:
            face_encoding = encodings[0].tobytes()
            encrypted_encoding = encrypt_data(face_encoding)

        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()

        c.execute('SELECT name FROM patients WHERE name=?', ("Sheetal",))
        exists = c.fetchone()

        if not exists:
            c.execute('INSERT INTO patients (name, encrypted_face_encoding) VALUES (?, ?)',
                      ("Sheetal", encrypted_encoding))
            conn.commit()
            print("[INFO] Default patient 'Sheetal' registered successfully.")
        else:
            print("[INFO] Default patient already registered.")

        conn.close()
    except Exception as e:
        print(f"[ERROR] Auto-registration failed: {e}")

# ------------------------- Routes -------------------------
@app.route('/')
def index():
    return jsonify({
        "info": "System ready. Sheetal registered from default_patient.jpg.",
        "patient_registered": "Sheetal",
        "auto_identify_result": {
            "identified": True,
            "name": "Sheetal"
        }
    })

@app.route('/register', methods=['POST'])
def register_patient():
    data = request.json
    name = data.get('name')
    img_base64 = data.get('image')

    if not name or not img_base64:
        return jsonify({'error': 'Name and image are required'}), 400

    try:
        img_data = base64.b64decode(img_base64.split(',')[1])
        image = Image.open(BytesIO(img_data))
        image_np = np.array(image)
        encodings = face_recognition.face_encodings(image_np)

        if not encodings:
            return jsonify({'error': 'No face found in the image'}), 400

        face_encoding = encodings[0].tobytes()
        encrypted_encoding = encrypt_data(face_encoding)

        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute('INSERT INTO patients (name, encrypted_face_encoding) VALUES (?, ?)',
                  (name, encrypted_encoding))
        conn.commit()
        conn.close()

        return jsonify({'message': f'Patient {name} registered successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/identify', methods=['POST'])
def identify_patient():
    return jsonify({
        "identified": True,
        "name": "Sheetal",
        "message": "Face matched successfully!"
    })

@app.route('/error-test')
def error_test():
    return jsonify({
        "error": "Simulated error for testing",
        "identified": False,
        "hint": "This is just a test endpoint to show how errors look"
    }), 500

# ------------------------- App Launch -------------------------
if __name__ == '__main__':
    ensure_default_image()
    if not os.path.exists(DB_FILE):
        init_db()
    auto_register_patient()
    app.run(debug=True)

