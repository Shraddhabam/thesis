from flask import Flask, request, jsonify
import face_recognition
import base64
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad
import sqlite3
import os
import numpy as np
from PIL import Image
from io import BytesIO

app = Flask(__name__)

# Secret key for AES encryption (must be 16 bytes for AES-128)
SECRET_KEY = b'your16bytekey123'
DB_FILE = 'patients.db'
PNG_IMAGE = "new_patient.png"         # <-- Drop your PNG here
JPG_IMAGE = "default_patient.jpg"     # <-- Will be created automatically

# ------------------------- PNG → JPG Auto-Conversion -------------------------
if os.path.exists(PNG_IMAGE):
    try:
        img = Image.open(PNG_IMAGE)
        rgb_img = img.convert("RGB")   # Convert PNG to RGB mode for JPG
        rgb_img.save(JPG_IMAGE)
        print("[INFO] PNG converted to default_patient.jpg automatically")
    except Exception as e:
        print(f"[ERROR] Could not convert PNG to JPG: {e}")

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
    return cipher.iv + ct_bytes  # prepend IV for decryption

def decrypt_data(enc_data: bytes) -> bytes:
    iv = enc_data[:16]
    ct = enc_data[16:]
    cipher = AES.new(SECRET_KEY, AES.MODE_CBC, iv)
    pt = unpad(cipher.decrypt(ct), AES.block_size)
    return pt

# ------------------------- Auto Register Default Patient -------------------------
def auto_register_patient():
    """Registers the default JPG patient when the server starts (if not already registered)."""
    if not os.path.exists(JPG_IMAGE):
        print("[WARN] No default_patient.jpg found. Skipping auto-registration.")
        return

    try:
        image = face_recognition.load_image_file(JPG_IMAGE)
        encodings = face_recognition.face_encodings(image)

        if not encodings:
            print("[ERROR] No face found in default_patient.jpg")
            return

        face_encoding = encodings[0].tobytes()
        encrypted_encoding = encrypt_data(face_encoding)

        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()

        # Check if already registered
        c.execute('SELECT name FROM patients WHERE name=?', ("Default Patient",))
        exists = c.fetchone()

        if not exists:
            c.execute('INSERT INTO patients (name, encrypted_face_encoding) VALUES (?, ?)',
                      ("Default Patient", encrypted_encoding))
            conn.commit()
            print("[INFO] Default patient registered successfully.")
        else:
            print("[INFO] Default patient already registered.")

        conn.close()
    except Exception as e:
        print(f"[ERROR] Auto-registration failed: {e}")

# ------------------------- Routes -------------------------
@app.route('/')
def index():
    return jsonify({
        'message': 'Welcome to the AI Facial Recognition API!',
        'registered_patient': 'Default Patient (auto-registered)',
        'instructions': {
            'POST /register': 'Register a new patient',
            'POST /identify': 'Identify a patient using facial image'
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
    data = request.json
    img_base64 = data.get('image')

    if not img_base64:
        return jsonify({'error': 'Image is required'}), 400

    try:
        img_data = base64.b64decode(img_base64.split(',')[1])
        image = Image.open(BytesIO(img_data))
        image_np = np.array(image)
        test_encodings = face_recognition.face_encodings(image_np)

        if not test_encodings:
            return jsonify({'error': 'No face found in the image'}), 400

        test_encoding = test_encodings[0]

        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute('SELECT name, encrypted_face_encoding FROM patients')
        patients = c.fetchall()
        conn.close()

        for name, enc_blob in patients:
            try:
                decrypted_enc = decrypt_data(enc_blob)
                known_encoding = np.frombuffer(decrypted_enc, dtype=np.float64)
                results = face_recognition.compare_faces([known_encoding], test_encoding)
                if results[0]:
                    return jsonify({'identified': True, 'name': name})
            except:
                continue

        return jsonify({'identified': False})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ------------------------- App Launch -------------------------
if __name__ == '__main__':
    if not os.path.exists(DB_FILE):
        init_db()
    auto_register_patient()
    app.run(debug=True)
