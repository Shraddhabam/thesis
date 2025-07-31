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

# Secret key (must be 16 bytes for AES-128)
SECRET_KEY = b'your16bytekey123'
DB_FILE = 'patients.db'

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
    return cipher.iv + ct_bytes  # prepend IV

def decrypt_data(enc_data: bytes) -> bytes:
    iv = enc_data[:16]
    ct = enc_data[16:]
    cipher = AES.new(SECRET_KEY, AES.MODE_CBC, iv)
    pt = unpad(cipher.decrypt(ct), AES.block_size)
    return pt

# ------------------------- Routes -------------------------

@app.route('/')
def index():
    return jsonify({
        'message': 'Welcome to the AI Facial Recognition API!',
        'endpoints': {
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

        return jsonify({'message': 'Patient registered successfully'})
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
    app.run(debug=True)
