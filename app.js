// App.js
import React, { useState } from 'react';

function App() {
  const [name, setName] = useState('');
  const [image, setImage] = useState(null);
  const [result, setResult] = useState('');
  
  const toBase64 = file => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.readAsDataURL(file);
    reader.onload = () => resolve(reader.result);
    reader.onerror = error => reject(error);
  });

  const handleRegister = async () => {
    if (!name || !image) {
      alert('Please enter name and select an image');
      return;
    }
    const base64Img = await toBase64(image);
    const res = await fetch('http://localhost:5000/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, image: base64Img }),
    });
    const data = await res.json();
    setResult(data.message || data.error);
  };

  const handleIdentify = async () => {
    if (!image) {
      alert('Please select an image');
      return;
    }
    const base64Img = await toBase64(image);
    const res = await fetch('http://localhost:5000/identify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: base64Img }),
    });
    const data = await res.json();
    if (data.identified) {
      setResult(`Patient Identified: ${data.name}`);
    } else {
      setResult('Patient not recognized');
    }
  };

  return (
    <div style={{ padding: 20 }}>
      <h1>Facial Biometric Patient Identification</h1>
      <input 
        type="text" 
        placeholder="Patient Name (for Registration)" 
        value={name} 
        onChange={e => setName(e.target.value)} 
      />
      <br /><br />
      <input 
        type="file" 
        accept="image/*" 
        onChange={e => setImage(e.target.files[0])} 
      />
      <br /><br />
      <button onClick={handleRegister}>Register Patient</button>
      <button onClick={handleIdentify} style={{ marginLeft: 10 }}>Identify Patient</button>
      <br /><br />
      <p>{result}</p>
    </div>
  );
}

export default App;
