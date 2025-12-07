from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
import os

app = Flask(__name__)
CORS(app)

# Cargar modelo entrenado
MODEL_PATH = "checkpoints/human_classifier.keras"
model = tf.keras.models.load_model(MODEL_PATH)

IMG_SIZE = 100

def preprocess_for_inference(image_path):
    # 1. Leer imagen
    img_array = cv2.imread(image_path)
    if img_array is None: return None
    
    # 2. Convertir a Grises
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    
    # 3. Resize
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    
    # 4. Filtros (Los mismos del entrenamiento)
    filtered = cv2.GaussianBlur(resized, (5, 5), 0)
    eq = cv2.equalizeHist(filtered)
    
    # 5. Normalizar y dar forma para el modelo
    # (1, 100, 100, 1)
    input_data = np.array(eq).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    input_data = input_data / 255.0
    
    return input_data

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image'}), 400
    
    file = request.files['image']
    temp_path = "temp.jpg"
    file.save(temp_path)
    
    try:
        input_data = preprocess_for_inference(temp_path)
        
        # Predicción
        prediction = model.predict(input_data)
        score = float(prediction[0][0]) # Valor entre 0 y 1
        
        # Interpretar resultado (Umbral 0.5)
        # Cercano a 0 = No Humano, Cercano a 1 = Humano
        label = "HUMANO" if score > 0.5 else "NO HUMANO"
        confidence = score if score > 0.5 else 1 - score
        
        return jsonify({
            'label': label,
            'confidence': f"{confidence*100:.2f}%",
            'raw_score': score
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)