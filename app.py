import cv2
from flask import Flask, render_template, request
import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Inisialisasi Flask dan load model
app = Flask(__name__)
model = load_model('model/emotion_model.h5')
class_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']  # sesuaikan label

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return 'No file uploaded!', 400

    file = request.files['image']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Preprocessing gambar
    img = image.load_img(filepath, target_size=(48, 48), color_mode='grayscale')
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = class_labels[np.argmax(prediction)]

    print(predicted_class)
    # If AJAX request, return plain text
    if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        return predicted_class

    return render_template('result.html', image_file=file.filename, prediction=predicted_class)

if __name__ == '__main__':
    app.run(debug=True)
