import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# 🔹 تحميل الموديل
model = load_model("cnn_brain_model.keras")

# 🔹 أسماء الكلاسات (نفس التدريب)
class_names = ['glioma', 'meningioma', 'pituitary', 'notumor']

# 🔹 التنبؤ
def predict(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]
    confidence = np.max(predictions)

    return predicted_class, confidence

# 🔹 الصفحة الرئيسية
@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    confidence = None
    img_path = None

    if request.method == 'POST':
        file = request.files['file']

        if file:
            filepath = os.path.join('static', file.filename)
            file.save(filepath)

            result, confidence = predict(filepath)
            img_path = filepath

    return render_template('index.html',
                           result=result,
                           confidence=confidence,
                           img_path=img_path)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
