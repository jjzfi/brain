```python
import os
import uuid
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# 🔹 تهيئة التطبيق
app = Flask(__name__)

# 🔹 إعداد مجلد الرفع
UPLOAD_FOLDER = 'static'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 🔹 أنواع الملفات المسموحة
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# 🔹 تحميل الموديل مرة واحدة فقط
model = load_model("cnn_brain_model.keras")

# 🔹 أسماء الكلاسات
class_names = ['glioma', 'meningioma', 'pituitary', 'notumor']


# 🔹 التحقق من نوع الملف
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# 🔹 التنبؤ
def predict(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]
    confidence = float(np.max(predictions))

    return predicted_class, confidence


# 🔹 الصفحة الرئيسية
@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    confidence = None
    img_path = None

    if request.method == 'POST':
        file = request.files.get('file')

        if file and allowed_file(file.filename):
            # 🔹 إنشاء اسم عشوائي للصورة (لتجنب التكرار)
            filename = str(uuid.uuid4()) + "_" + file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

            # 🔹 حفظ الصورة
            file.save(filepath)

            # 🔹 التنبؤ
            result, confidence = predict(filepath)
            img_path = filepath

    return render_template('index.html',
                           result=result,
                           confidence=confidence,
                           img_path=img_path)


# 🔥 تشغيل على السيرفر
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
