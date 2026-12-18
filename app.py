import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# כותרת האתר
st.title("זיהוי גידולי מוח בצילומי MRI")
st.write("העלי תמונת MRI והמודל ינסה לזהות אם יש גידול ואיזה סוג.")

# טעינת המודל (נשמר בזיכרון כדי שהאתר יעבוד מהר)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("brain_tumor_model.keras")

model = load_model()

# שמות הקטגוריות (לפי סדר האותיות כמו בתיקיות של הדאטה)
class_names = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']

# כפתור להעלאת תמונה
uploaded_file = st.file_uploader("בחרי תמונה...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # הצגת התמונה שהועלתה
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="התמונה שהועלתה", use_container_width=True)
    
    # הכנת התמונה למודל (גודל 150x150 בדיוק כמו באימון)
    img_resized = image.resize((150, 150))
    img_array = np.array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    
    # חיזוי
    with st.spinner("מנתח את התמונה..."):
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions[0])
        predicted_label = class_names[predicted_index]
        confidence = predictions[0][predicted_index] * 100
    
    # הצגת התוצאה
    st.success(f"**תוצאה:** {predicted_label}")
    st.info(f"**רמת ביטחון של המודל:** {confidence:.1f}%")
