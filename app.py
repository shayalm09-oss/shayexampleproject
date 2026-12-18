import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import gdown
import os

# הגדרות עמוד בסיסיות
st.set_page_config(page_title="זיהוי גידולי מוח", page_icon="🧠", layout="centered")

# הוספת עיצוב צבעוני לאתר (CSS)
st.markdown("""
    <style>
    /* רקע גרדיאנט צבעוני לכל האתר */
    .stApp {
        background: linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%);
    }
    /* עיצוב כרטיסייה מרכזית לבנה */
    .main .block-container {
        background-color: rgba(255, 255, 255, 0.92);
        padding: 2.5rem;
        border-radius: 20px;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15);
        margin-top: 2rem;
    }
    /* עיצוב הכותרת הראשית */
    h1 {
        color: #4a148c;
        text-align: center;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    /* עיצוב טקסט כללי לימין (עברית) */
    p, div, label {
        direction: rtl;
        text-align: right;
    }
    /* מירכוז של תיבת העלאת הקבצים */
    .stFileUploader {
        background-color: #f3e5f5;
        padding: 15px;
        border-radius: 15px;
        border: 2px dashed #7b1fa2;
    }
    </style>
""", unsafe_allow_html=True)

# כותרת האתר
st.title("זיהוי גידולי מוח בצילומי MRI 🧠")
st.markdown("<p style='text-align: center; color: #333; font-size: 18px;'>העלי תמונת MRI והמודל ינתח וייזהה אם יש גידול ואיזה סוג.</p>", unsafe_allow_html=True)
st.divider()

# הגדרות המודל והקישור לגוגל דרייב
MODEL_PATH = "brain_tumor_model.keras"
FILE_ID = "1M2vofs_0mt3BPwpoX2pFx6d9ropSFOK7"

# טעינת המודל (נשמר בזיכרון כדי שהאתר יעבוד מהר)
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("מוריד את המודל בפעם הראשונה... אנא המתיני"):
            url = f"https://drive.google.com/uc?id={FILE_ID}"
            gdown.download(url, MODEL_PATH, quiet=False)
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# שמות הקטגוריות (לפי סדר האותיות כמו בתיקיות של הדאטה)
class_names = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']

# מילון לתרגום התוצאות לעברית
hebrew_names = {
    'glioma_tumor': 'גידול מסוג גליומה (Glioma Tumor)',
    'meningioma_tumor': 'גידול מסוג מנינגיומה (Meningioma Tumor)',
    'no_tumor': 'אין גידול (No Tumor)',
    'pituitary_tumor': 'גידול בבלוטת יותרת המוח (Pituitary Tumor)'
}

# כפתור להעלאת תמונה
uploaded_file = st.file_uploader("בחרי תמונת MRI (JPG או PNG)...", type=["jpg", "jpeg", "png"])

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
    
    # הצגת התוצאה בצבעים בולטים
    result_hebrew = hebrew_names[predicted_label]
    if predicted_label == 'no_tumor':
        st.success(f"### ✅ תוצאה: {result_hebrew}")
    else:
        st.warning(f"### ⚠️ תוצאה: {result_hebrew}")
        
    st.info(f"**רמת ביטחון של המודל:** {confidence:.1f}%")
    
    # הצגת כל האחוזים בצורה מסודרת (השורה שתוקנה!)
    with st.expander("הצג פירוט הסתברויות לכל הסוגים"):
        for i, name in enumerate(class_names):
            st.write(f"- {hebrew_names[name]}: **{predictions[0][i]*100:.1f}%**")
