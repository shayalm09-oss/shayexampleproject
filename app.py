import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import gdown
import os

# הגדרות עמוד בסיסיות
st.set_page_config(
    page_title="Brain Tumor MRI Classifier",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded"
)

# עיצוב רפואי בצבעי תכלת פסטלי וירוק בהיר פסטלי (CSS)
st.markdown("""
    <style>
    /* רקע גרדיאנט רפואי פסטלי */
    .stApp {
        background: linear-gradient(135deg, #d4f1f9 0%, #d4f8e8 100%);
    }
    /* עיצוב הכרטיסייה המרכזית */
    .main .block-container {
        background-color: rgba(255, 255, 255, 0.94);
        padding: 2.5rem;
        border-radius: 20px;
        box-shadow: 0 8px 24px rgba(0, 105, 92, 0.12);
        border: 2px solid #a8e6cf;
        margin-top: 1.5rem;
    }
    /* עיצוב סרגל הצד (באנגלית) */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #e0f7fa 0%, #e8f5e9 100%);
        border-right: 2px solid #80cbc4;
    }
    [data-testid="stSidebar"] * {
        direction: ltr;
        text-align: left;
    }
    /* עיצוב כותרות */
    h1 {
        color: #00695c;
        text-align: center;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    h2, h3 {
        color: #0277bd;
    }
    /* יישור לימין עבור התוכן המרכזי בעברית */
    .main p, .main div, .main label {
        direction: rtl;
        text-align: right;
    }
    /* עיצוב תיבת העלאת הקבצים */
    .stFileUploader {
        background-color: #f1fbf6;
        padding: 15px;
        border-radius: 15px;
        border: 2px dashed #4db6ac;
    }
    </style>
""", unsafe_allow_html=True)

# סרגל צד עם הסבר על המודל באנגלית
with st.sidebar:
    st.markdown("## 🩺 About the Model")
    st.markdown("""
    This web application uses a **Convolutional Neural Network (CNN)** trained to classify brain MRI scans into four categories:
    
    * 🧬 **Glioma Tumor**
    * 🧠 **Meningioma Tumor**
    * 💊 **Pituitary Tumor**
    * ✅ **No Tumor**
    """)
    st.divider()
    st.markdown("### ⚙️ Architecture & Training")
    st.markdown("""
    * **Input Size:** 150×150 RGB images
    * **Layers:** 3 Convolutional blocks with *BatchNormalization* and *MaxPooling*
    * **Regularization:** *Dropout (50%)* to prevent overfitting
    * **Output:** *Softmax* layer across 4 classes
    """)
    st.divider()
    st.caption("⚠️ *Note: This project is built for educational purposes only and is not a substitute for professional medical diagnosis.*")

# כותרת האתר בעברית
st.title("מערכת AI לזיהוי גידולי מוח ב-MRI 🩺🧠")
st.markdown(
    "<p style='text-align: center; color: #004d40; font-size: 18px;'>העלי סריקת MRI של המוח (JPG / PNG) והמודל ינתח וייזהה את הסוג.</p>",
    unsafe_allow_html=True
)
st.divider()

# הגדרות המודל והקישור לגוגל דרייב
MODEL_PATH = "brain_tumor_model.keras"
FILE_ID = "1F39qqfLsWXaIvaQGqVU0DvkZvbSAiFgB"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("🩺 טוען את המודל בפעם הראשונה... אנא המתיני"):
            gdown.download(id=FILE_ID, output=MODEL_PATH, quiet=False)
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# שמות הקטגוריות (לפי סדר האותיות כמו בתיקיות של הדאטה)
class_names = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']

# מילון לתרגום התוצאות לעברית
hebrew_names = {
    'glioma_tumor': 'גידול מסוג גליומה (Glioma Tumor)',
    'meningioma_tumor': 'גידול מסוג מנינגיומה (Meningioma Tumor)',
    'no_tumor': 'ללא גידול (No Tumor)',
    'pituitary_tumor': 'גידול בבלוטת יותרת המוח (Pituitary Tumor)'
}

# כפתור להעלאת תמונה
uploaded_file = st.file_uploader("🏥 בחרי תמונת MRI...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # הצגת התמונה שהועלתה
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="🔬 סריקת ה-MRI שהועלתה", use_container_width=True)
    
    # הכנת התמונה למודל (גודל 150x150 בדיוק כמו באימון)
    img_resized = image.resize((150, 150))
    img_array = np.array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    
    # חיזוי
    with st.spinner("🔬 מנתח את הסריקה..."):
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions[0])
        predicted_label = class_names[predicted_index]
        confidence = predictions[0][predicted_index] * 100
    
    # הצגת התוצאה בצבעים בולטים
    result_hebrew = hebrew_names[predicted_label]
    if predicted_label == 'no_tumor':
        st.success(f"### ✅ תוצאה: {result_hebrew}")
    else:
        st.warning(f"### 🩺 תוצאה: {result_hebrew}")
        
    st.info(f"📊 **רמת ביטחון של המודל:** {confidence:.1f}%")
    
    # הצגת כל האחוזים בצורה מסודרת
    with st.expander("📋 הצג פירוט הסתברויות לכל הסוגים"):
        for i, name in enumerate(class_names):
            st.write(f"- {hebrew_names[name]}: **{predictions[0][i]*100:.1f}%**")
