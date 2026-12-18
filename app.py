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
    /* עיצוב סרגל הצד */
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
    /* יישור לשמאל עבור אנגלית */
    .main p, .main div, .main label {
        direction: ltr;
        text-align: left;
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

# סרגל צד עם הסבר פשוט וברור על המודל באנגלית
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
    st.markdown("### ⚙️ How the Model Works")
    st.markdown("""
    * **Image Size:** Every MRI image is resized to 150×150 pixels.
    * **Scanning:** The model scans the image in 3 steps to find important shapes and patterns.
    * **Better Learning:** It ignores random parts during training so it learns real patterns instead of memorizing images.
    * **Final Answer:** It calculates the chance for each of the 4 options and picks the most likely one.
    """)
    st.divider()
    st.caption("⚠️ *Note: This project is built for educational purposes only and is not a substitute for professional medical diagnosis.*")

# כותרת האתר באנגלית
st.title("AI Brain Tumor MRI Classifier 🩺🧠")
st.markdown(
    "<p style='text-align: center; color: #004d40; font-size: 18px;'>Upload a brain MRI scan (JPG / PNG) and the model will analyze it and identify the type.</p>",
    unsafe_allow_html=True
)
st.divider()

# הגדרות המודל והקישור לגוגל דרייב
MODEL_PATH = "brain_tumor_model.keras"
FILE_ID = "1F39qqfLsWXaIvaQGqVU0DvkZvbSAiFgB"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("🩺 Loading the model for the first time... Please wait"):
            gdown.download(id=FILE_ID, output=MODEL_PATH, quiet=False)
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# שמות הקטגוריות (לפי סדר האותיות כמו בתיקיות של הדאטה)
class_names = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']

# שמות נקיים לתצוגה באנגלית
display_names = {
    'glioma_tumor': 'Glioma Tumor',
    'meningioma_tumor': 'Meningioma Tumor',
    'no_tumor': 'No Tumor',
    'pituitary_tumor': 'Pituitary Tumor'
}

# כפתור להעלאת תמונה
uploaded_file = st.file_uploader("🏥 Choose an MRI image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # הצגת התמונה שהועלתה
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="🔬 Uploaded MRI Scan", use_container_width=True)
    
    # הכנת התמונה למודל (גודל 150x150 בדיוק כמו באימון)
    img_resized = image.resize((150, 150))
    img_array = np.array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    
    # חיזוי
    with st.spinner("🔬 Analyzing the scan..."):
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions[0])
        predicted_label = class_names[predicted_index]
        confidence = predictions[0][predicted_index] * 100
    
    # הצגת התוצאה בצבעים בולטים
    result_text = display_names[predicted_label]
    if predicted_label == 'no_tumor':
        st.success(f"### ✅ Result: {result_text}")
    else:
        st.warning(f"### 🩺 Result: {result_text}")
        
    st.info(f"📊 **Model Confidence:** {confidence:.1f}%")
    
    # הצגת כל האחוזים בצורה מסודרת
    with st.expander("📋 Show probabilities for all types"):
        for i, name in enumerate(class_names):
            st.write(f"- {display_names[name]}: **{predictions[0][i]*100:.1f}%**")
