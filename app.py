import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import gdown
import os

# הגדרות עמוד בסיסיות
st.set_page_config(page_title="זיהוי גידולי מוח", page_icon="🧠")

# כותרת האתר
st.title("זיהוי גידולי מוח בצילומי MRI 🧠")
st.write("העלי תמונת MRI והמודל ינסה לזהות אם יש גידול ואיזה סוג.")

# הגדרות המודל והקישור לגוגל דרייב
MODEL_PATH = "brain_tumor_model.keras"
FILE_ID = "1M2vofs_0mt3BPwpoX2pFx6d9ropSFOK7"

# טעינת המודל (נשמר בזיכרון כדי שהאתר יעבוד מהר)
@st.cache_resource
def load_model():
    # אם הקובץ עדיין לא הורד לשרת של Streamlit, נוריד אותו מדרייב
    if not os.path.exists(MODEL_PATH):
        with st.spinner("מוריד את המודל בפעם הראשונה... אנא המתיני"):
            url = f"https://drive.google.com/uc?id={FILE_ID}"
            gdown.download(url, MODEL_PATH, quiet=False)
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# שמות הקטגוריות (לפי סדר האותיות כמו בתיקיות של הדאטה)
class_names = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']

# מילון לתרגום התוצאות לעברית (כדי שייראה יפה יותר באתר)
hebrew_names = {
    'glioma_tumor': 'גידול מסוג גליומה (Glioma Tumor)',
    'meningioma_tumor': 'גידול מסוג מנינגיומה (Meningioma Tumor)',
    'no_tumor': 'אין גידול (No Tumor)',
    'pituitary_tumor': 'גידול בבלוטת יותרת המוח (Pituitary Tumor)'
}

# כפתור להעלאת תמונה
uploaded_file = st.file_uploader("בחרי תמונת MRI...", type=["jpg", "jpeg", "png"])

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
    result_hebrew = hebrew_names[predicted_label]
    if predicted_label == 'no_tumor':
        st.success(f"**תוצאה:** {result_hebrew}")
    else:
        st.warning(f"**תוצאה:** {result_hebrew}")
        
    st.info(f"**רמת ביטחון של המודל:** {confidence:.1f}%")
    
    # הצגת כל האחוזים בצורה מסודרת
    with st.expander
