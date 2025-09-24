import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import io

MODEL_PATH = 'money_recognition_model.h5'
try:
    model = load_model(MODEL_PATH)
except:
    st.error("Lỗi: Không tìm thấy tệp mô hình 'money_recognition_model.h5'. Vui lòng đảm bảo tệp này nằm cùng thư mục với script.")
    st.stop()

CLASS_NAMES = ['no money', '1k', '2k', '5k', '10k', '20k', '200k', '100k', '200k', '500k']
IMG_SIZE = (128, 128)

def preprocess_image(img_data):
    """Tiền xử lý ảnh để đưa vào mô hình."""
    img = Image.open(io.BytesIO(img_data)).convert('RGB')
    img = img.resize(IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array

st.set_page_config(
    page_title="Nhận Dạng Tiền Tệ",
    page_icon="💰",
    layout="centered"
)

st.title("Ứng Dụng Nhận Dạng Tiền Tệ 💵")
st.markdown("---")

uploaded_file = st.file_uploader("Vui lòng tải ảnh tiền tệ lên", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption='Ảnh đã tải lên', use_column_width=True)
    if st.button("Nhận Diện"):
        with st.spinner("Đang nhận diện..."):
            img_data = uploaded_file.read()
            processed_img = preprocess_image(img_data)

            predictions = model.predict(processed_img)[0]
            predicted_class_index = np.argmax(predictions)
            confidence = np.max(predictions) * 100

            st.markdown("### Kết Quả Nhận Diện:")
            st.success(f"**Kết quả:** {CLASS_NAMES[predicted_class_index]}")
            st.info(f"**Độ chính xác:** {confidence:.2f}%")