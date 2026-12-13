from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
LABELS = [chr(i) for i in range(ord("A"), ord("Z") + 1) if chr(i) not in ["J", "Z"]]

@st.cache_resource
def model_yukle():
    return tf.keras.models.load_model(ROOT / "sign_language_cnn.keras", compile=False)

st.set_page_config(page_title="Isaret Dili Harf Tahmini", page_icon="🤟")
st.title("Isaret Dili Harf Siniflandirma")
st.write("Bir el isareti gorseli yukle. Model, Sign MNIST veri kumesindeki 24 harften birini tahmin eder (J ve Z hareket gerektirdigi icin yoktur).")
yuklenen = st.file_uploader("El isareti gorseli", type=["png", "jpg", "jpeg"])
if yuklenen:
    image = Image.open(yuklenen).convert("L")
    st.image(image, caption="Yuklenen gorsel", width=240)
    if st.button("Harfi tahmin et", type="primary"):
        image = ImageOps.fit(image, (28, 28))
        array = np.asarray(image, dtype=np.float32) / 255.0
        olasilik = model_yukle().predict(array.reshape(1, 28, 28, 1), verbose=0)[0]
        sira = np.argsort(olasilik)[::-1][:5]
        st.subheader(f"Tahmin: {LABELS[int(sira[0])]}  (%{olasilik[sira[0]] * 100:.1f})")
        st.bar_chart({LABELS[int(i)]: float(olasilik[i]) for i in sira})
        st.caption("Model 28x28 gri tonlamali Sign MNIST goruntuleriyle egitildi; normal kamera fotograflarinda tahmin daha az guvenilir olabilir.")

