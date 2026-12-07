
import streamlit as st
import joblib
import re

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# =====================================
# 1. KONFIGURASI HALAMAN
# =====================================

st.set_page_config(
    page_title="Analisis Sentimen Halodoc",
    page_icon="💊",
    layout="centered"
)

# =====================================
# 2. MEMUAT MODEL DAN TF-IDF
# =====================================

@st.cache_resource
def load_model():
    model = joblib.load("model_sentimen.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    return model, tfidf

try:
    model, tfidf = load_model()
except Exception as e:
    st.error("Model atau file TF-IDF gagal dimuat.")
    st.code(str(e))
    st.stop()

# =====================================
# 3. MENYIAPKAN PREPROCESSING
# =====================================

stop_factory = StopWordRemoverFactory()
stopwords = set(stop_factory.get_stop_words())

stemmer = StemmerFactory().create_stemmer()

def preprocessing(teks):
    teks = str(teks).lower()

    # Menghapus URL
    teks = re.sub(r"http\S+|www\S+", "", teks)

    # Menghapus angka
    teks = re.sub(r"\d+", "", teks)

    # Menghapus tanda baca dan karakter khusus
    teks = re.sub(r"[^a-zA-Z\s]", " ", teks)

    # Menghapus spasi berlebih
    teks = re.sub(r"\s+", " ", teks).strip()

    # Menghapus stopword
    kata = teks.split()
    kata = [k for k in kata if k not in stopwords]
    teks = " ".join(kata)

    # Stemming
    teks = stemmer.stem(teks)

    return teks

# =====================================
# 4. JUDUL APLIKASI
# =====================================

st.title("💊 Analisis Sentimen Ulasan Halodoc")

st.write(
    "Aplikasi ini digunakan untuk mengidentifikasi "
    "sentimen ulasan pengguna Halodoc ke dalam "
    "kategori Negatif, Netral, dan Positif."
)

st.divider()

# =====================================
# 5. INPUT ULASAN
# =====================================

ulasan = st.text_area(
    "Masukkan ulasan pengguna:",
    placeholder="Contoh: Aplikasi Halodoc sangat membantu dan mudah digunakan."
)

# =====================================
# 6. PROSES ANALISIS SENTIMEN
# =====================================

if st.button("Analisis Sentimen", type="primary"):

    if ulasan.strip():

        # Preprocessing
        teks_bersih = preprocessing(ulasan)

        if not teks_bersih.strip():
            st.warning("Ulasan tidak memiliki kata yang dapat dianalisis.")

        else:
            # Mengubah teks menjadi fitur TF-IDF
            fitur = tfidf.transform([teks_bersih])

            # Prediksi sentimen
            prediksi = model.predict(fitur)[0]
            probabilitas = model.predict_proba(fitur)[0]

            # Pemetaan label
            label_sentimen = {
                0: "Negatif",
                1: "Netral",
                2: "Positif"
            }

            hasil = label_sentimen.get(prediksi, "Tidak diketahui")

            # Menampilkan hasil
            st.subheader("Hasil Analisis Sentimen")

            if hasil == "Positif":
                st.success("Sentimen: Positif 😊")

            elif hasil == "Netral":
                st.info("Sentimen: Netral 😐")

            elif hasil == "Negatif":
                st.error("Sentimen: Negatif 😞")

            # Menampilkan probabilitas
            st.subheader("Probabilitas Prediksi")

            for kelas, prob in zip(model.classes_, probabilitas):
                nama_kelas = label_sentimen.get(
                    kelas, str(kelas)
                )

                st.write(f"**{nama_kelas}: {prob:.2%}**")
                st.progress(float(prob))

            # Informasi tambahan
            with st.expander("Lihat detail pengolahan teks"):
                st.write("**Ulasan asli:**")
                st.write(ulasan)

                st.write("**Hasil preprocessing:**")
                st.write(teks_bersih)

                st.write("**Kode prediksi:**", prediksi)
                st.write("**Kelas model:**", list(model.classes_))

    else:
        st.warning("Silakan masukkan ulasan terlebih dahulu.")

# =====================================
# 7. INFORMASI APLIKASI
# =====================================

st.divider()

st.caption(
    "Analisis Sentimen Ulasan Pengguna Aplikasi Halodoc "
    "| Metode TF-IDF dan Logistic Regression"
)
