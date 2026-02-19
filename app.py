import streamlit as st 
import pickle
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.stem import PorterStemmer
import re

nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

with open('model_sentiment_film.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vektorizer.pkl', 'rb') as f:
    vektorizer = pickle.load(f)

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess_text(text):
    text= text.lower()
    text= re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [stemmer.stem(w) for w in tokens]
    return " ".join(tokens)
    
#judul
st.title("Analisis Sentimen Ulasan Film")


st.sidebar.title("Tentang Aplikasi")
#Header
st.header("Sentimen analisis Prediktor 🎥")
#text
st.write("Selamat datang di aplikasi Prediksi Sentimen, Silahkan Masukan Ulasan film anda di bawah ini")

#input Area
review_input = st.text_area("Masukan Ulasan Film :", placeholder="Contoh : Film ini sangat bagus dan menghibur")


#button
if st.button("Prediksi Sentimen"):
    if review_input.strip() != "":
        teks_bersih = preprocess_text(review_input)
        vec = vektorizer.transform([teks_bersih])
        pred = model.predict(vec)[0]
        probabilitas = model.predict_proba(vec)[0]
        prob_negatif = probabilitas[0]
        prob_positif = probabilitas[1]
        st.write(f"Teks yang anda masukan: {review_input}")
        st.write(f"Tingkat Keyakinan Prediksi {prob_positif:.2%}")
        st.progress(prob_positif)
        if 0.4 <= prob_positif <= 0.6:
            st.warning("Sentimen Komentar sangat Abu Abu")
        elif prob_positif > 0.6:
            st.success("Sentimen Komentar Adalah Positif")
            st.balloons()
        else:
            st.error("Sentimen Komentar Negatif")

    else:
        st.error("tidak ada input terdeteksi")

