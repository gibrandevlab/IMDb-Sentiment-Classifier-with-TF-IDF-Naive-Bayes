# 🎬 Analisis Sentimen Ulasan Film (IMDB) dengan NLP

Proyek ini adalah implementasi analisis sentimen terhadap ulasan film berbahasa Inggris menggunakan teknik Natural Language Processing (NLP) dan Machine Learning. Dibangun dengan Python di Google Colab, proyek ini memproses 50.000 ulasan dari dataset IMDB, membersihkan teks, mengubahnya menjadi vektor numerik (TF‑IDF), dan melatih model Naive Bayes untuk mengklasifikasikan sentimen positif atau negatif.

## ✨ Fitur Utama

- **Preprocessing teks otomatis**: lowercasing, hapus tanda baca, tokenisasi, stopwords (English), stemming (PorterStemmer).
- **Vektorisasi TF‑IDF** dengan sparse matrix untuk efisiensi memori.
- **Pembatasan fitur (max_features)** agar RAM 14 GB cukup untuk dataset besar.
- **Model Naive Bayes (MultinomialNB)** dengan evaluasi akurasi, precision, recall, F1‑score.
- **Fungsi prediksi** untuk teks baru.
- **Optimasi memori** dengan menghindari konversi ke array padat dan hanya menyimpan sparse matrix.

## 📂 Dataset

Menggunakan dataset IMDB Movie Reviews yang tersedia publik (50.000 ulasan, seimbang 25.000 positif, 25.000 negatif).
Format CSV dengan dua kolom:
- `review`: teks ulasan (string)
- `sentiment`: label positive / negative

## 🚀 Cara Menjalankan di Google Colab

1. Buka notebook baru di Google Colab.
2. Salin dan tempel kode dari file `Analisis_Sentimen_Ulasan_Film.ipynb` ke dalam sel.
3. Jalankan sel (tombol ▶️).
4. Saat diminta, upload file CSV dataset IMDB.
5. Tunggu proses preprocessing dan training (beberapa menit).
6. Hasil evaluasi dan contoh prediksi akan ditampilkan.

## 🧠 Alur Proses

### 1. Import Library
```python
import nltk, re, pandas as pd, io
from google.colab import files
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
```

### 2. Download Resource NLTK
```python
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')
```

### 3. Upload & Baca Dataset
```python
uploaded = files.upload()
data_review = pd.read_csv(io.BytesIO(uploaded[list(uploaded.keys())[0]]))
```

### 4. Preprocessing Teks
Fungsi `preprocess_text()` melakukan:
- Lowercasing
- Hapus karakter non-huruf (regex `[^a-zA-Z\s]`)
- Tokenisasi
- Hapus stopwords bahasa Inggris
- Stemming dengan PorterStemmer

### 5. Vektorisasi TF‑IDF (dengan sparse matrix)
```python
vectorizer = TfidfVectorizer(max_features=10000)
X_sparse = vectorizer.fit_transform(preprocess_strings)
```
`max_features` membatasi jumlah fitur agar memori tetap terkendali.

### 6. Split Data & Training
```python
X_train, X_test, y_train, y_test = train_test_split(X_sparse, y, test_size=0.3, stratify=y)
model = MultinomialNB()
model.fit(X_train, y_train)
```

### 7. Evaluasi
```python
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=['Negatif','Positif']))
```

### 8. Prediksi Teks Baru
```python
def predict_sentiment(text):
    processed = preprocess_text(text)
    vec = vectorizer.transform([processed])
    pred = model.predict(vec)[0]
    return "Positif" if pred == 1 else "Negatif"
```

### 9. Penyimpanan Model
Model yang telah dilatih dan vectorizer TF-IDF disimpan ke dalam file `.pkl` agar dapat digunakan kembali tanpa perlu melatih ulang.
```python
import pickle
with open('model_sentiment_film.pkl', 'wb') as f:
  pickle.dump(model, f)
with open('vektorizer.pkl', 'wb') as f:
  pickle.dump(vectorizer, f)
```

## 📊 Hasil yang Dicapai

- **Akurasi model**: ±85% pada data uji (15.000 ulasan)
- **Presisi & recall** seimbang untuk kelas positif dan negatif
- **Memori**: sparse matrix hanya ~35 MB untuk 50.000 dokumen × 10.000 fitur (cukup untuk RAM 14 GB)

Contoh prediksi:
- "The cinematography was breathtaking and the acting was top-notch." → **Positif**
- "The plot was boring and the ending felt very rushed." → **Negatif**

## 💡 Catatan Optimasi Memori

- Hindari `.toarray()` pada seluruh sparse matrix. Hanya konversi untuk cuplikan kecil jika perlu.
- Gunakan `max_features` untuk membatasi dimensi fitur.
- Hapus variabel besar yang tidak digunakan (`del`).
- Manfaatkan sparse matrix secara langsung di model (sklearn mendukungnya).

## 📁 Struktur File

- `Analisis_Sentimen_Ulasan_Film.ipynb` : Notebook Google Colab (kode lengkap)
- `model_sentiment_film.pkl` : Model Naive Bayes yang sudah dilatih
- `vektorizer.pkl` : TfidfVectorizer yang sudah di-fit
- `README.md` : Dokumentasi ini
- `requirements.txt` : (opsional) daftar pustaka

## 🛠️ Kebutuhan Pustaka

- Python 3.7+
- nltk
- scikit-learn
- pandas
- google-colab (built-in)

## 📄 Lisensi

Proyek ini dibuat untuk tujuan pembelajaran. Bebas digunakan dan dimodifikasi.

## 👨💻 Kontak

Dibuat oleh Afwan Gibran Muhammad Algiffari - Email: Afwangibran19@gmail.com/19231248@bsi.ac.id

Jika ada pertanyaan, silakan buka issue atau hubungi langsung.