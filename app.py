import os
import pickle
import numpy as np
import librosa
import soundfile as sf
import tensorflow as tf
import tensorflow_hub as hub
import streamlit as st
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# SAYFA AYARLARI & ÖZEL PASTEL / KURDELE TEMASI (CSS)
# ============================================================
st.set_page_config(
    page_title="Duygu Tanıma ✨",
    page_icon="🎀",
    layout="centered"
)

# Streamlit'in genel havasını pastel tonlara uydurmak için CSS enjekte ediyoruz
st.markdown("""
    <style>
    /* Arka planı yumuşak bir kırık beyaz/pembe tonu yapalım */
    .stApp {
        background-color: #FFF5F5;
    }
    /* Yükleme butonunun ve diğer bileşenlerin fontlarını güzelleştirelim */
    h1, h2, h3, p, span {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
    }
    /* Dosya yükleme alanını pembe-mor pastel yapalım */
    .stFileUploader {
        background-color: #F3E5F5;
        border: 2px dashed #CE93D8 !important;
        border-radius: 15px;
        padding: 10px;
    }
    /* Progress bar (Olasılık çubukları) renklerini özelleştirme */
    .stProgress > div > div > div > div {
        background-color: #FFB7B2 !important;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# AYARLAR (Yumuşacık Pastel Renkler ve Yeni Emojiler)
# ============================================================
RESULTS_DIR = "results_faz3"
MAX_FRAMES  = 15
MFCC_DIM    = 40

# Emojileri de konsepte uygun biraz daha tatlılaştırdık resmen!
EMOJI = {
    "angry":     "😡💕",  # Atarlı ama tatlı
    "happy":     "🌸😄",
    "neutral":   "🧸😐",
    "sad":       "🥺💧",
    "surprised": "🎀😲",
}

# Tam istediğin gibi Pembe, Mor, Kırmızı, Yeşil, Mavi, Sarı pastel tonları:
RENK = {
    "angry":     "#FFB7B2",  # Pastel Kırmızı/Somon
    "happy":     "#FFF2CC",  # Pastel Sarı
    "neutral":   "#E8AEB7",  # Pastel Toz Pembe
    "sad":       "#B5E2FA",  # Pastel Mavi
    "surprised": "#BFFCC6",  # Pastel Yeşil
}

# ============================================================
# MODEL YÜKLE
# ============================================================
@st.cache_resource
def load_model_and_yamnet():
    model   = tf.keras.models.load_model(os.path.join(RESULTS_DIR, "best_model.keras"))
    classes = np.load(os.path.join(RESULTS_DIR, "classes.npy"), allow_pickle=True)
    with open(os.path.join(RESULTS_DIR, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
    return model, classes, le, yamnet

# ============================================================
# ÖZELLİK ÇIKARMA
# ============================================================
def extract_mfcc_features(audio, sr=16000):
    mfcc    = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=MFCC_DIM)
    mfcc_d  = librosa.feature.delta(mfcc)
    mfcc_d2 = librosa.feature.delta(mfcc, order=2)
    zcr     = librosa.feature.zero_crossing_rate(audio)
    rms     = librosa.feature.rms(y=audio)
    cent    = librosa.feature.spectral_centroid(y=audio, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
    chroma  = librosa.feature.chroma_stft(y=audio, sr=sr)
    return np.concatenate([
        np.mean(mfcc,    axis=1), np.std(mfcc,    axis=1),
        np.mean(mfcc_d,  axis=1),
        np.mean(mfcc_d2, axis=1),
        [np.mean(zcr),   np.std(zcr)],
        [np.mean(rms),   np.std(rms)],
        [np.mean(cent),  np.std(cent)],
        [np.mean(rolloff), np.std(rolloff)],
        np.mean(chroma,  axis=1),
    ]).astype(np.float32)

def extract_yamnet(audio, yamnet, max_frames=MAX_FRAMES):
    audio = audio.astype(np.float32)
    _, emb, _ = yamnet(audio)
    emb = emb.numpy()
    if emb.shape[0] < max_frames:
        emb = np.pad(emb, ((0, max_frames - emb.shape[0]), (0, 0)))
    return emb[:max_frames]

# ============================================================
# TAHMİN
# ============================================================
def predict(audio, sr, model, classes, yamnet):
    x_yam = extract_yamnet(audio, yamnet)[np.newaxis, ...]
    x_mfc = extract_mfcc_features(audio, sr)[np.newaxis, :]
    probs     = model.predict([x_yam, x_mfc], verbose=0)[0]
    pred_idx  = np.argmax(probs)
    return classes[pred_idx], probs

# ============================================================
# ARAYÜZ (🎀 Pastel & Kurdele Konseptli)
# ============================================================
st.markdown("<h1 style='text-align: center; color: #D81B60;'>🎀 Ses ile Duygu Tanıma 🎀</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #7B1FA2; font-weight: bold;'>BIL216 — Faz 3 | YAMNet + BiGRU + MFCC Fusion Modeli ✨</p>", unsafe_allow_html=True)
st.markdown("<hr style='border: 1px dashed #CE93D8;'>", unsafe_allow_html=True)

with st.spinner("Sihirli modelimiz yükleniyor... 🌸"):
    model, classes, le, yamnet = load_model_and_yamnet()
st.balloons() # Model başarıyla yüklenince ekranda balonlar uçuşsun!

st.markdown("<h3 style='color: #C2185B;'>📂 Ses Dosyasını Ekle🌸:</h3>", unsafe_allow_html=True)
uploaded = st.file_uploader("Sadece .wav uzantılı dosyalar", type=["wav"])

if uploaded is not None:
    st.markdown("<h4>🎵 Sesini Dinle:</h4>", unsafe_allow_html=True)
    st.audio(uploaded, format="audio/wav")

    with st.spinner("analiz yapiliyor... 🏹"):
        try:
            # İnatçı soundfile hatasını çözmek için io kütüphanesini kullanıyoruz
            import io
            
            # 1. Dosyayı ham bayt olarak okuyup sanal bir dosyaya çeviriyoruz
            input_bytes = uploaded.read()
            virtual_file = io.BytesIO(input_bytes)
            
            # 2. Şimdi soundfile bunu gerçek bir dosya gibi tıkır tıkır okuyacak
            audio, sr = sf.read(virtual_file, dtype='float32', always_2d=False)
            
        except Exception as e:
            st.error(f"Dosya okunurken bir hata oluştu: {e}")
            st.stop()

        # Kanal kontrolü (Stereo -> Mono)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
            
        # Sample Rate kontrolü (YAMNet 16kHz ister)
        if sr != 16000:
            import scipy.signal as sps
            num_samples = int(len(audio) * 16000 / sr)
            audio = sps.resample(audio, num_samples).astype(np.float32)
            sr = 16000

        pred_label, probs = predict(audio, sr, model, classes, yamnet)

    # Pastel Tema Atamaları
    emoji = EMOJI.get(pred_label, "🎵")
    renk  = RENK.get(pred_label, "#F3E5F5")
    guven = np.max(probs) * 100

    st.markdown("<hr style='border: 1px dashed #CE93D8;'>", unsafe_allow_html=True)
    
    # Tamamen pastel ve yumuşatılmış, köşeleri yuvarlak kurdeleli sonuç kutusu
    st.markdown(f"""
    <div style='text-align:center; padding:30px; border-radius:25px;
                background-color:{renk}; border: 3px dashed #E1BEE7; box-shadow: 0px 4px 10px rgba(0,0,0,0.05);'>
        <div style='font-size:30px; color:#9C27B0;'>🎀 ~ ANALİZ SONUCU ~ 🎀</div>
        <div style='font-size:90px; margin: 10px 0;'>{emoji}</div>
        <div style='font-size:38px; font-weight:bold; color:#4A148C; letter-spacing: 2px;'>{pred_label.upper()}</div>
        <div style='font-size:20px; color:#6A1B9A; font-weight: 500; margin-top:10px;'>Güven Oranı: %{guven:.1f} ✨</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><h3 style='color: #7B1FA2;'>📊 Diğer Duyguların İhtimalleri</h3>", unsafe_allow_html=True)
    
    # Alt taraftaki olasılık listesi
    for cls, prob in sorted(zip(classes, probs), key=lambda x: -x[1]):
        r = RENK.get(cls, "#E0E0E0")
        e = EMOJI.get(cls, "")
        
        # Pastel renkli etiketler ve temiz bir liste görünümü
        st.markdown(f"<span style='font-size:16px;'>{e} <b>{cls.capitalize()}</b> — %{prob*100:.1f}</span>", unsafe_allow_html=True)
        st.progress(float(prob))

    st.markdown("<hr style='border: 1px dashed #CE93D8;'>", unsafe_allow_html=True)
    st.caption(f"✨ Model Doğruluğu: 90.36% | Üzerinde Çalışılan Dosya: {uploaded.name}")