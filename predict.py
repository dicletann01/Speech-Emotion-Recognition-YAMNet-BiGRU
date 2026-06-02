import os
import sys
import pickle
import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# AYARLAR
# ============================================================
RESULTS_DIR = "results_faz3"
MAX_FRAMES  = 15
YAMNET_DIM  = 1024
MFCC_DIM    = 40

# ============================================================
# MODELİ YÜKLE
# ============================================================
print("Model yükleniyor...")
model   = tf.keras.models.load_model(os.path.join(RESULTS_DIR, "best_model.keras"))
classes = np.load(os.path.join(RESULTS_DIR, "classes.npy"), allow_pickle=True)

with open(os.path.join(RESULTS_DIR, "label_encoder.pkl"), "rb") as f:
    le = pickle.load(f)

print("YAMNet yükleniyor...")
yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
print("Hazır.\n")

# ============================================================
# ÖZELLİK ÇIKARMA (train.py ile aynı)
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

def extract_yamnet(audio, max_frames=MAX_FRAMES):
    audio = audio.astype(np.float32)
    _, emb, _ = yamnet(audio)
    emb = emb.numpy()
    if emb.shape[0] < max_frames:
        emb = np.pad(emb, ((0, max_frames - emb.shape[0]), (0, 0)))
    return emb[:max_frames]

# ============================================================
# TAHMİN
# ============================================================
def predict(wav_path):
    if not os.path.exists(wav_path):
        print(f"HATA: Dosya bulunamadı → {wav_path}")
        return

    audio, sr = librosa.load(wav_path, sr=16000, mono=True)

    x_yam = extract_yamnet(audio)[np.newaxis, ...]       # (1, 15, 1024)
    x_mfc = extract_mfcc_features(audio)[np.newaxis, :]  # (1, 180)

    probs     = model.predict([x_yam, x_mfc], verbose=0)[0]
    pred_idx  = np.argmax(probs)
    pred_label = classes[pred_idx]
    confidence = probs[pred_idx] * 100

    print(f"Dosya    : {os.path.basename(wav_path)}")
    print(f"Tahmin   : {pred_label.upper()}")
    print(f"Güven    : %{confidence:.1f}")
    print("\nTüm olasılıklar:")
    for cls, prob in sorted(zip(classes, probs), key=lambda x: -x[1]):
        bar = "█" * int(prob * 20)
        print(f"  {cls:<10} {prob*100:5.1f}%  {bar}")

# ============================================================
# KULLANIM: python predict.py ses.wav
# ============================================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanım: python predict.py <ses_dosyasi.wav>")
        sys.exit(1)
    predict(sys.argv[1])