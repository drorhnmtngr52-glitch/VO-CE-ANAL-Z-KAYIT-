# app.py
import streamlit as st
import numpy as np
import librosa
import soundfile as sf
import tempfile, os, io, uuid, json
import parselmouth
from parselmouth.praat import call
from datetime import datetime
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- App config ----------------
st.set_page_config(page_title="Ses Patolojisi Ön Tarama", page_icon="🎙️", layout="centered")

# ---------------- Helpers ----------------
TARGET_SR = 16000

def save_temp_wav_from_any_audio(uploaded_file, target_sr=TARGET_SR):
    uploaded_file.seek(0)
    y, sr = librosa.load(uploaded_file, sr=target_sr, mono=True)
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y)) * 0.95
    tmp_dir = tempfile.mkdtemp()
    wav_path = os.path.join(tmp_dir, f"{uuid.uuid4().hex}.wav")
    sf.write(wav_path, y, target_sr)
    return wav_path, y, target_sr

def save_frames_to_wav(frames, target_sr=TARGET_SR):
    arrays = []
    for frame in frames:
        arr = frame.to_ndarray()
        if arr.ndim == 2:
            arr = np.mean(arr, axis=0)
        arrays.append(arr)
    y = np.concatenate(arrays).astype(np.float32)
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y)) * 0.95
    tmp_dir = tempfile.mkdtemp()
    wav_path = os.path.join(tmp_dir, f"{uuid.uuid4().hex}.wav")
    sf.write(wav_path, y, target_sr)
    return wav_path, y, target_sr

def praat_metrics_from_wav(wav_path):
    snd = parselmouth.Sound(wav_path)
    # Pitch
    try:
        pitch = call(snd, "To Pitch", 0.0, 75, 600)
        mean_f0 = call(pitch, "Get mean", 0, 0, "Hertz")
        stdev_f0 = call(pitch, "Get standard deviation", 0, 0, "Hertz")
    except:
        mean_f0 = None; stdev_f0 = None
    # Jitter/Shimmer
    try:
        pp = call(snd, "To PointProcess (periodic, cc)", 75, 600)
        jitter_local = call([snd, pp], "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100
        shimmer_local = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3) * 100
    except:
        jitter_local = None; shimmer_local = None
    # HNR
    try:
        hnr = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        mean_hnr = call(hnr, "Get mean", 0, 0)
    except:
        mean_hnr = None
    def safe(v):
        return float(v) if (v is not None and (v==v)) else None
    return {
        "F0_mean_Hz": safe(mean_f0),
        "F0_sd_Hz": safe(stdev_f0),
        "Jitter_local_percent": safe(jitter_local),
        "Shimmer_local_percent": safe(shimmer_local),
        "HNR_mean_dB": safe(mean_hnr),
    }

def compute_similarity(y1, sr1, y2, sr2):
    # MFCC feature
    mfcc1 = librosa.feature.mfcc(y=y1, sr=sr1, n_mfcc=13)
    mfcc2 = librosa.feature.mfcc(y=y2, sr=sr2, n_mfcc=13)
    # Mean across time
    mfcc1_mean = np.mean(mfcc1, axis=1).reshape(1,-1)
    mfcc2_mean = np.mean(mfcc2, axis=1).reshape(1,-1)
    sim = cosine_similarity(mfcc1_mean, mfcc2_mean)[0,0]
    return sim

def vrs_vhi_score(anamnez):
    # Basit puanlama
    score = 0
    questions = ["yuksek_sesli_is","sigara","alkol","reflu","asiri_bagirma"]
    for q in questions:
        if anamnez.get(q): score+=1
    # Ek puanlar evet/1 puan
    extras = ["damak_yarigi","dil_bagi","malokluzon","adenoid_vejetasyon"]
    for e in extras:
        if anamnez.get(e): score+=1
    return score

# ---------------- Session state ----------------
if "page" not in st.session_state:
    st.session_state.page = "home"
if "admin_logged" not in st.session_state:
    st.session_state.admin_logged = False
if "patient_data" not in st.session_state:
    st.session_state.patient_data = {}
if "samples" not in st.session_state:
    st.session_state.samples = []

# ---------------- Pages ----------------
def home_page():
    st.title("🎙️ Ses Patolojisi Ön Tarama App")
    col1,col2 = st.columns(2)
    with col1:
        if st.button("Hasta Girişi", key="btn_patient"):
            st.session_state.page = "patient_anamnez"
    with col2:
        if st.button("Yönetici Girişi", key="btn_admin"):
            st.session_state.page = "admin_login"

def admin_login():
    st.title("Yönetici Girişi")
    pwd = st.text_input("Şifreyi girin", type="password")
    if st.button("Giriş Yap", key="admin_login_btn"):
        if pwd=="12345":
            st.session_state.admin_logged=True
            st.session_state.page="admin_panel"
        else:
            st.error("Şifre yanlış!")

def admin_panel():
    st.title("Yönetici Paneli — Patolojik Örnekler")
    with st.form("upload_form"):
        tanı = st.text_input("Örnek Tanısı")
        files = st.file_uploader("Patolojik Ses Yükle (M4A/MP3/WAV)", accept_multiple_files=True, type=["m4a","mp3","wav"])
        submit = st.form_submit_button("Yükle ve Kaydet")
        if submit and tanı and files:
            for f in files:
                wav_path, y, sr = save_temp_wav_from_any_audio(f)
                st.session_state.samples.append({"tanı":tanı,"wav_path":wav_path,"y":y,"sr":sr})
            st.success(f"{len(files)} dosya kaydedildi.")

def patient_anamnez():
    st.title("Hasta Anamnez")
    with st.form("anamnez_form"):
        name = st.text_input("Hasta adı")
        age = st.number_input("Yaş", min_value=0, max_value=120, value=30)
        sex = st.selectbox("Cinsiyet", ["Belirtmek istemiyorum","Erkek","Kadın"])
        yuksek_sesli_is = st.selectbox("Yüksek sesli ortamda mı çalışıyorsunuz?", ["Hayır","Evet"])=="Evet"
        sigara = st.selectbox("Sigara kullanımı", ["Hayır","Evet"])=="Evet"
        alkol = st.selectbox("Alkol kullanımı", ["Hayır","Evet"])=="Evet"
        reflu = st.selectbox("Reflü", ["Hayır","Evet"])=="Evet"
        asiri_bagirma = st.selectbox("Aşırı bağırma öyküsü", ["Hayır","Evet"])=="Evet"
        damak_yarigi = st.selectbox("Damak yarığı", ["Hayır","Evet"])=="Evet"
        dil_bagi = st.selectbox("Dil bağı", ["Hayır","Evet"])=="Evet"
        malokluzon = st.selectbox("Maloklüzyon", ["Hayır","Evet"])=="Evet"
        adenoid_vejetasyon = st.selectbox("Adenoid vejetasyon", ["Hayır","Evet"])=="Evet"
        submit = st.form_submit_button("Anamnez Tamamla")
        if submit:
            st.session_state.patient_data = {
                "name":name,"age":age,"sex":sex,
                "yuksek_sesli_is":yuksek_sesli_is,"sigara":sigara,"alkol":alkol,
                "reflu":reflu,"asiri_bagirma":asiri_bagirma,
                "damak_yarigi":damak_yarigi,"dil_bagi":dil_bagi,
                "malokluzon":malokluzon,"adenoid_vejetasyon":adenoid_vejetasyon
            }
            st.session_state.page="patient_voice"

def patient_voice():
    st.title("Fonasyon ve Artikülasyon Testleri")
    phrases = ["aaaa","iiii","uuu","eee",
               "Papa patates pişir","Teta tatlı tat","Kaka keki kokla",
               "Sesi seve seve söylerim","Rıza razı razı oldu",
               "Bir berber bir berbere gel beraber bir berber dükkânı açalım demiş"]
    for i, ph in enumerate(phrases):
        st.subheader(f"{i+1}. {ph}")
        col1,col2 = st.columns([2,1])
        with col1:
            f = st.file_uploader(f"{i}_file", type=["wav","mp3","m4a"], key=f"file_{i}")
            if f:
                wav_path,y,sr = save_temp_wav_from_any_audio(f)
                metrics = praat_metrics_from_wav(wav_path)
                st.session_state.patient_data[f"voice_{i}"]={"wav_path":wav_path,"y":y,"sr":sr,"metrics":metrics,"text":ph}
                st.success("Yüklendi ve analiz edildi")
                st.json(metrics)
        with col2:
            st.write("● Tarayıcıdan kayıt yap")
            ctx = webrtc_streamer(key=f"webrtc_{i}", mode=WebRtcMode.SENDONLY,
                                  media_stream_constraints={"audio": True, "video": False})
            if ctx and ctx.state.playing:
                st.info("Kayıt başladı — bitince Stop tuşuna basın ve kaydedin.")
            if st.button(f"Kaydet & Analiz ({i})", key=f"save_{i}"):
                if ctx and ctx.audio_receiver:
                    frames = ctx.audio_receiver.get_frames(timeout=1)
                    try:
                        wav_path,y,sr = save_frames_to_wav(frames)
                        metrics = praat_metrics_from_wav(wav_path)
                        st.session_state.patient_data[f"voice_{i}"]={"wav_path":wav_path,"y":y,"sr":sr,"metrics":metrics,"text":ph}
                        st.success("Kayıt kaydedildi ve analiz edildi")
                        st.json(metrics)
                    except:
                        st.error("Kayıt analiz edilemedi")
    if st.button("Sonuçları Gör", key="results_btn"):
        st.session_state.page="results"

def results_page():
    st.title("Sonuçlar ve Yönlendirme")
    pd = st.session_state.patient_data
    st.subheader("Anamnez")
    st.json({k:v for k,v in pd.items() if not k.startswith("voice")})
    st.subheader("Ses Analizleri")
    patient_voices = [v for k,v in pd.items() if k.startswith("voice")]
    results = []
    for pv in patient_voices:
        best_sim=0; best_tanı=None
        for sample in st.session_state.samples:
            sim = compute_similarity(pv["y"],pv["sr"],sample["y"],sample["sr"])
            if sim>best_sim:
                best_sim=sim
                best_tanı=sample["tanı"]
        res = {"text":pv["text"],"best_match":best_tanı,"similarity":float(best_sim),"metrics":pv["metrics"]}
        results.append(res)
    st.json(results)
    # VRS/VHI
    score = vrs_vhi_score(pd)
    st.write(f"VRS/VHI-10 puanı: {score}")
    st.markdown("### Yönlendirme Önerileri")
    for r in results:
        sim = r["similarity"]
        tanı = r["best_match"]
        if sim>0.85:
            st.success(f"'{r['text']}' → Muhtemel Lezyon: {tanı} (benzerlik {sim:.2f})")
        elif sim>0.6:
            st.warning(f"'{r['text']}' → Olası Lezyon: {tanı} (benzerlik {sim:.2f})")
        else:
            st.info(f"'{r['text']}' → Benzer lezyon bulunamadı (benzerlik {sim:.2f})")
    if st.button("Ana Ekrana Dön", key="back_home"):
        st.session_state.page="home"

# ---------------- Main ----------------
if st.session_state.page=="home":
    home_page()
elif st.session_state.page=="admin_login":
    admin_login()
elif st.session_state.page=="admin_panel":
    if st.session_state.admin_logged:
        admin_panel()
    else:
        st.session_state.page="home"
elif st.session_state.page=="patient_anamnez":
    patient_anamnez()
elif st.session_state.page=="patient_voice":
    patient_voice()
elif st.session_state.page=="results":
    results_page()
