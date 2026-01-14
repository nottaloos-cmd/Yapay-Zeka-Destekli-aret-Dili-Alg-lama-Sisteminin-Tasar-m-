import sys
import io
import cv2
import numpy as np
import os
import mediapipe as mp
from tensorflow.keras.models import load_model
from gtts import gTTS
from deep_translator import GoogleTranslator
import pygame
import time
import threading

# Konsol
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# --- AYARLAR ---
MODEL_PATH = 'model_juri_PRO.h5'   # 🔥 PRO Model
LABEL_PATH = 'actions.npy'         # Güncel Etiketler

CONFIDENCE_THRESHOLD = 0.95        # Yüksek Güven
STABILITY_FRAMES = 12              # Biraz daha seri tepki için 15'ten 12'ye çektim
SAME_WORD_COOLDOWN = 3.5           # Tekrar süresi

DILLER = {
    "1": {"code": "tr", "name": "TURKCE"},
    "2": {"code": "en", "name": "INGILIZCE"},
    "3": {"code": "de", "name": "ALMANCA"},
    "4": {"code": "fr", "name": "FRANSIZCA"},
    "5": {"code": "ar", "name": "ARAPCA"},
}
aktif_dil = DILLER["1"]

# Model Yükleme
if not os.path.exists(MODEL_PATH):
    print("❌ Model bulunamadı! Önce eğitimi tamamla.")
    exit()

model = load_model(MODEL_PATH)
actions = np.load(LABEL_PATH)
print(f"✅ Sistem Hazır. Sınıflar: {len(actions)}")

# MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils
pygame.mixer.init()

# --- FONKSİYONLAR ---
def ses_ve_ceviri_thread(kelime, hedef_dil_kodu):
    def run():
        try:
            metin = kelime
            if hedef_dil_kodu != 'tr':
                metin = GoogleTranslator(source='auto', target=hedef_dil_kodu).translate(kelime)
            
            if pygame.mixer.music.get_busy(): return
            
            tts = gTTS(text=metin, lang=hedef_dil_kodu, slow=False)
            fname = f"temp_{int(time.time())}.mp3"
            tts.save(fname)
            pygame.mixer.music.load(fname)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy(): time.sleep(0.1)
            pygame.mixer.music.unload()
            try: os.remove(fname)
            except: pass
        except Exception as e: print(e)
    threading.Thread(target=run).start()

def extract_keypoints(results):
    lh = np.zeros(21*3)
    rh = np.zeros(21*3)
    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_handedness in enumerate(results.multi_handedness):
            lbl = hand_handedness.classification[0].label
            marks = results.multi_hand_landmarks[idx].landmark
            data = np.array([[lm.x, lm.y, lm.z] for lm in marks]).flatten()
            if lbl == 'Left': lh = data
            else: rh = data
    return np.concatenate([lh, rh])

# --- MAIN LOOP ---
sequence = []
sentence = []
predictions = []
last_spoken_word = ""
last_speak_time = 0

cap = cv2.VideoCapture(0)
cap.set(3, 640) # 640x480 RAM dostudur
cap.set(4, 480)

print("🎥 KAMERA AÇIK. Çıkış: 'q', Dil: 1-5")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = hands.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    if results.multi_hand_landmarks:
        for marks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, marks, mp_hands.HAND_CONNECTIONS)
        
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:]
        
        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            best_idx = np.argmax(res)
            conf = res[best_idx]
            
            if conf > CONFIDENCE_THRESHOLD:
                predictions.append(best_idx)
                predictions = predictions[-STABILITY_FRAMES:]
                
                # Kararlılık Kontrolü
                if len(predictions) == STABILITY_FRAMES:
                    if np.unique(predictions)[0] == best_idx:
                        current_action = actions[best_idx]
                        current_time = time.time()
                        
                        # Tekrar Konuşma Kontrolü
                        if current_action != last_spoken_word or (current_time - last_speak_time) > SAME_WORD_COOLDOWN:
                            sentence.append(current_action)
                            if len(sentence) > 5: sentence = sentence[-5:]
                            
                            ses_ve_ceviri_thread(current_action, aktif_dil['code'])
                            
                            last_spoken_word = current_action
                            last_speak_time = current_time
                            predictions = [] # Reset

    # Arayüz
    cv2.rectangle(image, (0,0), (640, 40), (245, 117, 16), -1)
    cv2.putText(image, ' '.join(sentence), (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Durum
    dt = time.time() - last_speak_time
    status = f"BEKLE ({int(SAME_WORD_COOLDOWN - dt)}s)" if dt < SAME_WORD_COOLDOWN else "HAZIR"
    col = (0,0,255) if dt < SAME_WORD_COOLDOWN else (0,255,0)
    
    cv2.putText(image, f"DIL: {aktif_dil['name']} | {status}", (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    
    cv2.imshow('PRO ISARET DILI', image)
    
    k = cv2.waitKey(1) & 0xFF
    if k == ord('q'): break
    if chr(k) in DILLER: aktif_dil = DILLER[chr(k)]

cap.release()
cv2.destroyAllWindows()