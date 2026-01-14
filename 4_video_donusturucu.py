import cv2
import numpy as np
import os
import mediapipe as mp

# --- AYARLAR ---
# Videolarının olduğu klasör (Senin dosbanda 'kullanılan_videolar' yazıyordu)
SOURCE_PATH = 'kullanılan_videolar'   
# Yeni ve temiz verilerin kaydedileceği yer
EXPORT_PATH = 'MP_Data_PRO'            
SEQUENCE_LENGTH = 30                 
KOPYA_SAYISI = 30                    

# MediaPipe Ayarları
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.35
)

# Klasör Kontrolü
if not os.path.exists(SOURCE_PATH):
    print(f"❌ HATA: '{SOURCE_PATH}' klasörü bulunamadı!")
    print("Lütfen videoların olduğu klasör adını kontrol et.")
    exit()

actions = np.array(os.listdir(SOURCE_PATH))
print(f"📂 İşlenecek Sınıflar: {actions}")
print(f"🚀 PRO MODU AKTİF: Veriler sadece kopyalanmayacak, çeşitlendirilecek!")

# --- YARDIMCI FONKSİYONLAR ---

def extract_keypoints(results):
    """ X, Y, Z verilerini çıkarır (126 Boyut) """
    lh = np.zeros(21*3)
    rh = np.zeros(21*3)
    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_handedness in enumerate(results.multi_handedness):
            label = hand_handedness.classification[0].label
            landmarks = results.multi_hand_landmarks[idx].landmark
            # Flatten: [x, y, z, x, y, z...]
            hand_data = np.array([[lm.x, lm.y, lm.z] for lm in landmarks]).flatten()
            if label == 'Left': lh = hand_data
            else: rh = hand_data
    return np.concatenate([lh, rh])

def augment_data(data, noise_level=0.015, scale_range=(0.90, 1.10)):
    """ 
    🔥 SİHİRLİ DOKUNUŞ: Veriyi Rastgele Değiştirme (Data Augmentation)
    Modelin ezberlemesini önlemek için veriye hafif parazit ve boyut değişimi ekler.
    """
    data = np.array(data)
    
    # 1. Gürültü Ekleme (Titreme simülasyonu)
    noise = np.random.normal(0, noise_level, data.shape)
    data_noisy = data + noise
    
    # 2. Ölçekleme (Eli büyüt/küçült simülasyonu)
    # Kameraya yakınlaşma/uzaklaşma etkisi yaratır
    scale = np.random.uniform(scale_range[0], scale_range[1])
    data_scaled = data_noisy * scale
    
    return data_scaled

# --- ANA DÖNGÜ ---
for action in actions:
    action_path = os.path.join(SOURCE_PATH, action)
    if not os.path.isdir(action_path): continue

    # Sadece video dosyalarını al
    video_files = [f for f in os.listdir(action_path) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    
    if len(video_files) == 0:
        print(f"⚠️ UYARI: '{action}' içinde video yok, geçiliyor.")
        continue

    # Hedef klasörü oluştur
    target_path = os.path.join(EXPORT_PATH, action)
    os.makedirs(target_path, exist_ok=True)
    
    # Her videoyu işle
    for video_file in video_files:
        print(f"🔄 İşleniyor: {action}/{video_file}...")
        
        cap = cv2.VideoCapture(os.path.join(action_path, video_file))
        frames_raw = [] 
        
        # --- VİDEOYU OKU ---
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)
            
            # Veriyi al (El varsa)
            if results.multi_hand_landmarks:
                keypoints = extract_keypoints(results)
                frames_raw.append(keypoints)
                
            # Eğer el yoksa ve liste boşsa (henüz başlamadıysa) atla (Intro geçme)
            elif len(frames_raw) == 0:
                continue
            
            # 60 kareden fazlasına gerek yok (RAM tasarrufu)
            if len(frames_raw) > 60: break
                
        cap.release()

        # Eğer hiç el bulunamadıysa
        if len(frames_raw) == 0:
            print(f"   ❌ HATA: '{video_file}' içinde hiç el bulunamadı!")
            continue

        # Padding (Eksikse son kareyle tamamla)
        while len(frames_raw) < SEQUENCE_LENGTH:
            frames_raw.append(frames_raw[-1] if len(frames_raw) > 0 else np.zeros(126))

        # Sadece ilk 30 kareyi temel al
        base_sequence = frames_raw[:SEQUENCE_LENGTH]

        # --- AUGMENTATION & KAYDETME ---
        # Mevcut klasördeki sayıya göre devam et (üstüne yazmasın)
        baslangic_sayisi = len(os.listdir(target_path))
        
        for i in range(KOPYA_SAYISI):
            folder_num = baslangic_sayisi + i
            save_path = os.path.join(target_path, str(folder_num))
            os.makedirs(save_path, exist_ok=True)

            for frame_num, frame_data in enumerate(base_sequence):
                # 🔥 PRO KISMI: Her kopya birbirinden farklı olsun!
                # İlk kopya (0) orijinal kalsın, diğerleri değişsin.
                if i == 0:
                    final_data = frame_data
                else:
                    final_data = augment_data(frame_data)
                    
                np.save(os.path.join(save_path, f"{frame_num}.npy"), final_data)

print(f"\n🎉 İŞLEM TAMAMLANDI! Veriler '{EXPORT_PATH}' klasörüne kaydedildi.")