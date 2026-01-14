import sys
import io
import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
import wandb
from wandb.integration.keras import WandbCallback

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# --- AYARLAR ---
DATA_PATH = 'MP_Data_PRO' # Yeni Veri Yolu
MODEL_NAME = 'model_juri_PRO.h5'
wandb.init(project="isaret-dili-projesi", name="LSTM-Pro-Training")

if not os.path.exists(DATA_PATH):
    print("❌ Veri klasörü yok! Önce 6_veri_duzeltici_PRO.py çalıştır.")
    exit()

actions = np.array(os.listdir(DATA_PATH))
print(f"🚀 Sınıflar yükleniyor: {len(actions)} adet")

# Verileri Yükle
sequences, labels = [], []
label_map = {label:num for num, label in enumerate(actions)}

for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    # Klasörleri sayısal sıraya göre veya rastgele alabiliriz
    for sequence in os.listdir(action_path):
        window = []
        for frame_num in range(30):
            res = np.load(os.path.join(action_path, sequence, "{}.npy".format(frame_num)))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)
y = to_categorical(labels).astype(int)

# Veriyi Karıştır ve Böl (%5 Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05, random_state=42)

# --- MODEL MİMARİSİ (PRO) ---
model = Sequential()

# 1. LSTM Katmanı
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 126)))
model.add(BatchNormalization()) # Stabilizasyon için

# 2. LSTM Katmanı + Dropout (Ezber bozmak için)
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(Dropout(0.2)) # %20 nöronu rastgele kapat

# 3. Son LSTM Katmanı
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dropout(0.2))

# Karar Katmanları
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# Callbacks
checkpoint = ModelCheckpoint(MODEL_NAME, monitor='categorical_accuracy', verbose=1, save_best_only=True, mode='max')
lr_scheduler = ReduceLROnPlateau(monitor='categorical_accuracy', factor=0.5, patience=10, verbose=1)
early_stop = EarlyStopping(monitor='categorical_accuracy', patience=40, restore_best_weights=True)

print("🧠 Pro Eğitim Başlıyor...")
model.fit(X_train, y_train, epochs=250, callbacks=[checkpoint, lr_scheduler, early_stop, WandbCallback()], validation_data=(X_test, y_test))

print(f"🎉 Eğitim Bitti! Model: {MODEL_NAME}")