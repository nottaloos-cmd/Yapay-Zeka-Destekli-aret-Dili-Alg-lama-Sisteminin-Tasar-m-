import yt_dlp
import os
import sys
import io

# Konsolu Türkçe karakterlere uyarla
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# --- AYARLAR ---
DOWNLOAD_FOLDER = "Indirilen_Videolar" 

def video_indir():
    os.system('cls' if os.name == 'nt' else 'clear')
    print("==========================================")
    print("   🎥 YOUTUBE VİDEO İNDİRİCİ (BASİT MOD) 🎥   ")
    print("==========================================")
    
    # 1. Klasör İsmi
    hareket_adi = input("📌 Hangi kelime için indiriyorsun? (Örn: merhaba): ").strip()
    if not hareket_adi: return
    
    # 2. YouTube Linki
    url = input("🔗 Video Linkini Yapıştır: ").strip()
    if not url: return

    # Kayıt Yeri
    hedef_klasor = os.path.join(DOWNLOAD_FOLDER, hareket_adi)
    if not os.path.exists(hedef_klasor):
        os.makedirs(hedef_klasor)
    
    print(f"\n⬇️ '{hareket_adi}' klasörüne indiriliyor...")

    # --- DÜZELTME BURADA YAPILDI ---
    # 'best[ext=mp4]': En iyi kalitedeki TEK PARÇA mp4 dosyasını ister.
    # Böylece ses ve görüntüyü birleştirmek zorunda kalmaz (FFmpeg istemez).
    ydl_opts = {
        'format': 'best[ext=mp4]', 
        'outtmpl': f'{hedef_klasor}/%(title)s.%(ext)s',
        'quiet': False,
        'no_warnings': True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        print("\n✅ İNDİRME BAŞARILI!")
        print(f"📁 Dosya Yeri: {hedef_klasor}")
    except Exception as e:
        print(f"\n❌ HATA: {e}")

if __name__ == "__main__":
    if not os.path.exists(DOWNLOAD_FOLDER):
        os.makedirs(DOWNLOAD_FOLDER)
        
    while True:
        video_indir()
        devam = input("\nBaşka video indirecek misin? (e/h): ")
        if devam.lower() != 'e':
            break