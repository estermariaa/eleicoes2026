import pandas as pd
import os
import subprocess
import whisper

audio_folder = "audios"
transcription_folder = "transcriptions"
log_folder = "logs"
log_file = os.path.join(log_folder, "progresso_local.log")

os.makedirs(audio_folder, exist_ok=True)
os.makedirs(transcription_folder, exist_ok=True)
os.makedirs(log_folder, exist_ok=True)

def load_progress():
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            return set(f.read().splitlines())
    return set()

def save_progress(video_id):
    with open(log_file, "a") as f:
        f.write(video_id + "\n")

print("[*] A carregar o modelo Whisper (SMALL) na GTX 1650...")
modelo = whisper.load_model("small").to("cuda")

print("[*] A ler a base de dados...")
df = pd.read_csv("videos_youtube_eleicoes_2026_COMPLETO.csv")
video_ids = df["video_id"].drop_duplicates().astype(str).tolist()

completed_videos = load_progress()

for video_id in video_ids:
    if video_id in completed_videos:
        continue
        
    output_text = os.path.join(transcription_folder, f"{video_id}.txt")
    audio_path = os.path.join(audio_folder, f"{video_id}.mp3")
    url = f"https://www.youtube.com/watch?v={video_id}"
    
    if os.path.exists(output_text):
        save_progress(video_id)
        continue

    print(f"\n--- A processar localmente: {video_id} ---")
    try:
        subprocess.run(
            ["yt-dlp", "-f", "bestaudio", "--extract-audio", "--audio-format", "mp3",
             "-o", f"{audio_folder}/%(id)s.%(ext)s", url],
            check=True, text=True, capture_output=True
        )
        
        result = modelo.transcribe(audio_path, language="portuguese", fp16=False)
        
        with open(output_text, "w", encoding="utf-8") as f:
            f.write(result["text"])
            
        save_progress(video_id)
        print(f"  [OK] Transcrição guardada em {output_text}")
        
    except Exception as e:
        print(f"  [ERRO] Falha ao processar {video_id}: {str(e)}")
        
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)
            print(f"  [LIMPEZA] {video_id}.mp3 eliminado.")

print("\n[*] Processamento concluído!")