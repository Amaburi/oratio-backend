"""Exercise local models without microphone or private thesis data."""
import asyncio
import sys
from app.dialogue import Answer, ask_ollama, recognizer, verify_probe


async def check():
    ok = True
    try:
        recognizer()
        print("Whisper small siap (bobot dimuat, audio belum diuji).")
    except Exception as exc:
        print("Whisper belum siap. Jalankan sh setup-dialogue.sh.", type(exc).__name__)
        ok = False
    sample = Answer(title="Evaluasi pengenalan suara",
                    passage="Penelitian ini membandingkan dua metode pengenalan suara.",
                    question="Mengapa metode ini dipilih?",
                    answer="Saya memilih model yang lebih ringan agar waktu respons tetap singkat.")
    try:
        result = verify_probe(sample, await ask_ollama(sample, {"attempts": 0}))
        print("Ollama siap.", result.question)
    except ValueError:
        print("Ollama merespons tetapi pertanyaan tidak lolos pemeriksaan. Coba lagi.")
        ok = False
    except Exception as exc:
        print("Buka Ollama dan jalankan ollama pull qwen2.5:3b.",type(exc).__name__)
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(check()))
