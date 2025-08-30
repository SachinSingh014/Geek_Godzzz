import whisper
import sounddevice as sd
import numpy as np
import queue
import sys

# Load Whisper model (CPU mode)
model = whisper.load_model("base", device="cpu")

# Audio config
samplerate = 16000  # Whisper expects 16kHz
blocksize = 4000    # Size of each audio chunk
q = queue.Queue()

# Callback to collect audio
def callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    q.put(indata.copy())

def transcribe_stream():
    print("🎤 Listening... press Ctrl+C to stop")
    try:
        with sd.InputStream(samplerate=samplerate, channels=1, callback=callback, blocksize=blocksize):
            buffer = np.empty((0, 1), dtype=np.float32)
            while True:
                buffer = np.concatenate((buffer, q.get()))
                
                # Process in 5s chunks
                if len(buffer) / samplerate >= 5:
                    audio_chunk = buffer.flatten()
                    result = model.transcribe(audio_chunk, fp16=False)
                    print("You said:", result["text"].strip())
                    buffer = np.empty((0, 1), dtype=np.float32)

    except KeyboardInterrupt:
        print("\n🛑 Stopped")

if __name__ == "__main__":
    transcribe_stream()
