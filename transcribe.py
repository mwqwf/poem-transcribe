import json, subprocess, os, sys
from faster_whisper import WhisperModel

SRC = "poem.ogg"
CH = 60.0
probe = subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","json",SRC])
dur = float(json.loads(probe)["format"]["duration"])
print("duration", dur, flush=True)
model = WhisperModel("model-large-v3", device="cpu", compute_type="int8")
segs_all = []
start = 0.0
while start < dur:
    part = "part.wav"
    subprocess.run(["ffmpeg","-y","-v","error","-ss",str(start),"-t",str(CH),"-i",SRC,"-ar","16000","-ac","1",part], check=True)
    segs, info = model.transcribe(part, language="ar", beam_size=5, vad_filter=False, condition_on_previous_text=True)
    for s in segs:
        segs_all.append({"start": round(start+s.start,2), "end": round(start+s.end,2), "text": s.text})
        print(f"[{start+s.start:8.2f} -> {start+s.end:8.2f}] {s.text}", flush=True)
    start += CH
with open("segments.json","w") as f:
    json.dump(segs_all, f, ensure_ascii=False, indent=1)
with open("transcript.txt","w") as f:
    f.write("\n".join(s["text"].strip() for s in segs_all))
print("DONE", len(segs_all), flush=True)
