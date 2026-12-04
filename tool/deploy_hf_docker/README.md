---
title: LiemWhisper Live STT
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# LiemWhisper Live STT (Docker Space)

Full Python / Faster-Whisper + Cross-Lingual Phonetic Gating inference demo for Vietnamese–English code-switched technical speech.

- Supports live browser `MediaRecorder` microphone capture across Chrome, Edge, Firefox, and Safari iOS (no Web Speech API dependency).
- Supports audio upload (`.wav`, `.webm`, `.mp3`, `.m4a`) normalized to 16 kHz mono WAV.
- Supports toggling **Zero-Alias Algorithmic G2P** vs. **Curated In-Domain Alias Lexicon** for transparent ablation testing.

### Build locally from repository root (`Liem/LiemWhisper`):
```bash
docker build -f tool/deploy_hf_docker/Dockerfile -t liemwhisper-live .
docker run -p 7860:7860 liemwhisper-live
```
