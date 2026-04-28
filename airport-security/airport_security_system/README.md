# Airport Security System

## Run Locally

```bash
cd airport_security_system
python -m pip install -r requirements.txt
python main.py --mode run --port 38417
```

This starts the local browser UI at `http://127.0.0.1:38417`.

If that port is already busy, the app automatically uses the next free port starting from `38417`.

If the app says model files are missing, make sure these files exist before running:

- `models/face/resnet18_face_emotion.pth`
- `models/voice/voice_emotion_model.pth`
