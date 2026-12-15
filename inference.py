from pathlib import Path
import numpy as np
import librosa
import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModel

LABELS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
SR = 16000
MAX_SECONDS = 6
WEIGHTS_PATH = Path(__file__).parent / "models" / "best_wav2vec_head.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_READY = False
MODEL_ERROR = None
model = None
feature_extractor = None

class Wav2VecEmotion(nn.Module):
    # Must mirror the architecture in the submitted Milestone 2 notebook.
    def __init__(self, encoder, hidden_size, n_classes=6):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_classes)
        )
    def forward(self, input_values, attention_mask=None):
        self.encoder.eval()
        with torch.no_grad():
            outputs = self.encoder(input_values=input_values, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state
            if attention_mask is not None:
                frame_mask = torch.nn.functional.interpolate(
                    attention_mask.unsqueeze(1).float(),
                    size=hidden.size(1), mode="nearest"
                ).squeeze(1)
                pooled = (hidden * frame_mask.unsqueeze(-1)).sum(1) / frame_mask.sum(1).clamp(min=1)
            else:
                pooled = hidden.mean(dim=1)
        return self.classifier(pooled)

def _load_model():
    global model, feature_extractor, MODEL_READY, MODEL_ERROR
    if not WEIGHTS_PATH.exists():
        MODEL_ERROR = f"Missing weights file: {WEIGHTS_PATH}"
        return
    try:
        feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-base")
        encoder = AutoModel.from_pretrained("facebook/wav2vec2-base")
        model = Wav2VecEmotion(encoder, encoder.config.hidden_size, len(LABELS))
        state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(DEVICE).eval()
        MODEL_READY = True
        MODEL_ERROR = None
    except Exception as exc:
        MODEL_ERROR = repr(exc)
        model = None

_load_model()

def predict_audio(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    max_len = SR * MAX_SECONDS
    audio = audio[:max_len]
    if len(audio) < max_len:
        audio = np.pad(audio, (0, max_len-len(audio)))
    audio = audio.astype(np.float32)
    inputs = feature_extractor(audio, sampling_rate=SR, padding=True,
                               truncation=True, max_length=max_len, return_tensors="pt")
    input_values = inputs["input_values"].to(DEVICE)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(DEVICE)
    with torch.no_grad():
        logits = model(input_values, attention_mask)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    ranking = sorted(zip(LABELS, probs.tolist()), key=lambda x: x[1], reverse=True)
    return {"label": ranking[0][0], "confidence": ranking[0][1]*100,
            "scores": [{"label": k, "score": v*100} for k,v in ranking]}
