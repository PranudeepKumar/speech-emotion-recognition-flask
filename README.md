# Speech Emotion Recognition — Milestone 3 Flask app

This app uses the model architecture and preprocessing from the supplied Milestone 2 Colab notebook: `facebook/wav2vec2-base`, mean pooling, a two-layer six-class head, 16 kHz mono audio, truncation/padding to 6 seconds, and softmax score display.

## 1. Put the model file in place
Create `models` beside `app.py`, then copy your downloaded `best_wav2vec_head.pt` into it:
`models/best_wav2vec_head.pt`

The uploaded checkpoint was verified to contain the full encoder plus classifier state dict (215 entries), so loading is strict and it is not treated as a head-only checkpoint.

## 2. Windows setup
Install Python 3.10 or 3.11 if available (PyTorch/Librosa compatibility tends to be smoother than bleeding-edge Python).
Open Command Prompt in this folder:

```bat
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

First startup downloads the public Hugging Face `facebook/wav2vec2-base` config/feature extractor and encoder; network access is required. The checkpoint then restores the trained weights. CPU works but initial load and inference may be slow.

## Test
- valid WAV containing speech
- silent/empty WAV or corrupted WAV
- non-WAV file (rejected)
- compare the same sample's top label and class scores with notebook `predict_wav_file`

Softmax scores are not calibrated confidence. This app classifies acted CREMA-D labels, not real mental state.
## Model Weights

Download the trained model weights from [Google Drive](https://drive.google.com/file/d/15ZFCiZOkKiPdnt0NzdmEcIsnQAYDcJPm/view?usp=drive_link) and place the downloaded file inside the `models` folder before running the application.
## Model Weights

Download the trained model weights here:

[Download best_wav2vec_head.pt](https://drive.google.com/file/d/15ZFCiZOkKiPdnt0NzdmEcIsnQAYDcJPm/view?usp=sharing)

Place the downloaded file inside the `models` folder before running the application.
