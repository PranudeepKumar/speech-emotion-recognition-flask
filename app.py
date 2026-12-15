from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from pathlib import Path
import tempfile, os, time
from inference import predict_audio, MODEL_READY, MODEL_ERROR

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
ALLOWED = {".wav"}

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    elapsed_ms = None
    if request.method == "POST":
        uploaded = request.files.get("audio")
        if not uploaded or not uploaded.filename:
            error = "Choose a WAV audio file first."
        elif Path(uploaded.filename).suffix.lower() not in ALLOWED:
            error = "Please upload a .wav file. Other formats are not accepted."
        elif not MODEL_READY:
            error = "Model isn't loaded. Put best_wav2vec_head.pt in the models/ folder and restart the app. Details: " + str(MODEL_ERROR)
        else:
            safe_name = secure_filename(uploaded.filename)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                temp_path = tmp.name
            try:
                uploaded.save(temp_path)
                start = time.perf_counter()
                result = predict_audio(temp_path)
                elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
            except Exception as exc:
                error = "Could not analyse this WAV. Ensure it contains playable speech. Details: " + str(exc)
            finally:
                try: os.remove(temp_path)
                except OSError: pass
    return render_template("index.html", result=result, error=error, elapsed_ms=elapsed_ms,
                           model_ready=MODEL_READY, model_error=MODEL_ERROR)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
