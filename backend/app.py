import os
import time
import torch # type: ignore
import pprint 
import tempfile
import urllib.request
import urllib.error
import urllib.request
from collections import defaultdict, deque
from pathlib import Path
from dotenv import load_dotenv # type: ignore
from google.auth.transport import requests as google_requests # type: ignore
from google.oauth2 import id_token as google_id_token # type: ignore
from google.cloud import storage # type: ignore
from models.gan import Generator, Conditioner
from models.vae import DrumVAE, DrumVAEConfig
from utilities.gan_gen import generate as generate_gan
from utilities.vae_gen import generate as generate_vae
from utilities.files import (
    append_gan_tensor_to_drums,
    save_gan_tensor_to_drums,
    process_midi_to_tensor_list,
)
from utilities.midi import get_midi_file_from_gcs
from utilities.sampler import get_audio_file_for_sampler
from flask import Flask, Response, abort, jsonify, request, send_from_directory, url_for, send_file # type: ignore
from flask_cors import CORS # type: ignore
from werkzeug.middleware.proxy_fix import ProxyFix # type: ignore

pp = pprint.PrettyPrinter(indent=4)

load_dotenv()
APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = str(APP_DIR)

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GENERATION_SERVICE_URL = os.getenv(
    "GENERATION_SERVICE_URL",
    "http://127.0.0.1:5002/api/internal/generate",
)
RATE_LIMIT = int(os.getenv("API_RATE_LIMIT", "60"))
RATE_WINDOW_SECONDS = 60

# GCS Buckets
MODEL_WEIGHTS = os.getenv("GCS_MODEL_WEIGHTS", "your-gan-model-bucket")
GCS_GENERATED_MIDI = os.getenv("GCS_GENERATED_MIDI", "some_drum_thingys") 
GCS_DRUM_SAMPLES = os.getenv("GCS_DRUM_SAMPLES", "sampler-audio-files-go-here")

LATENT_DIM = int(os.getenv("LATENT_DIM", "100"))
MIN_PITCH = int(os.getenv("MIN_PITCH", "22"))
MAX_PITCH = int(os.getenv("MAX_PITCH", "59"))
W = int(os.getenv("W", "16"))
CHORD_DIM = int(os.getenv("CHORD_DIM", "0"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEV = os.getenv("DEV", "False").lower() in {"1", "true", "yes", "on"}
MODEL = os.getenv("MODEL", "gan").lower()

request_times: defaultdict[str, deque[float]] = defaultdict(deque)

app = Flask(__name__)

# Proxy fix to intercept headers from reverse proxies (like Nginx) to get the correct client IP and protocol (force HTTPS)
app.wsgi_app = ProxyFix(
    app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1
)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
allowed_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
CORS(app, resources={r"/api/*": {"origins": [origin.strip() for origin in allowed_origins]}}, supports_credentials=True)

def authenticate_user():
    authorization = request.headers.get("Authorization", "")
    if not authorization.startswith("Bearer "):
        return jsonify({"error": "Google authentication is required."}), 401
    if not GOOGLE_CLIENT_ID:
        app.logger.error("GOOGLE_CLIENT_ID is not configured; refusing user authentication")
        return jsonify({"error": "User authentication is not configured."}), 503

    token = authorization.removeprefix("Bearer ").strip()
    try:
        google_id_token.verify_oauth2_token(
            token,
            google_requests.Request(),
            GOOGLE_CLIENT_ID,
        )
    except ValueError:
        app.logger.warning("Invalid Google authentication token")
        return jsonify({"error": "Invalid Google authentication token."}), 401
    return None


@app.before_request
def protect_api():
    if (
        request.method == "OPTIONS"
        or not request.path.startswith("/api/")
        or request.path == "/api/generate"
        or request.path == "/api/health"
        or (DEV and request.path.startswith("/api/midi/"))
    ):
        return None

    now = time.monotonic()
    client = request.remote_addr or "unknown"
    recent_requests = request_times[client]
    while recent_requests and now - recent_requests[0] >= RATE_WINDOW_SECONDS:
        recent_requests.popleft()
    if len(recent_requests) >= RATE_LIMIT:
        return jsonify({"error": "Too many requests. Try again later."}), 429
    recent_requests.append(now)
    return None


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health():
    return jsonify({"message": "API is online."}), 200

@app.route("/api/generate", methods=["POST"])
def frontend_generate():
    """Forward browser requests without exposing the service API key."""
    
    authentication_error = authenticate_user()
    if authentication_error:
        return authentication_error 
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A JSON object is required."}), 400

    upstream_request = urllib.request.Request(
        GENERATION_SERVICE_URL,
        data=jsonify(payload).get_data(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(upstream_request, timeout=60) as upstream_response:
            return Response(
                upstream_response.read(),
                status=upstream_response.status,
                content_type=upstream_response.headers.get_content_type(),
            )
    except urllib.error.HTTPError as error:
        return Response(
            error.read(),
            status=error.code,
            content_type=error.headers.get_content_type(),
        )
    except urllib.error.URLError:
        app.logger.exception("Generation service is unavailable")
        return jsonify({"error": "Generation service is unavailable."}), 502

@app.route("/api/internal/generate", methods=["POST"])
def generate():
    # ===========================================
    # genre: genre.toLowerCase(),
    # creativity: parseFloat(creativity),
    # midi_filename: cleanedFilename,
    # num_bars: parseInt(numBars, 10),
    # midi_url: midiUrl || ''
    # ===========================================
    payload = request.get_json(silent=True)
    print(f"Received payload for generation: {payload}")
    if not isinstance(payload, dict):
        return jsonify({"error": "A JSON object is required."}), 400
    
    try:
        genre = payload.get("genre", "all").lower()
        creativity = float(payload.get("creativity", 1.0))
        midi_filename = Path(
            str(payload.get("midi_filename", "generated_sample"))
        ).name
        num_bars = int(payload.get("num_bars", 4))
        midi_url = payload.get("midi_url", None)
        
        if MODEL == "vae":
            generator = DrumVAE(
                DrumVAEConfig(
                    input_shape=(1, MAX_PITCH - MIN_PITCH + 1, W),
                    latent_dim=LATENT_DIM,
                )
            ).to(DEVICE)
            conditioner = None
        elif MODEL == "gan":
            generator = Generator(
                min_pitch=MIN_PITCH,
                max_pitch=MAX_PITCH,
                w=W,
                latent_dim=LATENT_DIM,
                chord_dim=CHORD_DIM,
            ).to(DEVICE)
            
            conditioner = Conditioner(
                min_pitch=MIN_PITCH,
                max_pitch=MAX_PITCH,
                w=W
            ).to(DEVICE)
        else:
            raise ValueError(f"Unsupported model '{MODEL}'. Expected 'gan' or 'vae'.")
        
        source_midi_path = None
        if midi_url:
            with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as temp_file:
                source_midi_path = temp_file.name
            try:
                urllib.request.urlretrieve(midi_url, source_midi_path)
                custom_conditions = process_midi_to_tensor_list(
                    midi_path=source_midi_path,
                    target_bpm=120,
                    time_signature=(4, 4),
                    stride=W,
                    device=DEVICE,
                )
                if not isinstance(custom_conditions, list) or not custom_conditions:
                    raise ValueError("The conditioning MIDI does not contain a complete bar.")
            except (urllib.error.URLError, OSError, ValueError):
                if source_midi_path and os.path.exists(source_midi_path):
                    os.unlink(source_midi_path)
                raise
        else:
            custom_conditions = None

        generation_options = {
            "genre": genre,
            "device": DEVICE,
            "min_pitch": MIN_PITCH,
            "max_pitch": MAX_PITCH,
            "w": W,
            "latent_dim": LATENT_DIM,
            "num_bars": num_bars,
            "creativity": creativity,
            "custom_conditions": custom_conditions,
            "is_dev": DEV,
            "bucket_name": MODEL_WEIGHTS,
        }
        if MODEL == "vae":
            generated_bars = generate_vae(generator=generator, **generation_options)
        else:
            generated_bars = generate_gan(
                generator=generator,
                conditioner=conditioner,
                **generation_options,
            )
        
        output_path = (
            str(APP_DIR / f"{midi_filename}.mid")
            if DEV
            else f"{midi_filename}.mid"
        )
        
        if source_midi_path:
            file_location = append_gan_tensor_to_drums(
                base_midi_path=source_midi_path,
                tensor_input=generated_bars,
                output_path=output_path,
                bpm=120,
                is_dev=DEV,
                bucket_name=GCS_GENERATED_MIDI
            )
        else:
            file_location = save_gan_tensor_to_drums(
                tensor_input=generated_bars,
                output_path=output_path,
                bpm=120,
                is_dev=DEV,
                bucket_name=GCS_GENERATED_MIDI
            )
        if source_midi_path and os.path.exists(source_midi_path):
            os.unlink(source_midi_path)
        return jsonify({
            "message": f"Generated a bar of music at {len(generated_bars)} in the location: {file_location}",
            "signed_url": url_for(
                "serve_generated_midi",
                filename=Path(file_location).name,
                _external=True,
            )
        }), 200
        
    
    except (TypeError, ValueError):
        return jsonify({"error": "Error during generation attempt."}), 400
    
@app.get("/api/sampler/<path:filename>")
def serve_generated_audio_files_from_gcs(filename: str):
    # Serves audio files from GCS for production purposes. In development, audio files are served directly from the local filesystem.
    if DEV:
        local_path = Path(__file__).parent / "frontend" / "static" / "audio" / filename
        print(local_path)
        if local_path.exists() and local_path.is_file():
            return send_file(local_path, mimetype="audio/wav")
        else:
            return jsonify({"error": "Requested audio file not found in development environment."}), 404
    try:
        # print(f"Requesting audio file: {filename} from GCS bucket: {GCS_DRUM_SAMPLES}")
        return get_audio_file_for_sampler(filename, GCS_DRUM_SAMPLES)
    except Exception as e:
        app.logger.exception("Error while serving generated audio files from GCS")
        return jsonify({"error": "An error occurred while processing your request."}), 500

@app.get("/api/midi/<path:filename>")
def serve_generated_midi(filename: str):
    if DEV:
        # If DEV uses a local path, handle it here and serve the file directly from the local filesystem.
        local_path = APP_DIR / filename
        if local_path.exists() and local_path.is_file():
            return send_file(local_path, mimetype="audio/midi")
        else:
            return jsonify({"error": "Requested MIDI file not found in development environment."}), 404
    try:
        # print(f"Requesting MIDI file: {filename} from GCS bucket: {GCS_GENERATED_MIDI}")
        return get_midi_file_from_gcs(filename, GCS_GENERATED_MIDI)
    except Exception as e:
        print(f"Error streaming MIDI from GCS: {e}")
        return jsonify({"error": "Failed to stream the requested file"}), 500
    
@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def catch_all(path: str):
    print(f"Received request for path: {path} at the time of {os.path.abspath(__file__)}")
    return send_from_directory(STATIC_DIR, 'index.html')

if __name__ == "__main__":
    if DEV:
        port = int(os.getenv("PORT", "5002"))
    else:
        port = int(os.getenv("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, debug=DEV)