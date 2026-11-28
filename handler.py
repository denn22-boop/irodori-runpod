"""RunPod Serverless handler wrapping the official Irodori-TTS-Server.

Starts the OpenAI-compatible Irodori server on localhost at worker boot,
then translates RunPod job input into /v1/audio/speech calls.

Job input (JSON):
  {
    "text": "読み上げるセリフ",                  # required
    "reference_audio_base64": "<base64 wav/mp3>", # optional: clone this voice (no transcript needed)
    "caption": "落ち着いた低めの女性の声",          # optional: Voice Design (used when no reference audio)
    "seed": 1234,                                  # optional
    "num_steps": 40                                # optional
  }

Job output:
  { "audio_base64": "<base64 wav>", "format": "wav" }
"""

import base64
import os
import subprocess
import sys
import time
import uuid

import requests
import runpod

PORT = int(os.environ.get("IRODORI_PORT", "8088"))
BASE = f"http://127.0.0.1:{PORT}"
VOICES_DIR = os.environ.get("IRODORI_VOICES_DIR", "voices")

_server_proc = None


def start_server() -> None:
    global _server_proc
    if _server_proc is not None:
        return
    env = dict(os.environ)
    env.setdefault("IRODORI_HF_CHECKPOINT", "Aratako/Irodori-TTS-v4.1-Small")
    env.setdefault("IRODORI_PRELOAD", "true")
    env.setdefault("IRODORI_SYNTHESIS_WAIT_TIMEOUT", "600")
    _server_proc = subprocess.Popen(
        [sys.executable, "-m", "irodori_openai_tts", "--host", "127.0.0.1", "--port", str(PORT)],
        env=env,
    )
    deadline = time.time() + 600
    while time.time() < deadline:
        try:
            r = requests.get(f"{BASE}/health", timeout=5)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        if _server_proc.poll() is not None:
            raise RuntimeError("Irodori server exited during startup")
        time.sleep(3)
    raise RuntimeError("Irodori server did not become healthy in time")


def synthesize(job_input: dict) -> dict:
    text = (job_input.get("text") or "").strip()
    if not text:
        return {"error": "text is required"}

    payload: dict = {
        "model": "irodori-tts",
        "input": text,
        "response_format": "wav",
    }
    irodori_opts: dict = {}

    ref_b64 = job_input.get("reference_audio_base64")
    caption = (job_input.get("caption") or "").strip()

    if ref_b64:
        # Register the reference as a one-off voice file, then clone it.
        voice_id = f"req-{uuid.uuid4().hex[:12]}"
        os.makedirs(VOICES_DIR, exist_ok=True)
        ref_path = os.path.join(VOICES_DIR, f"{voice_id}.wav")
        with open(ref_path, "wb") as f:
            f.write(base64.b64decode(ref_b64))
        payload["voice"] = voice_id
        if caption:
            # Caption-controlled cloning: identity from reference, delivery from caption.
            irodori_opts["caption"] = caption
    else:
        payload["voice"] = "none"
        if caption:
            irodori_opts["caption"] = caption

    if job_input.get("seed") is not None:
        irodori_opts["seed"] = int(job_input["seed"])
    if job_input.get("num_steps") is not None:
        irodori_opts["num_steps"] = int(job_input["num_steps"])
    if irodori_opts:
        payload["irodori"] = irodori_opts

    r = requests.post(f"{BASE}/v1/audio/speech", json=payload, timeout=1200)
    if r.status_code != 200:
        return {"error": f"irodori server returned {r.status_code}: {r.text[:500]}"}

    if ref_b64:
        try:
            os.remove(ref_path)
        except OSError:
            pass

    return {
        "audio_base64": base64.b64encode(r.content).decode("ascii"),
        "format": "wav",
    }


def handler(job):
    start_server()
    return synthesize(job.get("input") or {})


runpod.serverless.start({"handler": handler})
