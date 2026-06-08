import os
import io
import base64
from sarvamai import SarvamAI

def transcribe_audio_bytes(audio_bytes: bytes) -> str:
    """Converts voice inputs given into structured text using Sarvam's Saaras v3 model."""
    client = SarvamAI(api_subscription_key=os.environ.get("SARVAM_API_KEY"))

    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = "input.wav"

    response = client.speech_to_text.transcribe(
        file = audio_file,
        model = "saaras:v3",
        mode = "transcribe"
    )
    return response.transcript

def text_to_speech_bytes(text_output: str) -> io.BytesIO:
    """Converts response text strings into spoken audio streams using Sarvam's BulBul v3 model"""
    client = SarvamAI(api_subscription_key=os.environ.get("SARVAM_API_KEY"))

    response = client.text_to_speech.generate(
        text = text_output,
        model = "bulbul:v3",
        speaker = "shubh"
    )

    audio_base64 = response.audios[0]
    audio_bytes = base64.b64decode(audio_base64)

    fp = io.BytesIO(audio_bytes)
    fp.seek(0)

    return fp
