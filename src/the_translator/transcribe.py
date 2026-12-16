import numpy as np
from faster_whisper import WhisperModel


def load_model(model_size: str = "base.en") -> WhisperModel:
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    return model


def transcribe(model, audio: np.ndarray | str) -> str:
    segments, _ = model.transcribe(audio, beam_size=5)
    text = []
    for seg in segments:
        text.append(seg.text)

    return " ".join(x.strip() for x in text)
