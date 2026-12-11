from faster_whisper import WhisperModel

model = WhisperModel("base.en", device="cpu", compute_type="int8")


test_file = "../../audio/Untitled.m4a"


def transcribe(audio):
    segments, info = model.transcribe(audio, beam_size=5)
    text = []
    for seg in segments:
        text.append(seg.text)

    return " ".join(text)


print(transcribe(test_file))
