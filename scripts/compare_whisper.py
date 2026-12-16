import time

from the_translator.transcribe import load_model, transcribe

test_path = "audio/test.m4a"

small_model = load_model(model_size="base.en")
start = time.perf_counter()
output = transcribe(small_model, test_path)
elapsed = time.perf_counter() - start

print(f"transcribed: {output}")
print(f"transcribed in {elapsed * 1000:.0f} ms")
