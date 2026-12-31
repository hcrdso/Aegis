import math
import random
import struct
import wave
from pathlib import Path


rate = 44100


def render(events, duration, seed):
    samples = [0.0] * int(rate * duration)
    randomizer = random.Random(seed)
    for offset, pitch, gain in events:
        start = int(rate * offset)
        length = min(len(samples) - start, int(rate * 0.075))
        noise = 0.0
        for index in range(length):
            t = index / rate
            previous = noise
            noise = randomizer.uniform(-1.0, 1.0)
            envelope = (1.0 - math.exp(-t / 0.00035)) * math.exp(-t / 0.016)
            body = math.sin(2.0 * math.pi * pitch * t) * 0.46
            body += math.sin(2.0 * math.pi * pitch * 1.83 * t) * 0.22
            body += math.sin(2.0 * math.pi * pitch * 3.17 * t) * 0.08
            samples[start + index] += gain * envelope * (body + (noise - previous) * 0.16)
    peak = max(abs(sample) for sample in samples) or 1.0
    scale = 0.78 / peak
    return [max(-32767, min(32767, round(sample * scale * 32767))) for sample in samples]


def write(path, events, duration, seed):
    frames = render(events, duration, seed)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(b"".join(struct.pack("<h", sample) for sample in frames))


def main():
    target = Path(__file__).resolve().parents[1] / "assets" / "sounds"
    target.mkdir(parents=True, exist_ok=True)
    write(target / "move.wav", [(0.0, 185, 1.0)], 0.085, 1907)
    write(target / "capture.wav", [(0.0, 142, 1.0), (0.021, 205, 0.48)], 0.11, 2909)


if __name__ == "__main__":
    main()
