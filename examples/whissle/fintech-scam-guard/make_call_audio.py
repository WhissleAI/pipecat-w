"""Render call_script.json to call.wav (16 kHz mono, phone-band) and call_timeline.json.

The voices come from Speechmatics TTS, through a small pipecat pipeline (TTS service ->
collector), one voice per speaker from the script's ``speechmatics_voices``. Needs
SPEECHMATICS_API_KEY (environment or .env) and ffmpeg. ``--tts say`` uses the macOS
system voices instead (``voices``), offline.

Word times in the timeline are spread over each line by length, which is enough to
pace the scripted transcript.

    python make_call_audio.py [--tts speechmatics|say]
"""

import argparse
import asyncio
import json
import os
import subprocess
import tempfile
import wave
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).parent
GAP = 0.45  # seconds between lines
LEAD = 0.6  # seconds of silence before the first line
RATE = 16000


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def silence(path: Path, seconds: float):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"anullsrc=r={RATE}:cl=mono", "-t", str(seconds),
                    path], check=True)


def render_say(lines: list[dict], voices: dict, tmp: Path) -> list[Path]:
    out = []
    for i, line in enumerate(lines):
        aiff, wav = tmp / f"l{i}.aiff", tmp / f"l{i}.wav"
        rate = "185" if line["spk"] == "caller" else "175"
        subprocess.run(["say", "-v", voices[line["spk"]], "-r", rate, "-o", aiff, line["text"]], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-i", aiff, "-ar", str(RATE), "-ac", "1", wav], check=True)
        out.append(wav)
    return out


async def render_speechmatics(lines: list[dict], voices: dict, tmp: Path) -> list[Path]:
    import aiohttp

    from pipecat.frames.frames import (
        ErrorFrame,
        Frame,
        TTSAudioRawFrame,
        TTSSpeakFrame,
        TTSStoppedFrame,
    )
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from pipecat.services.speechmatics.tts import SpeechmaticsTTSService
    from pipecat.workers.runner import WorkerRunner

    class Collect(FrameProcessor):
        """Keeps the audio of the line being spoken; signals when it's done."""

        def __init__(self):
            super().__init__()
            self.pcm = bytearray()
            self.done = asyncio.Event()
            self.error: str | None = None

        async def process_frame(self, frame: Frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame):
                assert frame.sample_rate == RATE and frame.num_channels == 1, frame
                self.pcm += frame.audio
            elif isinstance(frame, TTSStoppedFrame):
                self.done.set()
            elif isinstance(frame, ErrorFrame):
                self.error = frame.error
                self.done.set()
            await self.push_frame(frame, direction)

    key = os.environ.get("SPEECHMATICS_API_KEY")
    if not key:
        raise SystemExit("SPEECHMATICS_API_KEY is not set (environment or .env); or use --tts say")
    async with aiohttp.ClientSession() as session:
        # one pipeline per voice, so each speaker keeps one voice
        for spk, voice in voices.items():
            tts = SpeechmaticsTTSService(api_key=key, aiohttp_session=session, sample_rate=RATE,
                                         settings=SpeechmaticsTTSService.Settings(voice=voice))
            collect = Collect()
            worker = PipelineWorker(Pipeline([tts, collect]), params=PipelineParams(audio_out_sample_rate=RATE),
                                    idle_timeout_secs=None)
            runner = WorkerRunner(handle_sigint=False)
            await runner.add_workers(worker)
            running = asyncio.create_task(runner.run())
            for i, line in enumerate(lines):
                if line["spk"] != spk:
                    continue
                collect.pcm.clear()
                collect.done.clear()
                await worker.queue_frame(TTSSpeakFrame(line["text"]))
                await asyncio.wait_for(collect.done.wait(), 60)
                if collect.error or not collect.pcm:
                    raise SystemExit(f"Speechmatics TTS failed on line {i} ({voice}): {collect.error or 'no audio'}")
                wav = tmp / f"l{i}.wav"
                with wave.open(str(wav), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(RATE)
                    w.writeframes(bytes(collect.pcm))
                print(f"  {spk} ({voice}) line {i}: {len(collect.pcm) / 2 / RATE:.1f}s")
            await worker.cancel()
            await running
    return [tmp / f"l{i}.wav" for i in range(len(lines))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tts", choices=["speechmatics", "say"], default="speechmatics")
    args = p.parse_args()
    load_dotenv(HERE / ".env")
    script = json.loads((HERE / "call_script.json").read_text())
    lines = script["lines"]
    timeline, parts = [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if args.tts == "say":
            wavs = render_say(lines, script["voices"], tmp)
        else:
            wavs = asyncio.run(render_speechmatics(lines, script["speechmatics_voices"], tmp))
        gap, lead = tmp / "gap.wav", tmp / "lead.wav"
        silence(gap, GAP)
        silence(lead, LEAD)
        parts.append(lead)
        t = LEAD
        for line, wav in zip(lines, wavs):
            d = duration(wav)
            words = line["text"].split()
            weights = [len(w) + 2 for w in words]
            total, acc, wt = sum(weights), 0.0, []
            for w, k in zip(words, weights):
                t0 = t + d * acc / total
                acc += k
                wt.append({"w": w, "t0": round(t0, 3), "t1": round(t + d * acc / total, 3)})
            timeline.append({**line, "start": round(t, 3), "end": round(t + d, 3), "words": wt})
            parts += [wav, gap]
            t += d + GAP
        listing = tmp / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        raw = tmp / "raw.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "concat", "-safe", "0", "-i", listing, "-ar", str(RATE),
                        "-ac", "1", raw], check=True)
        # phone band, so it sounds like a call
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", raw, "-af", "highpass=f=280,lowpass=f=3500,volume=1.4",
                        "-ar", str(RATE), "-ac", "1", "-sample_fmt", "s16", HERE / "static" / "call.wav"], check=True)
    (HERE / "call_timeline.json").write_text(json.dumps({"duration": round(t, 3), "lines": timeline,
                                                          "transfer": script["transfer"]}, indent=1))
    print(f"call.wav {t:.1f}s, {len(timeline)} lines ({args.tts})")


if __name__ == "__main__":
    main()
