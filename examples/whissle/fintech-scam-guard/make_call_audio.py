"""Record the demo calls in bank_calls.json: one clip per line, 16 kHz mono, phone-band.

Lulu speaks with Deepgram Flux, as she does live (voice.py). Each call's text first goes
through the real Arc and guard, and every line of hers is recorded in the tone Arc picked for
it. The callers come from Speechmatics TTS, one voice per person.

The clips are the only thing the demo takes from here: it plays them into speech
recognition, each person on their own line (demo_call.py).

Needs ARCTAG_HOME, DEEPGRAM_API_KEY, SPEECHMATICS_API_KEY (environment or .env) and ffmpeg.

    python make_call_audio.py [ID ...]
"""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).parent
RATE = 16000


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
        raise SystemExit("SPEECHMATICS_API_KEY is not set (environment or .env)")
    async with aiohttp.ClientSession() as session:
        # one pipeline per voice, so each speaker keeps one voice
        for spk, voice in voices.items():
            tts = SpeechmaticsTTSService(
                api_key=key,
                aiohttp_session=session,
                sample_rate=RATE,
                settings=SpeechmaticsTTSService.Settings(voice=voice),
            )
            collect = Collect()
            worker = PipelineWorker(
                Pipeline([tts, collect]),
                params=PipelineParams(audio_out_sample_rate=RATE),
                idle_timeout_secs=None,
            )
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
                    raise SystemExit(
                        f"Speechmatics TTS failed on line {i} ({voice}): {collect.error or 'no audio'}"
                    )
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


async def render_lulu(
    lines: list[dict], voice: str, tones: list[str], tmp: Path
) -> dict[int, Path]:
    """Lulu's lines by index, each sentence in its tone, as the live call asks for them."""
    import re

    import aiohttp
    from voice import CLEAR, GENTLE, NORMAL, speed_for

    key = os.environ.get("DEEPGRAM_API_KEY")
    if not key:
        raise SystemExit("DEEPGRAM_API_KEY is not set (environment or .env)")
    by_name, out = {t.name: t for t in (NORMAL, CLEAR, GENTLE)}, {}
    async with aiohttp.ClientSession(headers={"Authorization": f"Token {key}"}) as session:
        for (i, line), name in zip(
            [x for x in enumerate(lines) if x[1]["spk"] == "lulu"], tones, strict=True
        ):
            tone, pcm = by_name[name], b""
            for sentence in re.split(r"(?<=[.?!]) ", line["text"]):
                params = {
                    "model": voice,
                    "encoding": "linear16",
                    "sample_rate": str(RATE),
                    "container": "none",
                    "speed": str(speed_for(tone, sentence)),
                    "expressivity": str(tone.expressivity),
                }
                async with session.post(
                    "https://api.deepgram.com/v2/speak", params=params, json={"text": sentence}
                ) as r:
                    if r.status != 200:
                        raise SystemExit(
                            f"Deepgram TTS failed on line {i}: {r.status} {(await r.text())[:200]}"
                        )
                    pcm += await r.read()
            out[i] = tmp / f"lulu{i}.wav"
            with wave.open(str(out[i]), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(pcm)
            print(f"  lulu ({voice}, {name}) line {i}: {len(pcm) / 2 / RATE:.1f}s")
    return out


def level(path: Path, out: Path, target: float = -20.0) -> Path:
    """The line at one loudness, so two voices from two services sit together."""
    log = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", path, "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    mean, peak = (float(log.split(f"{k}_volume: ")[1].split(" ")[0]) for k in ("mean", "max"))
    gain = min(target - mean, -1.0 - peak)  # never into clipping
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-af", f"volume={gain:.2f}dB", out], check=True
    )
    return out


def phone(path: Path, out: Path) -> float:
    """The line as a phone carries it; its length in seconds."""
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            path,
            "-af",
            "highpass=f=280,lowpass=f=3500,volume=1.4",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-b:a",
            "48k",
            out,
        ],
        check=True,
    )
    with wave.open(str(path)) as w:
        return round(w.getnframes() / w.getframerate(), 2)


def record(only: list[str]):
    """bank_calls.json -> static/calls/<id>/<nn>-<who>.mp3 and bank_calls_timeline.json."""
    from demo_call import rehearse

    home = Path(os.environ.get("ARCTAG_HOME", HERE / "arc-tagger-c"))
    script = json.loads((HERE / "bank_calls.json").read_text())
    path = HERE / "bank_calls_timeline.json"
    clips = json.loads(path.read_text()) if path.exists() else {}
    for call in script["calls"]:
        if only and call["id"] not in only:
            continue
        caller, lines = script["voices"][call["caller"]], call["lines"]
        _, sent = asyncio.run(rehearse(call, home))
        tones = [m["tone"] for m in sent if m["type"] == "voice_tone"]
        folder = HERE / "static" / "calls" / call["id"]
        shutil.rmtree(folder, ignore_errors=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            wavs = asyncio.run(render_speechmatics(lines, {"user": caller["voice"]}, tmp))
            lulu = asyncio.run(render_lulu(lines, script["voices"]["lulu"]["voice"], tones, tmp))
            clips[call["id"]], spoken = [], iter(tones)
            for i, line in enumerate(lines):
                pitch = caller.get("pitch")
                if line["spk"] == "lulu":
                    wavs[i] = lulu[i]
                elif pitch:  # a second person from one voice: lower, at the same speed
                    wavs[i] = tmp / f"p{i}.wav"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-i",
                            tmp / f"l{i}.wav",
                            "-af",
                            f"asetrate={int(RATE * pitch)},aresample={RATE},atempo={1 / pitch:.4f}",
                            wavs[i],
                        ],
                        check=True,
                    )
                src = f"{call['id']}/{i:02d}-{line['spk']}.mp3"
                seconds = phone(level(wavs[i], tmp / f"v{i}.wav"), folder.parent / src)
                clips[call["id"]].append(
                    {
                        "src": src,
                        "seconds": seconds,
                        "recorded": line["text"],
                        **({"tone": next(spoken)} if line["spk"] == "lulu" else {}),
                    }
                )
        print(
            f"{call['id']}: {sum(c['seconds'] for c in clips[call['id']]):.1f}s of speech, {len(lines)} lines"
        )
    path.write_text(
        json.dumps({c["id"]: clips[c["id"]] for c in script["calls"] if c["id"] in clips}, indent=1)
        + "\n"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ids", nargs="*", metavar="ID", help="these calls only (default: all)")
    load_dotenv(HERE / ".env")
    record(p.parse_args().ids)


if __name__ == "__main__":
    main()
