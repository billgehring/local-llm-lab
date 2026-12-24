#!/usr/bin/env python3
"""A small server for speech models that are Python programs.

VoxCPM2 runs in llama-server (see cmd_voice in llm.sh). Breeze TTS 2 and
Chatterbox Turbo cannot: each is a Python program with a folder of its own
under $VOICE_DIR ("llm.sh voice install <name>"). This file puts either of
them behind the same small address that llama-server gives VoxCPM2, so that
the texting app can ask any of the three in the same way:

    GET  /health   {"status": "ok", "engine": "...", "loaded": true or false}
    POST /tts      JSON in, a WAV file out (one channel, 16 bits):
                     input            the words to say
                     seed             the starting number (same number, same clip)
                     speaker_ref_b64  a WAV clip whose voice to go on in (optional)
                     ref_text         the words said in that clip (Breeze needs them)
                     instruction      a voice to invent, or how to say it (Breeze only)
    POST /sleep    give the model's memory back now

It is two programs in one file. The one that listens on the port is tiny and
loads no model. For the first request it starts a second copy of itself, the
worker, on the graphics card with the most free memory; the worker loads the
model and makes the clips. After VOICE_IDLE seconds without work the worker
is stopped, which gives back every byte the model held. The next request
starts a new one, on whichever card is freest by then.

Privacy, the same rules as the rest of the lab:
- It listens on 127.0.0.1 only; the address is fixed in the code below.
- The worker is told never to go online (HF_HUB_OFFLINE), and finds its files
  in the Hugging Face cache, where "voice install" put them.
- What is said is never written anywhere. The log has start, stop and the
  KIND of an error, never words. Once its model is loaded, the worker's own
  messages go nowhere at all, because a library might put words into one.

Only the standard library is used on the listening side; the worker uses what
the model's own folder has installed.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = "127.0.0.1"              # this machine only. Do not make it a setting.
MAX_REQUEST = 30_000_000        # bytes: a clip of a few minutes, as base64, and some words
ENGINES = ("breeze", "chatterbox")


# ---- the worker: holds the model ------------------------------------------------

class Breeze:
    """Breeze TTS 2 (BreezeBlue). Its weights are for research and
    non-commercial use only; the code in $VOICE_DIR/breeze/code is Apache 2.0.

    Without a clip, `instruction` describes the voice to invent. With a clip
    and its words, it goes on in that voice, and `instruction` is how to say
    it ("Speak slowly, in a whisper")."""

    rate = 24000

    def __init__(self, model_dir: Path, code_dir: Path, number_kind: str):
        sys.path.insert(0, str(code_dir))
        import numpy
        import torch
        from transformers import AutoTokenizer
        from qwen_tts import Qwen3TTSTokenizer
        from breeze_infer.runtime import set_all_seeds, update_generation_config_for_breeze
        from breeze_infer.templates import get_template, prepare_inputs, select_template_name
        from models.breeze import BreezeForConditionalGeneration
        from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig

        self.numpy, self.set_all_seeds = numpy, set_all_seeds
        self.get_template, self.prepare_inputs, self.select_template_name = get_template, prepare_inputs, select_template_name
        # The maker's own loader asks for "bfloat16" numbers, which only newer
        # cards calculate with directly. VOICE_BREEZE_NUMBERS in llm.sh says
        # which kind this machine uses and what was measured; the lines are
        # otherwise the maker's. ("float16" was tried too: the clip fails.)
        kind = {"bfloat16": torch.bfloat16, "float32": torch.float32}[number_kind]
        torch.cuda.set_device("cuda:0")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, fix_mistral_regex=False)
        self.model = BreezeForConditionalGeneration.from_pretrained(model_dir, dtype=kind, attn_implementation="eager")
        if kind is not torch.bfloat16:
            self.model.to(dtype=kind)               # a part of it is made in bfloat16 whatever was asked for
        self.model.to("cuda:0").eval()
        self.audio_tokenizer = Qwen3TTSTokenizer.from_pretrained(str(model_dir / "audio_tokenizer"), device_map="cuda:0")
        update_generation_config_for_breeze(self.model)
        # The numbers are the ones in the maker's infer.py; none of the "fast"
        # paths, which need more memory and a long warm-up at every start.
        config = FastStreamingConfig(max_new_tokens=1500, max_seq_len=2048, fast_all=None, fast_text_encoder=False,
                                     fast_backbone_prefill=False, fast_backbone_decode=False, fast_depth_decoder=False,
                                     fast_codec=False, repetition_penalty=1.1)
        self.runtime = FastBreezeStreamingRuntime(self.model, self.audio_tokenizer, config, tokenizer=self.tokenizer)
        self.rate = self.runtime.sample_rate

    def say(self, text: str, seed: int, clip: str | None, ref_text: str, instruction: str):
        request = {"id": "one", "text": text, "speaker": "S0"}
        if instruction:
            request["instruction"] = instruction
        if clip:
            if not ref_text:
                raise ValueError("no-ref-text")
            request["ref_audio_path"], request["ref_text"] = clip, ref_text
        self.set_all_seeds(seed)
        # The maker's advice: guidance 4 whenever there is an instruction to follow.
        inputs = self.prepare_inputs(self.tokenizer, self.audio_tokenizer, self.model, [request],
                                     self.get_template(self.select_template_name(request)),
                                     guidance_scale=4.0 if instruction else 1.0, guidance_scale_ref=None, guidance_scale_ins=None)
        parts = [chunk.audio for chunk in self.runtime.iter_audio_chunks(inputs, request_id="one", seed=seed)]
        return self.numpy.concatenate([self.numpy.asarray(part, dtype="float32").reshape(-1) for part in parts])


class Chatterbox:
    """Chatterbox Turbo (Resemble AI), MIT licence. It cannot invent a voice:
    it always needs a clip of more than five seconds, and goes on in that
    voice. It has no way to be told how to say something. Every clip it makes
    carries the maker's watermark, which cannot be heard."""

    def __init__(self, model_dir: Path, code_dir: Path, number_kind: str):
        import torch
        from chatterbox.tts_turbo import ChatterboxTurboTTS

        self.torch = torch
        self.model = ChatterboxTurboTTS.from_local(model_dir, "cuda")
        self.rate = self.model.sr

    def say(self, text: str, seed: int, clip: str | None, ref_text: str, instruction: str):
        if not clip:
            raise ValueError("needs-a-clip")
        self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)
        return self.model.generate(text, audio_prompt_path=clip).squeeze(0).cpu().numpy()


def as_wav(samples, rate: int) -> bytes:
    """Numbers between -1 and 1, written as a plain WAV file."""
    import numpy
    whole = (numpy.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(int(rate))
        file.writeframes(whole.tobytes())
    return out.getvalue()


def worker(engine: str, model_dir: Path, code_dir: Path, number_kind: str) -> None:
    """Load the model, then answer one request after another. Requests come
    in on this program's input and answers go out on its output, both as a
    length followed by that many bytes. (A pipe between two programs, not a
    file: nothing is kept.)"""
    answers = os.fdopen(os.dup(1), "wb")        # ours alone...
    os.dup2(2, 1)                               # ...and whatever a library prints goes to the log instead
    asks = sys.stdin.buffer

    def answer(ok: bool, data: bytes) -> None:
        answers.write(struct.pack("<BI", 1 if ok else 0, len(data)) + data)
        answers.flush()

    try:
        model = {"breeze": Breeze, "chatterbox": Chatterbox}[engine](model_dir, code_dir, number_kind)
    except Exception as error:                  # while loading there are no words yet: the log may say why
        import traceback
        traceback.print_exc()
        answer(False, f"load-{type(error).__name__}".encode())
        return
    answer(True, b"loaded")
    # From here on nothing this program or its libraries print is kept.
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 1)
    os.dup2(nowhere, 2)
    while True:
        head = asks.read(4)
        if len(head) < 4:
            return                              # the listening side has gone
        ask = json.loads(asks.read(struct.unpack("<I", head)[0]))
        clip = None
        try:
            if ask.get("clip"):
                # The clip is given to the model as a file. It is written to
                # memory (/dev/shm), never to a disk, and removed at once.
                where = "/dev/shm" if os.path.isdir("/dev/shm") else None
                with tempfile.NamedTemporaryFile(suffix=".wav", dir=where, delete=False) as file:
                    file.write(base64.b64decode(ask["clip"]))
                    clip = file.name
            import torch
            with torch.inference_mode():
                samples = model.say(ask["text"], int(ask["seed"]), clip, ask.get("ref_text") or "", ask.get("instruction") or "")
            answer(True, as_wav(samples, model.rate))
        except ValueError as error:             # ours, raised above with a fixed word
            word = str(error)
            answer(False, (word if word in ("no-ref-text", "needs-a-clip") else "ValueError").encode())
        except Exception as error:              # anything else: its kind only, never its text
            answer(False, type(error).__name__.encode())
        finally:
            if clip:
                try:
                    os.unlink(clip)
                except OSError:
                    pass


# ---- the listening side: no model, no words kept ---------------------------------

BREEZE_ROOMY = 18000            # MiB a card must have free for Breeze with float32 numbers (it takes 16 GB)


def freest_card() -> tuple[str, int]:
    """The graphics card with the most free memory, as nvidia-smi counts
    them: (its number, the MiB it has free)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        cards = [(int(free), index.strip()) for index, free in (line.split(",") for line in out.strip().splitlines())]
        free, index = max(cards)
        return index, free
    except Exception:
        return "0", 0


class Keeper:
    """Starts the worker when there is work and stops it after a quiet spell."""

    def __init__(self, engine: str, model_dir: Path, code_dir: Path, number_kind: str, idle: int):
        self.engine, self.model_dir, self.code_dir, self.number_kind, self.idle = engine, model_dir, code_dir, number_kind, idle
        self.lock = threading.Lock()            # one clip at a time
        self.process = None
        self.last = time.monotonic()
        threading.Thread(target=self._watch, daemon=True).start()

    def note(self, what: str) -> None:
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.engine}: {what}", flush=True)

    def loaded(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _read(self) -> tuple[bool, bytes]:
        head = self.process.stdout.read(5)
        if len(head) < 5:
            raise RuntimeError("worker-gone")
        ok, size = struct.unpack("<BI", head)
        return bool(ok), self.process.stdout.read(size)

    def _start(self) -> None:
        card, free = freest_card()
        # "auto": Breeze with float32 numbers where there is room (16 GB, the fast
        # way on these cards), and with bfloat16 where there is not (8 GB, slower).
        numbers = self.number_kind
        if numbers == "auto":
            numbers = "float32" if free >= BREEZE_ROOMY else "bfloat16"
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": card,
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
               "TOKENIZERS_PARALLELISM": "false", "PYTHONWARNINGS": "ignore"}
        self.note(f"loading on graphics card {card}" + (f" ({numbers} numbers)" if self.engine == "breeze" else ""))
        started = time.monotonic()
        self.process = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--worker", self.engine, "--model", str(self.model_dir),
             "--code", str(self.code_dir), "--numbers", numbers],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stdout, env=env)
        ok, word = self._read()
        if not ok:
            self.stop("it did not load")
            raise RuntimeError(word.decode("ascii", "replace"))
        self.note(f"loaded in {time.monotonic() - started:.0f} s")

    def stop(self, why: str) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process = None
            self.note(f"stopped ({why})")

    def say(self, ask: dict) -> tuple[bool, bytes]:
        with self.lock:
            try:
                if not self.loaded():
                    self._start()
                data = json.dumps(ask).encode()
                self.process.stdin.write(struct.pack("<I", len(data)) + data)
                self.process.stdin.flush()
                return self._read()
            except (RuntimeError, OSError) as error:
                self.stop("it failed")
                word = str(error) if isinstance(error, RuntimeError) else type(error).__name__
                return False, word.encode()
            finally:
                self.last = time.monotonic()

    def sleep(self) -> None:
        with self.lock:
            self.stop("asked to")

    def _watch(self) -> None:
        while True:
            time.sleep(15)
            if self.loaded() and time.monotonic() - self.last > self.idle and self.lock.acquire(blocking=False):
                try:
                    self.stop(f"{self.idle} s without work")
                finally:
                    self.lock.release()


def handler_for(keeper: Keeper):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass                                # no line per request

        def _send(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, what: dict) -> None:
            self._send(status, "application/json", json.dumps(what).encode())

        def do_GET(self) -> None:
            if self.path == "/health":
                self._json(200, {"status": "ok", "engine": keeper.engine, "loaded": keeper.loaded()})
            else:
                self._json(404, {"error": "not-found"})

        def do_POST(self) -> None:
            if self.path == "/sleep":
                keeper.sleep()
                return self._json(200, {"status": "ok"})
            if self.path != "/tts":
                return self._json(404, {"error": "not-found"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 < size <= MAX_REQUEST:
                    return self._json(413, {"error": "too-large"})
                body = json.loads(self.rfile.read(size))
                ask = {"text": str(body["input"]), "seed": int(body.get("seed") or 0), "clip": body.get("speaker_ref_b64") or "",
                       "ref_text": str(body.get("ref_text") or ""), "instruction": str(body.get("instruction") or "")}
            except (ValueError, KeyError, TypeError):
                return self._json(400, {"error": "bad-request"})
            ok, data = keeper.say(ask)
            if ok:
                return self._send(200, "audio/wav", data)
            word = data.decode("ascii", "replace")
            keeper.note(f"a clip failed ({word})")
            self._json(422 if word in ("no-ref-text", "needs-a-clip") else 500, {"error": word})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Speech models that are Python programs, behind one small address.")
    parser.add_argument("engine", nargs="?", choices=ENGINES)
    parser.add_argument("--worker", choices=ENGINES, help="used by this program itself")
    parser.add_argument("--model", type=Path, required=True, help="the folder with the model's files")
    parser.add_argument("--code", type=Path, default=Path("."), help="the folder with the maker's code (Breeze)")
    parser.add_argument("--numbers", default="auto", choices=("auto", "bfloat16", "float32"),
                        help="Breeze: the kind of numbers it calculates with (see VOICE_BREEZE_NUMBERS in llm.sh)")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--idle", type=int, default=600, help="seconds without work before the model is unloaded")
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.model, args.code, args.numbers)
    if not args.engine or not args.port:
        parser.error("name a model and a port")
    keeper = Keeper(args.engine, args.model, args.code, args.numbers, args.idle)
    # "llm.sh stop voice" ends this program with a signal; treat it like Ctrl-C, so the worker goes too.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    server = ThreadingHTTPServer((HOST, args.port), handler_for(keeper))
    keeper.note(f"listening at http://{HOST}:{args.port} (the model loads with the first request)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        keeper.stop("the server is stopping")


if __name__ == "__main__":
    main()
