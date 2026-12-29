#!/usr/bin/env python3
"""A small server for speech models that are Python programs.

VoxCPM2 runs in llama-server (see cmd_voice in llm.sh). Breeze TTS 2 and
Chatterbox Turbo cannot: each is a Python program with a folder of its own
under $VOICE_DIR ("llm.sh voice install <name>"). This file puts either of
them behind the same small address that llama-server gives VoxCPM2, so that
the texting app can ask any of the three in the same way:

    GET  /health   {"status": "ok", "engine": "...", "loaded": true or false,
                    "loading": is a model being loaded just now,
                    "fast": is the loaded model on its fast paths,
                    "fast_fits": is it, or could it be (Breeze only: see below)}
    POST /tts      JSON in, a WAV file out (one channel, 16 bits):
                     input            the words to say
                     seed             the starting number (same number, same clip)
                     speaker_ref_b64  a WAV clip whose voice to go on in (optional)
                     ref_text         the words said in that clip (Breeze needs them)
                     instruction      a voice to invent, or how to say it (Breeze only)
                     fast             true: on the fast paths, if a card has the room
                     stream           true: the clip is handed over WHILE it is made,
                                      as llama-server does it: a WAV heading with no
                                      length in it, then the sound as it comes
    POST /warm     {"fast": true or false}: load the model now, in the background
    POST /sleep    give the model's memory back now

Breeze has two ways to work. The usual one is its maker's plain path: about
1.9 seconds of work for a second of sound on the two RTX 8000 cards, 15 GB.
The fast paths are the maker's too ("--fast-all": the steps of the model are
recorded once and replayed): 0.9 seconds for a second of sound, so that a
sentence can be played while it is made, but 24 GB of a card and about a
minute for every load (55 to 98 s counted). So a request says whether it needs
them ("fast": the texting app's calls do, its voice notes do not), and the
model is loaded again the other way only when a call asks and a card has the
room: of two cards that have it, the fuller one, so that the other is left to
the picture server and the face. VOICE_BREEZE_FAST in llm.sh: auto (that), on,
or off.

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
import select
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

    def __init__(self, model_dir: Path, code_dir: Path, number_kind: str, fast: bool = False):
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
        # The numbers are the ones in the maker's infer.py. `fast`: every one of
        # the maker's "fast" paths, warmed up as infer.py does it (the shapes in
        # the maker's configs/fast.json). Counted here on 29 Dec 2026, eight
        # sentences of a call in an invented voice: 0.91 s of work for a second
        # of sound against 1.86 s, the first sound after 0.19 s against 0.39 s,
        # the same words (16 clips of 16), 24 GB of the card against 15 GB.
        config = FastStreamingConfig(max_new_tokens=1500, max_seq_len=2048, fast_all=True if fast else None, fast_text_encoder=False,
                                     fast_backbone_prefill=False, fast_backbone_decode=False, fast_depth_decoder=False,
                                     fast_codec=False, repetition_penalty=1.1)
        self.runtime = FastBreezeStreamingRuntime(self.model, self.audio_tokenizer, config, tokenizer=self.tokenizer)
        if self.runtime.fast_enabled:
            from dataclasses import replace
            from models.warmup_profile import load_warmup_profile
            profile = load_warmup_profile(Path(code_dir) / "configs" / "fast.json")
            self.runtime.warmup_from_profile(replace(profile, codec_chunk_frames=self.runtime.codec_chunk_frames))
        self.rate = self.runtime.sample_rate

    def say(self, text: str, seed: int, clip: str | None, ref_text: str, instruction: str):
        parts = list(self.pieces(text, seed, clip, ref_text, instruction))
        return self.numpy.concatenate(parts) if parts else self.numpy.zeros(0, dtype="float32")

    def pieces(self, text: str, seed: int, clip: str | None, ref_text: str, instruction: str):
        """The clip a piece at a time, as the model makes it. Whoever stops
        reading closes this, and the maker's code then ends the sentence."""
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
        for chunk in self.runtime.iter_audio_chunks(inputs, request_id="one", seed=seed):
            part = self.numpy.asarray(chunk.audio, dtype="float32").reshape(-1)
            if len(part):
                yield part


class Chatterbox:
    """Chatterbox Turbo (Resemble AI), MIT licence. It cannot invent a voice:
    it always needs a clip of more than five seconds, and goes on in that
    voice. It has no way to be told how to say something. Every clip it makes
    carries the maker's watermark, which cannot be heard."""

    def __init__(self, model_dir: Path, code_dir: Path, number_kind: str, fast: bool = False):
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


def as_samples(samples) -> bytes:
    """Numbers between -1 and 1 as the samples of a WAV file: 16 bits each."""
    import numpy
    return (numpy.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def as_wav(samples, rate: int) -> bytes:
    """Numbers between -1 and 1, written as a plain WAV file."""
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(int(rate))
        file.writeframes(as_samples(samples))
    return out.getvalue()


def wav_heading(rate: int) -> bytes:
    """The 44 bytes a WAV file starts with, for a clip whose length is not
    known yet (one channel, 16 bits): the two lengths say "as long as it gets"."""
    endless = 0xFFFFFFFF
    return (b"RIFF" + struct.pack("<I", endless) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, int(rate), int(rate) * 2, 2, 16)
            + b"data" + struct.pack("<I", endless))


FAILED, DONE, PIECE = 0, 1, 2       # what an answer of the worker begins with


def worker(engine: str, model_dir: Path, code_dir: Path, number_kind: str, fast: bool = False) -> None:
    """Load the model, then answer one request after another. Requests come
    in on this program's input and answers go out on its output, both as a
    length followed by that many bytes. (A pipe between two programs, not a
    file: nothing is kept.)

    An answer is one DONE or FAILED. A clip that is asked for in pieces
    ("stream") is PIECE after PIECE first, the WAV heading and then the sound
    as it is made, and a DONE with nothing in it. Between two pieces the
    worker looks whether the listening side has written again: that means
    "stop" (whoever wanted the clip has gone), and the clip ends there."""
    answers = os.fdopen(os.dup(1), "wb")        # ours alone...
    os.dup2(2, 1)                               # ...and whatever a library prints goes to the log instead

    def answer(kind: int, data: bytes) -> None:
        answers.write(struct.pack("<BI", kind, len(data)) + data)
        answers.flush()

    def asked() -> dict | None:
        """The next request, read from the pipe itself (nothing is read ahead,
        so that `select` below can tell whether more has been written)."""
        def read(size: int) -> bytes:
            got = b""
            while len(got) < size:
                more = os.read(0, min(size - len(got), 1 << 20))
                if not more:
                    return b""
                got += more
            return got
        head = read(4)
        return json.loads(read(struct.unpack("<I", head)[0]) or b"null") if head else None

    try:
        model = {"breeze": Breeze, "chatterbox": Chatterbox}[engine](model_dir, code_dir, number_kind, fast)
    except Exception as error:                  # while loading there are no words yet: the log may say why
        import traceback
        traceback.print_exc()
        answer(FAILED, f"load-{type(error).__name__}".encode())
        return
    answer(DONE, b"loaded")
    # From here on nothing this program or its libraries print is kept.
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 1)
    os.dup2(nowhere, 2)
    while True:
        ask = asked()
        if ask is None:
            return                              # the listening side has gone
        if ask.get("stop"):
            continue                            # for a clip that had ended already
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
            wanted = (ask["text"], int(ask["seed"]), clip, ask.get("ref_text") or "", ask.get("instruction") or "")
            with torch.inference_mode():
                if ask.get("stream") and hasattr(model, "pieces"):
                    parts = model.pieces(*wanted)
                    try:
                        for n, part in enumerate(parts):
                            if not n:
                                answer(PIECE, wav_heading(model.rate))
                            answer(PIECE, as_samples(part))
                            if select.select([0], [], [], 0)[0]:    # "stop": nobody is listening to this clip any more
                                asked()
                                break
                    finally:
                        parts.close()
                    answer(DONE, b"")
                    continue
                samples = model.say(*wanted)
            if ask.get("stream"):               # a model that cannot hand over pieces: the whole clip as one
                answer(PIECE, wav_heading(model.rate))
                answer(PIECE, as_samples(samples))
                answer(DONE, b"")
            else:
                answer(DONE, as_wav(samples, model.rate))
        except ValueError as error:             # ours, raised above with a fixed word
            word = str(error)
            answer(FAILED, (word if word in ("no-ref-text", "needs-a-clip") else "ValueError").encode())
        except Exception as error:              # anything else: its kind only, never its text
            answer(FAILED, type(error).__name__.encode())
        finally:
            if clip:
                try:
                    os.unlink(clip)
                except OSError:
                    pass


# ---- the listening side: no model, no words kept ---------------------------------

BREEZE_ROOMY = 18000            # MiB a card must have free for Breeze with float32 numbers (it takes 16 GB)
BREEZE_FAST_ROOMY = 24600       # ... and for its fast paths (24.1 GB, counted on 29 Dec 2026)


def cards() -> dict[str, int]:
    """The graphics cards as nvidia-smi counts them: {number: MiB free}."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return {index.strip(): int(free) for index, free in (line.split(",") for line in out.strip().splitlines())}
    except Exception:
        return {}


def held_by(pid: int) -> int:
    """MiB of graphics memory a program holds (0 if it cannot be told)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return sum(int(used) for one, used in (line.split(",") for line in out.strip().splitlines()) if int(one) == pid)
    except Exception:
        return 0


def face_card() -> str | None:
    """The card the lab's face program ("llm.sh face") draws on, if it runs.
    It draws a talking face in step with the voice and falls behind when a
    speech model works on the same card (counted in llm.sh, cmd_face), so a
    speech model goes on another card where one has the room. Read from what
    that program was started with, as llm.sh's card_of does."""
    try:
        found = subprocess.run(["pgrep", "-f", r"face_server\.py --socket "], capture_output=True, text=True, timeout=5).stdout.split()
        for pid in found:
            try:
                for line in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
                    if line.startswith(b"CUDA_VISIBLE_DEVICES=") and line[21:]:
                        return line[21:].decode("ascii", "replace")
            except OSError:
                continue
    except Exception:
        pass
    return None


def card_with(free: dict[str, int], needs: int, rather_not: str | None, fullest: bool = False) -> str | None:
    """A card that has `needs` MiB to spare: the freest one, rather not
    `rather_not` as long as another will do. `fullest`: the one with the LEAST
    room that still does, so that the roomier card is left to whoever comes
    next (the picture server, the face). None if no card has the room."""
    fits = [(room, index) for index, room in free.items() if room >= needs]
    others = [one for one in fits if one[1] != rather_not]
    return (min if fullest else max)(others or fits)[1] if fits else None


class Keeper:
    """Starts the worker when there is work and stops it after a quiet spell."""

    def __init__(self, engine: str, model_dir: Path, code_dir: Path, number_kind: str, idle: int, fast_kind: str = "off"):
        self.engine, self.model_dir, self.code_dir, self.number_kind, self.idle = engine, model_dir, code_dir, number_kind, idle
        # Breeze's fast paths: "auto" (when a request asks and a card has the room), "on" or "off".
        self.fast_kind = fast_kind if engine == "breeze" and number_kind != "bfloat16" else "off"
        self.fast = False                       # is the worker on them
        self.loading = False                    # is the worker still loading its model
        self.card = "0"                         # the card it was given
        self.fits = (0.0, False)                # when a card was last looked at for them, and the answer
        self.fast_failed = -1e9                 # when they last did not load: not tried again for ten minutes
        self.lock = threading.Lock()            # one clip at a time
        self.process = None
        self.last = time.monotonic()
        threading.Thread(target=self._watch, daemon=True).start()

    def note(self, what: str) -> None:
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.engine}: {what}", flush=True)

    def loaded(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _read(self) -> tuple[int, bytes]:
        head = self.process.stdout.read(5)
        if len(head) < 5:
            raise RuntimeError("worker-gone")
        kind, size = struct.unpack("<BI", head)
        return kind, self.process.stdout.read(size)

    def _write(self, ask: dict) -> None:
        data = json.dumps(ask).encode()
        self.process.stdin.write(struct.pack("<I", len(data)) + data)
        self.process.stdin.flush()

    def fast_fits(self) -> bool:
        """Could Breeze be on its fast paths now? It is allowed, and a card has
        the room, counting what this model itself holds as room."""
        if self.fast_kind == "off" or time.monotonic() - self.fast_failed < 600:
            return False
        if self.fast_kind == "on" or (self.loaded() and self.fast):
            return True
        if time.monotonic() - self.fits[0] > 5:     # asking the cards takes a moment: not at every question
            free, process = cards(), self.process
            if process is not None and self.card in free:
                free[self.card] += held_by(process.pid)
            self.fits = (time.monotonic(), card_with(free, BREEZE_FAST_ROOMY, None) is not None)
        return self.fits[1]

    def _ready(self, fast: bool) -> None:
        """Have the model loaded. A request that needs the fast paths gets a
        model that is on them, if that can be: the usual one makes room first."""
        if self.loaded():
            if not fast or self.fast or not self.fast_fits():
                return
            self.stop("to load it again on its fast paths")
            self.fits = (0.0, False)
        if not self._start(fast) and fast:
            self._start(False)                  # the fast paths did not load: the usual way, as before

    def _start(self, fast: bool) -> bool:
        free, face = cards(), face_card()
        freest = max(free, key=free.get, default="0")
        card = fast and self.fast_kind != "off" and time.monotonic() - self.fast_failed >= 600 \
            and (card_with(free, BREEZE_FAST_ROOMY, face, fullest=True) or (self.fast_kind == "on" and freest))
        fast = bool(card)
        # "auto": Breeze with float32 numbers where there is room (16 GB, the fast
        # way on these cards), and with bfloat16 where there is not (8 GB, slower).
        numbers = self.number_kind
        if fast:
            numbers = "float32"
        elif self.engine == "breeze" and numbers == "auto":
            card = card_with(free, BREEZE_ROOMY, face)
            numbers = "float32" if card else "bfloat16"
        card = card or card_with(free, 0, face) or "0"      # (rather not the card the face is drawn on)
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": card,
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
               "TOKENIZERS_PARALLELISM": "false", "PYTHONWARNINGS": "ignore"}
        if fast:
            # What the fast paths compile is kept beside the model's own folder, not in /tmp
            # (which a restart empties): only the first load ever has to compile it all.
            env["TORCHINDUCTOR_CACHE_DIR"] = str(self.code_dir.parent / "compiled")
        self.note(f"loading on graphics card {card}" + (f" ({numbers} numbers{', fast paths' if fast else ''})" if self.engine == "breeze" else ""))
        started = time.monotonic()
        self.process = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--worker", self.engine, "--model", str(self.model_dir),
             "--code", str(self.code_dir), "--numbers", numbers] + (["--fast", "on"] if fast else []),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stdout, env=env)
        self.card, self.fast, self.loading = card, fast, True
        try:
            kind, word = self._read()
        except RuntimeError:
            kind, word = FAILED, b"worker-gone"
        finally:
            self.loading = False
        if kind != DONE:
            self.stop("it did not load")
            if fast:
                self.fast_failed = time.monotonic()
                self.note(f"the fast paths did not load ({word.decode('ascii', 'replace')})")
                return False
            raise RuntimeError(word.decode("ascii", "replace"))
        self.note(f"loaded in {time.monotonic() - started:.0f} s")
        return True

    def stop(self, why: str) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process, self.fast = None, False
            self.note(f"stopped ({why})")

    def say(self, ask: dict) -> tuple[bool, bytes]:
        with self.lock:
            try:
                self._ready(bool(ask.pop("fast", False)))
                self._write(ask)
                kind, data = self._read()
                return kind == DONE, data
            except (RuntimeError, OSError) as error:
                self.stop("it failed")
                word = str(error) if isinstance(error, RuntimeError) else type(error).__name__
                return False, word.encode()
            finally:
                self.last = time.monotonic()

    def flow(self, ask: dict):
        """The same clip handed over while it is made: the WAV heading first,
        then the sound as it comes. Raises RuntimeError(word) if it fails. Whoever
        stops reading closes this, and the model is then told to stop as well."""
        with self.lock:
            ended = False
            try:
                self._ready(bool(ask.pop("fast", False)))
                self._write({**ask, "stream": True})
                while True:
                    kind, data = self._read()
                    if kind != PIECE:
                        ended = True
                        if kind == FAILED:
                            raise RuntimeError(data.decode("ascii", "replace"))
                        return
                    yield data
            except OSError as error:
                ended = True
                self.stop("it failed")
                raise RuntimeError(type(error).__name__) from None
            except RuntimeError as error:
                if str(error) == "worker-gone":
                    ended = True
                    self.stop("it failed")
                raise
            finally:
                try:
                    if not ended and self.loaded():     # closed in the middle: tell the model, and wait for its last word
                        self._write({"stop": True})
                        while self._read()[0] == PIECE:
                            pass
                except (RuntimeError, OSError):
                    self.stop("it failed")
                self.last = time.monotonic()

    def warm(self, fast: bool) -> None:
        """Load the model now, so that the first clip does not wait for it."""
        with self.lock:
            try:
                self._ready(fast)
            except (RuntimeError, OSError):
                self.stop("it failed")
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
                # `loaded` is true from the moment the worker is started, as it always was;
                # `fast` only once a model on its fast paths has answered that it is ready.
                self._json(200, {"status": "ok", "engine": keeper.engine, "loaded": keeper.loaded(), "loading": keeper.loading,
                                 "fast": keeper.loaded() and keeper.fast and not keeper.loading, "fast_fits": keeper.fast_fits()})
            else:
                self._json(404, {"error": "not-found"})

        def do_POST(self) -> None:
            if self.path == "/sleep":
                keeper.sleep()
                return self._json(200, {"status": "ok"})
            if self.path not in ("/tts", "/warm"):
                return self._json(404, {"error": "not-found"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 < size <= MAX_REQUEST:
                    return self._json(413, {"error": "too-large"})
                body = json.loads(self.rfile.read(size))
                if self.path == "/warm":            # answered at once: the loading goes on behind it
                    threading.Thread(target=keeper.warm, args=(body.get("fast") is True,), daemon=True).start()
                    return self._json(200, {"status": "ok"})
                ask = {"text": str(body["input"]), "seed": int(body.get("seed") or 0), "clip": body.get("speaker_ref_b64") or "",
                       "ref_text": str(body.get("ref_text") or ""), "instruction": str(body.get("instruction") or ""),
                       "fast": body.get("fast") is True}
                stream = body.get("stream") is True
            except (ValueError, KeyError, TypeError, AttributeError):
                return self._json(400, {"error": "bad-request"})
            if stream:
                return self._flow(ask)
            ok, data = keeper.say(ask)
            if ok:
                return self._send(200, "audio/wav", data)
            self._failed(data.decode("ascii", "replace"))

        def _failed(self, word: str) -> None:
            keeper.note(f"a clip failed ({word})")
            self._json(422 if word in ("no-ref-text", "needs-a-clip") else 500, {"error": word})

        def _flow(self, ask: dict) -> None:
            """A clip while it is made. Nothing is answered until its first sound
            exists, so that a clip that fails can still say so; from then on the
            answer has no length and ends when the connection is closed."""
            pieces = keeper.flow(ask)
            try:
                try:
                    first = next(pieces)
                except StopIteration:
                    return self._failed("no-sound")
                except RuntimeError as error:
                    return self._failed(str(error))
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    self.wfile.write(first)
                    for piece in pieces:
                        self.wfile.write(piece)
                        self.wfile.flush()
                except RuntimeError as error:       # it broke off in the middle: what was sent stays, the log says so
                    keeper.note(f"a clip broke off ({error})")
                except OSError:
                    pass                            # whoever asked has gone: closing `pieces` stops the model
            finally:
                pieces.close()

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Speech models that are Python programs, behind one small address.")
    parser.add_argument("engine", nargs="?", choices=ENGINES)
    parser.add_argument("--worker", choices=ENGINES, help="used by this program itself")
    parser.add_argument("--model", type=Path, required=True, help="the folder with the model's files")
    parser.add_argument("--code", type=Path, default=Path("."), help="the folder with the maker's code (Breeze)")
    parser.add_argument("--numbers", default="auto", choices=("auto", "bfloat16", "float32"),
                        help="Breeze: the kind of numbers it calculates with (see VOICE_BREEZE_NUMBERS in llm.sh)")
    parser.add_argument("--fast", default="off", choices=("auto", "on", "off"),
                        help="Breeze: its fast paths (see VOICE_BREEZE_FAST in llm.sh)")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--idle", type=int, default=600, help="seconds without work before the model is unloaded")
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.model, args.code, args.numbers, args.fast == "on")
    if not args.engine or not args.port:
        parser.error("name a model and a port")
    keeper = Keeper(args.engine, args.model, args.code, args.numbers, args.idle, args.fast)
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
