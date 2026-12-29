#!/usr/bin/env python3
"""A small server for the model that draws a talking face.

SoulX-FlashHead Lite (Soul AI Lab) takes ONE picture of a face that looks at
the camera, and the sound of speech, and draws that face speaking: 512 by 512,
25 pictures a second, 24 at a time ("a piece", 0.96 seconds), each piece from
where the one before ended. On one of the workstation's cards it draws a piece
in about half a second, so a face can be shown while she speaks (the count:
the texting app's server/findings.toml, "Video"). The texting app asks for it
on a call with a face; nobody types into it.

    GET  /health   {"status": "ok", "ready": true or false, "failed": "" or the kind of the error}
    POST /start    a picture file (PNG, JPEG or WebP) in: this is the face from now on.
                   JSON out: how many pictures a piece has, how many a second, their size.
    POST /piece    sound in (?rate=N; plain samples, 16 bits, one channel: at most one
                   piece long, a shorter one is filled up with quiet), 24 JPEG pictures
                   out, each after 4 bytes that give its length. ?fresh=1 starts again
                   from the picture itself, with nothing of earlier sound remembered.

How this program is shut in ("llm.sh face" does it; see face_box there):
- It runs the model maker's code, which nobody here has read line by line. So
  it is started inside a box that shows it the system's programs (read-only),
  the graphics cards and its OWN folder, and nothing else of this machine: no
  home folder, no chats, no keys, no other disk.
- It has NO NETWORK AT ALL, not even this machine's own addresses. It is asked
  through a socket file in its folder (run/face.sock), which only this user can
  open. That is why there is no port, and no 127.0.0.1 to get wrong.
- Nothing it is given or makes is written anywhere: the picture, the sound and
  the frames exist in memory only. The log (outside the box) has start, ready,
  stop and the KIND of an error.

After --idle seconds without work it ends by itself, which gives back all of a
card's memory it held (about 6 GB). The next call starts it again.

Only this file is the lab's. Everything it imports below `load` comes from the
folder's own Python and from the maker's code in <folder>/code.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import socketserver
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlsplit

MAX_PICTURE = 20_000_000        # bytes of the picture file
MAX_SOUND = 400_000             # bytes of one piece of sound (0.96 s at 48000 a second is 92,160)
SEED = 42                       # the maker's own starting number


class Face:
    """The model, and the one thread that may touch it. Everything else asks through `ask`."""

    def __init__(self, args):
        self.args, self.jobs = args, queue.Queue()
        self.ready, self.failed, self.last = False, "", time.monotonic()
        self.about = {}
        threading.Thread(target=self.run, daemon=True).start()

    # -- called from the threads that answer requests --
    def ask(self, what: str, *more):
        """Have the model's thread do something and wait for it: its result, or the error it raised."""
        done = queue.Queue(1)
        self.jobs.put((what, more, done))
        ok, result = done.get()
        if not ok:
            raise result
        return result

    # -- the model's own thread --
    def run(self) -> None:
        try:
            began = time.monotonic()
            self.load()
            self.ready = True
            print(f"face: ready after {time.monotonic() - began:.0f} s", flush=True)
        except BaseException as error:          # its kind only
            self.failed = type(error).__name__
            print(f"face: could not start ({self.failed})", flush=True)
            return
        while True:
            what, more, done = self.jobs.get()
            try:
                done.put((True, getattr(self, "do_" + what)(*more)))
            except Exception as error:
                done.put((False, error))
            self.last = time.monotonic()

    def load(self) -> None:
        os.chdir(self.args.code)                # the maker's code reads its settings from a path beside itself
        sys.path.insert(0, self.args.code)
        import cv2
        import numpy
        import soxr
        import torch
        from PIL import Image
        from flash_head import inference
        import flash_head.src.pipeline.flash_head_pipeline as theirs
        self.cv2, self.numpy, self.soxr, self.torch, self.Image, self.inference, self.theirs = cv2, numpy, soxr, torch, Image, inference, theirs
        self.pipeline = inference.get_pipeline(world_size=1, ckpt_dir=self.args.model, wav2vec_dir=self.args.listener, model_type="lite")
        p = inference.get_infer_params()
        self.rate, self.fps = int(p["sample_rate"]), int(p["tgt_fps"])
        self.frame_num, self.carried = int(p["frame_num"]), int(p["motion_frames_num"])
        self.frames = self.frame_num - self.carried                     # new pictures in a piece: 24
        self.samples = self.frames * self.rate // self.fps              # their sound: 15360 samples
        self.kept = int(p["cached_audio_duration"]) * self.rate         # how much earlier sound the model looks back on
        self.end = int(p["cached_audio_duration"]) * self.fps
        self.about = {"frames": self.frames, "fps": self.fps, "seconds": self.frames / self.fps,
                      "width": int(p["width"]), "height": int(p["height"])}
        # Once with a plain grey picture and quiet: the first piece of a start compiles the model
        # (a minute and a half the first time ever, a quarter of a minute after), and a call should not wait for that.
        self.do_start(None)
        for _ in range(2):
            self.do_piece(b"", self.rate, False)
        self.has_face = False           # no face has been given yet: the grey one was only to warm up

    def do_start(self, picture: bytes | None):
        """This picture is the face from now on (None: a grey one, to warm up)."""
        image = self.Image.new("RGB", (512, 512), (128, 128, 128)) if picture is None \
            else self.Image.open(io.BytesIO(picture)).convert("RGB")
        if min(image.size) < 128:
            raise ValueError("too small")
        # The maker's code takes a path to a file. Nothing is written for it: it is handed the picture itself.
        self.theirs.get_cond_image_dict = lambda path, crop: {"her": image}
        self.inference.get_base_data(self.pipeline, cond_image_path_or_dir="her", base_seed=SEED, use_face_crop=False)
        self.heard = [0.0] * self.kept
        self.has_face = picture is not None
        return self.about

    def do_piece(self, sound: bytes, rate: int, fresh: bool) -> list[bytes]:
        """The next 24 pictures, for this sound (shorter: filled up with quiet)."""
        numpy, torch = self.numpy, self.torch
        if fresh:
            self.pipeline.reset_person_name()           # back to the picture itself
            self.heard = [0.0] * self.kept
        wave = numpy.frombuffer(sound[:len(sound) - len(sound) % 2], dtype="<i2").astype(numpy.float32) / 32768.0
        if rate != self.rate and len(wave):
            wave = self.soxr.resample(wave, rate, self.rate)
        wave = numpy.concatenate([wave[:self.samples], numpy.zeros(max(0, self.samples - len(wave)), dtype=numpy.float32)])
        self.heard = (self.heard + wave.tolist())[-self.kept:]
        with torch.no_grad():
            listened = self.inference.get_audio_embedding(self.pipeline, numpy.array(self.heard), self.end - self.frame_num, self.end)
            video = self.inference.run_pipeline(self.pipeline, listened)[self.carried:]
            video = video.round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        out = []
        for frame in video:
            ok, data = self.cv2.imencode(".jpg", frame[:, :, ::-1], [self.cv2.IMWRITE_JPEG_QUALITY, self.args.quality])
            if not ok:
                raise ValueError("no picture")
            out.append(data.tobytes())
        return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    face: Face = None

    def log_message(self, *args):       # nothing about a request is written down
        pass

    def reply(self, code: int, body: bytes, kind: str = "application/json", more: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (more or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def say(self, code: int, **what) -> None:
        self.reply(code, json.dumps(what).encode())

    def do_GET(self):
        if urlsplit(self.path).path == "/health":
            self.say(200, status="ok", ready=self.face.ready, failed=self.face.failed, face=bool(getattr(self.face, "has_face", False)))
        else:
            self.say(404, error="not-found")

    def do_POST(self):
        url = urlsplit(self.path)
        asked = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > (MAX_PICTURE if url.path == "/start" else MAX_SOUND):
            self.close_connection = True
            return self.say(413, error="too-long")
        body = self.rfile.read(length)
        if not self.face.ready:
            return self.say(503, error=self.face.failed or "loading")
        began = time.monotonic()
        try:
            if url.path == "/start":
                return self.say(200, **self.face.ask("start", body))
            if url.path == "/piece":
                rate = int(asked.get("rate", "16000"))
                if not 8000 <= rate <= 48000:
                    return self.say(422, error="bad-rate")
                if not self.face.has_face:
                    return self.say(409, error="no-face")
                frames = self.face.ask("piece", body, rate, asked.get("fresh") == "1")
                return self.reply(200, b"".join(struct.pack(">I", len(f)) + f for f in frames), "application/octet-stream",
                                  {"X-Frames": str(len(frames)), "X-Work": f"{time.monotonic() - began:.3f}"})
            self.say(404, error="not-found")
        except Exception as error:      # its kind only: never what was in the picture or the sound
            print(f"face: {url.path} failed ({type(error).__name__})", flush=True)
            self.say(500, error=type(error).__name__)


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="The talking-face model behind a socket file (see the first lines of this file).")
    parser.add_argument("--socket", required=True, help="the socket file to listen on")
    parser.add_argument("--code", required=True, help="the folder with the maker's code")
    parser.add_argument("--model", required=True, help="the folder with the model's files")
    parser.add_argument("--listener", required=True, help="the folder with the part that reads the sound (wav2vec2)")
    parser.add_argument("--idle", type=int, default=600, help="seconds without work after which it ends")
    parser.add_argument("--quality", type=int, default=82, help="of the JPEG pictures, 1 to 100")
    args = parser.parse_args()
    try:
        os.unlink(args.socket)                  # left over from a run that was killed
    except FileNotFoundError:
        pass
    os.umask(0o077)                             # the socket file is this user's alone
    server = Server(args.socket, Handler)
    Handler.face = face = Face(args)
    print("face: started, loading the model", flush=True)

    def watch() -> None:
        while True:
            time.sleep(5)
            if face.failed or (face.ready and face.jobs.empty() and time.monotonic() - face.last > args.idle):
                print("face: could not start, ending" if face.failed else "face: idle, ending", flush=True)
                try:
                    os.unlink(args.socket)
                finally:
                    os._exit(1 if face.failed else 0)
    threading.Thread(target=watch, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        try:
            os.unlink(args.socket)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
