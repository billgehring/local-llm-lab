#!/usr/bin/env python3
"""
chat.py: a small terminal chat client for llama-server (OpenAI-compatible API).

  python3 ./chat.py                     # chat with the server on 127.0.0.1:8080
  python3 ./chat.py --temp 0.3 --system "Be concise."
  python3 ./chat.py --system-file persona.txt      # a longer system prompt, kept in a text file
  python3 ./chat.py --once "What is NVLink?"
  python3 ./chat.py --resume janey      # continue chat-janey.json (or start it), saved as you go
  python3 ./chat.py --resume            # continue the most recently used saved chat

Works with any OpenAI-compatible server; pick it with --url (and --model):
  llama-server   --url http://127.0.0.1:8080        (default)
  Ollama         --url http://127.0.0.1:11434 --model qwen4:latest
  LM Studio      --url http://127.0.0.1:1234
  vLLM / SGLang  --url http://127.0.0.1:8000
  Unsloth Studio is a separate app; use its own chat (or "unsloth chat").
The detailed speed stats (prompt tok/s, draft acceptance) come from
llama-server. Other servers get an estimate from token counts and timing.

Inside the chat, lines starting with / are commands (type /help).
Sampling settings change instantly, with no model reload.
After each reply it prints speed: prompt tok/s, generation tok/s, and the
speculative-decoding acceptance rate (when speculative decoding is on).
"""
import argparse, glob, json, os, sys, time
import urllib.request, urllib.error   # standard library only, so it runs on any Python 3.8+

try:
    import readline  # noqa: F401  (arrow keys and history in input())
    HAVE_READLINE = True
except ImportError:
    HAVE_READLINE = False

DIM, BOLD, CYAN, YEL, RST = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[0m"

HELP = f"""{BOLD}Commands{RST}
  /temp 0.7        temperature (randomness). 0 = deterministic, 1 = model default, >1 = wild
  /top_p 0.95      nucleus sampling: keep the smallest token set whose probability adds up to p
  /top_k 20        keep only the k most likely tokens (0 = off)
  /min_p 0.05      drop tokens below min_p x (probability of the top token)
  /rep 1.1         repeat penalty (1.0 = off)
  /presence 0.5    presence penalty (encourages new topics; 0 = off)
  /max 1024        max tokens per reply (-1 = unlimited)
  /seed 42         fixed seed for reproducible sampling (-1 = random)
  /think on|off    turn the model's thinking on or off (reasoning models)
  /showthink on|off  show or hide the thinking text
  /sys <text>      set the system prompt (clears the history)
  /reset           clear the conversation (a saved chat's file is left as it was)
  /retry           regenerate the last answer (e.g. after changing /temp)
  /settings        show the current settings
  /info            what the server has loaded
  /model [NAME]    list the server's models, or switch to NAME (servers that host several)
  /save [NAME]     save the conversation, and keep saving it after every reply.
                   NAME janey = chat-janey.json; no NAME = chat-<date>-<time>.json
                   (/save! NAME replaces a different chat that already has that name)
  /load NAME       continue a saved conversation (and keep saving to it)
  /chats           list the saved chats in this folder, newest first
  /quit            exit (Ctrl-D works too)
  Paste multi-line text: start with \"\"\" on its own line and end with \"\"\" on its own line.
"""


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="server base URL (no /v1)")
    ap.add_argument("--model", default=None, help="model name (default: first one the server lists)")
    ap.add_argument("--system", default=None, help="system prompt")
    ap.add_argument("--system-file", metavar="FILE", help="read the system prompt from a text file")
    ap.add_argument("--temp", type=float)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--min-p", type=float)
    ap.add_argument("--rep", type=float, help="repeat penalty")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--no-think", action="store_true", help="disable thinking")
    ap.add_argument("--hide-think", action="store_true", help="don't print the thinking text")
    ap.add_argument("--once", metavar="PROMPT", help="ask one question and exit")
    ap.add_argument("--resume", nargs="?", const="", metavar="NAME",
                    help="continue a saved chat and save it after every reply. NAME 'janey' means "
                         "chat-janey.json (started if it doesn't exist); no NAME = the most recent one")
    ap.add_argument("--api-key", default="none")
    return ap.parse_args()


def http(method, url, headers, body=None, timeout=5):
    """Open an HTTP request; returns the response (a file-like object)."""
    data = json.dumps(body).encode() if body is not None else None
    h = dict(headers, **({"Content-Type": "application/json"} if data else {}))
    return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h, method=method),
                                  timeout=timeout)


def get_json(url, headers):
    with http("GET", url, headers) as r:
        return json.load(r)


def chat_file(name):
    """The file name for a saved chat. A bare name like 'janey' becomes 'chat-janey.json': that
    pattern is in .gitignore, so a saved chat can't be committed by accident. A name with a
    folder in it, or one ending in .json, is used exactly as typed."""
    name = os.path.expanduser(name)
    if os.sep in name or name.endswith(".json"):
        return name
    return f"chat-{name}.json"


def saved_chats():
    """The saved chats in the current folder, most recently used first."""
    return sorted(glob.glob("chat-*.json"), key=os.path.getmtime, reverse=True)


class Chat:
    def __init__(self, a):
        self.url = a.url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {a.api_key}"}
        self.system = a.system
        self.model = a.model
        self.is_llama = False   # set by info(): llama-server has /props
        self.messages = []
        # None = let the server use its own defaults (the flags llama-server was started with)
        self.params = {"temperature": a.temp, "top_p": a.top_p, "top_k": a.top_k,
                       "min_p": a.min_p, "repeat_penalty": a.rep, "presence_penalty": None,
                       "max_tokens": a.max_tokens, "seed": None}
        self.think = None if not a.no_think else False   # None = model default
        self.show_think = not a.hide_think
        # The model itself remembers nothing: a "chat" is this list of messages, sent again in
        # full on every turn. So keeping a chat is just writing the list to a file. Once a chat
        # has a file (--resume, /save or /load), it is written again after every reply.
        self.file = None
        self.resume_name = a.resume      # None = --resume wasn't given; "" = given without a name
        self.reset()

    def reset(self):
        self.messages = [{"role": "system", "content": self.system}] if self.system else []

    def new_chat(self):
        """Clear the history. A chat file that already exists is let go of, not emptied: the new
        conversation has no file until you /save it, so /reset can never wipe a saved chat."""
        if self.file and os.path.isfile(self.file):
            print(f"{DIM}{self.file} is kept as it was; the new conversation isn't saved until you /save it{RST}")
            self.file = None
        self.reset()

    def save(self, fn=None):
        """Write the chat to its file. It is written under a temporary name and then renamed, so
        stopping the program in the middle of a save can't leave a half-written chat behind."""
        fn = fn or self.file
        data = {"model": self.model, "params": self.params, "messages": self.messages}
        tmp = fn + ".tmp"
        # 0o600 = readable by you only: a chat holds whatever was typed into it
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, fn)
        self.file = fn

    def autosave(self):
        if self.file:
            try:
                self.save()
            except OSError as e:
                print(f"{YEL}Couldn't save {self.file}: {e}{RST}")

    def load(self, fn, system=None):
        """Continue the chat saved in fn. `system` (from --system or --system-file) replaces the
        saved system prompt: that is how you edit a persona and keep the history."""
        with open(fn, encoding="utf-8") as f:
            data = json.load(f)
        msgs = data.get("messages") if isinstance(data, dict) else None
        if not isinstance(msgs, list) or not all(
                isinstance(m, dict) and "role" in m and "content" in m for m in msgs):
            raise ValueError("this isn't a chat saved by /save")
        saved_sys = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else None
        self.system = system if system is not None else saved_sys
        self.reset()
        self.messages += msgs[1:] if saved_sys is not None else msgs
        for k, v in (data.get("params") or {}).items():
            if k in self.params and self.params[k] is None:   # settings you gave yourself win
                self.params[k] = v
        self.file = fn
        turns = sum(m["role"] == "user" for m in self.messages)
        print(f"{CYAN}resumed:{RST} {fn}  ({turns} turns; saved after every reply)")
        if system is not None and saved_sys is not None and system != saved_sys:
            print(f"{DIM}(its system prompt was replaced by the one you gave on the command line){RST}")
        was = data.get("model")
        if was and self.model and was != self.model:
            print(f"{DIM}(saved while talking to {was}; now {self.model}){RST}")
        self.show_tail()

    def show_tail(self, n=2, limit=700):
        """Print the end of the conversation, so you can see where you left off."""
        for m in [m for m in self.messages if m["role"] != "system"][-n:]:
            who = f"{BOLD}{CYAN}you>{RST}" if m["role"] == "user" else f"{BOLD}model>{RST}"
            text = m["content"] if isinstance(m["content"], str) else "[not text]"
            if len(text) > limit:
                text = "... " + text[-limit:]
            print(f"{who} {text}")

    def start_resume(self):
        """--resume [NAME]: continue chat NAME, or with no NAME the most recently used chat.
        A NAME that doesn't exist yet starts a new chat that is saved under that name."""
        if self.resume_name:
            fn = chat_file(self.resume_name)
        else:
            found = saved_chats()
            fn = found[0] if found else chat_file(time.strftime("%Y%m%d-%H%M%S"))
        if os.path.isfile(fn):
            try:
                self.load(fn, self.system)
            except (OSError, ValueError) as e:
                sys.exit(f"Can't resume {fn}: {e}")
        else:
            self.file = fn
            print(f"{CYAN}new chat:{RST} {fn}  (saved after every reply)")

    def chats(self):
        found = saved_chats()
        if not found:
            print("no saved chats (chat-*.json) in this folder")
        for fn in found:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(fn)))
            print(("* " if fn == self.file else "  ") + f"{when}  {fn}")

    def info(self):
        try:
            m = get_json(f"{self.url}/v1/models", self.headers)
        except Exception as e:
            print(f"{YEL}Can't reach the server at {self.url}: {e}{RST}")
            print("Start it first:  llm.sh serve")
            return False
        names = [d["id"] for d in m.get("data", [])]
        if not self.model:
            if not names:
                print(f"{YEL}The server lists no models; pass --model NAME{RST}"); return False
            self.model = names[0]
        print(f"{CYAN}model:{RST} {self.model}")
        if len(names) > 1:
            print(f"{DIM}(server offers {len(names)} models; choose one with --model or /model NAME){RST}")
        try:  # llama-server only: context size and default sampling
            p = get_json(f"{self.url}/props", self.headers)
            gs = p["default_generation_settings"]
            self.is_llama = True
            print(f"{CYAN}context per slot:{RST} {gs.get('n_ctx')}   {CYAN}slots:{RST} {p.get('total_slots')}")
            sd = gs.get("params", {})
            keys = ["temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty"]
            print(f"{CYAN}server default sampling:{RST} " + ", ".join(f"{k}={sd.get(k)}" for k in keys if k in sd))
        except Exception:
            pass
        return True

    def models(self):
        m = get_json(f"{self.url}/v1/models", self.headers)
        for d in m.get("data", []):
            print(("* " if d["id"] == self.model else "  ") + d["id"])

    def settings(self):
        shown = {k: v for k, v in self.params.items() if v is not None}
        print(f"{CYAN}overrides:{RST} {shown or '(none, using server defaults)'}")
        print(f"{CYAN}thinking:{RST} {'model default' if self.think is None else self.think}"
              f"   {CYAN}show thinking:{RST} {self.show_think}")
        print(f"{CYAN}system:{RST} {self.system!r}   {CYAN}turns:{RST} {sum(m['role']=='user' for m in self.messages)}")

    def send(self):
        body = {"model": self.model, "messages": self.messages, "stream": True,
                "stream_options": {"include_usage": True}}
        body.update({k: v for k, v in self.params.items() if v is not None})
        if self.think is not None:
            # Works for Qwen-style templates; llama-server also maps it for other reasoning templates.
            body["chat_template_kwargs"] = {"enable_thinking": self.think}
            if not self.think and not self.is_llama:
                body["reasoning_effort"] = "none"   # what Ollama understands as "thinking off"
        t0 = time.time(); first = None; content = []; in_think = False; timings = None; usage = None; n_chunks = 0
        try:
            with http("POST", f"{self.url}/v1/chat/completions", self.headers, body, timeout=3600) as r:
                for raw in r:                      # one server-sent-event line at a time
                    line = raw.decode("utf-8").strip()   # always UTF-8 (accents, dashes, emoji)
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    ch = json.loads(data)
                    timings = ch.get("timings", timings)
                    usage = ch.get("usage") or usage
                    if not ch.get("choices"):
                        continue
                    d = ch["choices"][0].get("delta", {})
                    # llama-server/vLLM call it reasoning_content; Ollama and others use "reasoning"
                    rc = d.get("reasoning_content") or d.get("reasoning")
                    c = d.get("content")
                    if rc or c:
                        n_chunks += 1
                    if rc:
                        first = first or time.time()
                        if self.show_think:
                            if not in_think:
                                print(f"{DIM}[thinking] ", end=""); in_think = True
                            print(f"{DIM}{rc}", end="", flush=True)
                    if c:
                        first = first or time.time()
                        if in_think:
                            print(f"{RST}\n"); in_think = False
                        print(c, end="", flush=True); content.append(c)
        except KeyboardInterrupt:
            print(f"{RST}\n{YEL}[interrupted]{RST}")
        except urllib.error.HTTPError as e:
            print(f"{YEL}HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}{RST}"); return None
        except (urllib.error.URLError, ConnectionError) as e:
            print(f"{YEL}Connection failed ({e}). Is the server running? (llm.sh status){RST}"); return None
        print(RST)
        self.stats(t0, first, timings, usage, n_chunks)
        return "".join(content)

    def stats(self, t0, first, t, usage=None, n_chunks=0):
        wall = time.time() - t0
        ttft = (first - t0) if first else float("nan")
        if t:
            s = (f"prompt {t.get('prompt_n', 0)} tok @ {t.get('prompt_per_second', 0):.0f} tok/s | "
                 f"gen {t.get('predicted_n', 0)} tok @ {t.get('predicted_per_second', 0):.1f} tok/s | "
                 f"first token {ttft:.2f}s | total {wall:.1f}s")
            if t.get("draft_n"):
                s += f" | draft accepted {t.get('draft_n_accepted', 0)}/{t['draft_n']} " \
                     f"({100 * t.get('draft_n_accepted', 0) / t['draft_n']:.0f}%)"
            if t.get("cache_n"):
                s += f" | {t['cache_n']} prompt tok reused from cache"
        else:  # other servers: estimate from token counts (or streamed chunks, about 1 token each)
            n = (usage or {}).get("completion_tokens") or n_chunks
            gen_time = wall - ttft if first else wall
            src = "" if usage else " (est.)"
            s = (f"gen {n} tok @ {n / gen_time if gen_time > 0 else 0:.1f} tok/s{src} | "
                 f"first token {ttft:.2f}s | total {wall:.1f}s")
        print(f"{DIM}── {s}{RST}\n")

    def command(self, line):
        cmd, _, arg = line[1:].partition(" ")
        arg = arg.strip()
        num = {"temp": ("temperature", float), "top_p": ("top_p", float), "top_k": ("top_k", int),
               "min_p": ("min_p", float), "rep": ("repeat_penalty", float),
               "presence": ("presence_penalty", float), "max": ("max_tokens", int), "seed": ("seed", int)}
        if cmd in num:
            key, typ = num[cmd]
            self.params[key] = typ(arg) if arg else None
            print(f"{key} = {self.params[key] if arg else '(server default)'}")
        elif cmd == "think":
            self.think = {"on": True, "off": False}.get(arg)
            print(f"thinking: {'model default' if self.think is None else arg}")
        elif cmd == "showthink":
            self.show_think = arg != "off"
        elif cmd == "sys":
            self.system = arg or None; self.new_chat(); print("system prompt set; history cleared")
        elif cmd == "reset":
            self.new_chat(); print("conversation cleared")
        elif cmd == "retry":
            if self.messages and self.messages[-1]["role"] == "assistant":
                self.messages.pop()
                reply = self.send()
                if reply is not None:
                    self.messages.append({"role": "assistant", "content": reply})
                    self.autosave()
        elif cmd == "settings":
            self.settings()
        elif cmd == "info":
            self.info()
        elif cmd == "model":
            if arg:
                self.model = arg; print(f"model = {arg}")
            else:
                self.models()
        elif cmd in ("save", "save!"):
            # No name: the chat's own file if it has one, else a new one named by date and time.
            fn = chat_file(arg) if arg else (self.file or chat_file(time.strftime("%Y%m%d-%H%M%S")))
            if os.path.exists(fn) and fn != self.file and cmd == "save":
                print(f"{YEL}{fn} already holds another chat.{RST} /load {arg} continues it; "
                      f"/save! {arg} replaces it with this one.")
                return
            try:
                self.save(fn); print(f"saved {fn}  (and again after every reply from now on)")
            except OSError as e:
                print(f"{YEL}Couldn't save {fn}: {e}{RST}")
        elif cmd == "load":
            if not arg:
                print("usage: /load NAME    Saved chats here:"); self.chats(); return
            if not os.path.isfile(chat_file(arg)):
                print(f"There is no {chat_file(arg)} in this folder. /chats lists the saved chats."); return
            try:
                self.load(chat_file(arg))
            except (OSError, ValueError) as e:
                print(f"{YEL}Can't load {chat_file(arg)}: {e}{RST}")
        elif cmd == "chats":
            self.chats()
        elif cmd in ("quit", "exit", "q"):
            sys.exit(0)
        else:
            print(HELP)

    def read_input(self):
        # readline has to know how wide the prompt is on screen to wrap a long line correctly.
        # Colour codes take up no space, but readline counts them as characters unless they sit
        # between \001 and \002 ("ignore from here" / "to here"). Without the markers it wraps at
        # the wrong column and a long line overwrites itself instead of moving to the next row.
        if HAVE_READLINE:
            prompt = f"\001{BOLD}{CYAN}\002you> \001{RST}\002"
        else:
            prompt = f"{BOLD}{CYAN}you> {RST}"
        line = input(prompt)
        if line.strip() == '"""':
            buf = []
            while True:
                l = input()
                if l.strip() == '"""':
                    break
                buf.append(l)
            return "\n".join(buf)
        return line

    def loop(self):
        if not self.info():
            return
        if self.resume_name is not None:
            self.start_resume()
        print(f"{DIM}Type /help for commands. Ctrl-C stops a reply, Ctrl-D quits.{RST}\n")
        while True:
            try:
                line = self.read_input()
            except (EOFError, KeyboardInterrupt):
                print(); return
            if not line.strip():
                continue
            if line.startswith("/"):
                self.command(line); continue
            self.messages.append({"role": "user", "content": line})
            print(f"{BOLD}model>{RST} ", end="")
            reply = self.send()
            if reply is None:
                self.messages.pop()
            else:
                self.messages.append({"role": "assistant", "content": reply})
                self.autosave()


def read_system_file(name):
    """The system prompt from a text file. A bare name is looked for in the current folder
    first, then next to this script (so 'janey.txt' works from anywhere)."""
    for path in (name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name)):
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return f.read().strip()
    sys.exit(f"Can't find the system prompt file '{name}'. Create it (plain text), or check the name.")


if __name__ == "__main__":
    a = parse()
    if a.system_file:
        a.system = read_system_file(a.system_file)
    c = Chat(a)
    if a.once:
        if not c.info():
            sys.exit(1)
        c.messages.append({"role": "user", "content": a.once})
        c.send()
    else:
        c.loop()
