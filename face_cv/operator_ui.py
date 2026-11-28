"""Display-only operator UI for the face worker.

The worker remains the brain. This module only shows what already happened:
video, phase, last visitor event, POST result, and cooldown timers.
It does not decide visits, match faces, or post events.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np

DEFAULT_UI_PORT = 8765


@dataclass
class OperatorBoard:
    """Thread-safe snapshot the browser polls. Worker writes; UI only reads."""

    port: int = DEFAULT_UI_PORT
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _jpeg: bytes = field(default=b"", repr=False)
    _state: dict[str, Any] = field(default_factory=dict, repr=False)
    _cooldowns: dict[str, float] = field(default_factory=dict, repr=False)
    _mic_open: bool = False
    _server: ThreadingHTTPServer | None = field(default=None, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)

    def start(self, *, open_browser: bool = True, log: logging.Logger | None = None) -> str:
        if self._server is not None:
            return self.url
        board = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path in ("/", "/index.html"):
                    body = _PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/api/state":
                    payload = json.dumps(board.snapshot()).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=frame",
                    )
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        while True:
                            jpeg = board.jpeg()
                            if jpeg:
                                self.wfile.write(b"--frame\r\n")
                                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                                self.wfile.write(
                                    f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                                )
                                self.wfile.write(jpeg)
                                self.wfile.write(b"\r\n")
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        return
                self.send_error(404)

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="fmn-operator-ui",
            daemon=True,
        )
        self._thread.start()
        if log is not None:
            log.info("operator UI: %s  (Ctrl+C in the worker stops it)", self.url)
        if open_browser:
            webbrowser.open(self.url)
        return self.url

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def stop(self) -> None:
        server = self._server
        self._server = None
        if server is not None:
            server.shutdown()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def jpeg(self) -> bytes:
        with self._lock:
            return self._jpeg

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            state = dict(self._state)
            cooling = {
                name: round(max(0.0, until - now), 1)
                for name, until in self._cooldowns.items()
                if until > now
            }
        state["cooldowns"] = cooling
        state["mic_open"] = self._mic_open
        state["server_time"] = now
        return state

    def set_mic(self, open_: bool) -> None:
        with self._lock:
            self._mic_open = open_

    def note_event(
        self,
        *,
        name: str,
        known: bool,
        via: str,
        confidence: float,
        post_status: str,
        post_detail: str = "",
        cooldown_s: float,
    ) -> None:
        now = time.time()
        with self._lock:
            self._state["last_event"] = {
                "name": name,
                "known": known,
                "via": via,
                "confidence": round(float(confidence), 3),
                "post_status": post_status,
                "post_detail": post_detail,
                "at": now,
                "label": time.strftime("%H:%M:%S", time.localtime(now)),
            }
            self._cooldowns[name] = now + float(cooldown_s)

    def update_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        box: tuple[int, int, int, int] | None,
        name: str | None,
        score: float,
        phase: str,
        status: str,
        streak: int,
        need: int,
        unknown_hold_s: float,
        unknown_elapsed_s: float,
        voice_wait_s: float,
        listen_elapsed_s: float,
        fps: float,
        event_flash: bool,
        post_enabled: bool,
        patient_id: int | None,
    ) -> None:
        h, w = frame_bgr.shape[:2]
        ok, buf = cv2.imencode(
            ".jpg",
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), 72],
        )
        jpeg = buf.tobytes() if ok else b""
        with self._lock:
            if jpeg:
                self._jpeg = jpeg
            self._state.update(
                {
                    "frame_w": w,
                    "frame_h": h,
                    "box": list(box) if box is not None else None,
                    "face": name,
                    "score": round(float(score), 3),
                    "phase": phase,
                    "status": status,
                    "streak": int(streak),
                    "need": int(need),
                    "unknown_hold_s": float(unknown_hold_s),
                    "unknown_elapsed_s": round(float(unknown_elapsed_s), 1),
                    "voice_wait_s": float(voice_wait_s),
                    "listen_elapsed_s": round(float(listen_elapsed_s), 1),
                    "fps": round(float(fps), 1),
                    "event_flash": bool(event_flash),
                    "post_enabled": bool(post_enabled),
                    "patient_id": patient_id,
                }
            )


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>ForgetMeNot — Door Camera</title>
<style>
  :root {
    --bg: #12151a;
    --panel: #1a1f27;
    --line: #2a3340;
    --text: #e8edf4;
    --muted: #8b97a8;
    --ok: #3ecf8e;
    --warn: #e6b84d;
    --bad: #e85d5d;
    --info: #5aa6ff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Segoe UI", "Helvetica Neue", sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
  }
  header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    padding: 0.9rem 1.25rem;
    border-bottom: 1px solid var(--line);
    background: #0e1116;
  }
  header h1 {
    margin: 0;
    font-size: 1.05rem;
    font-weight: 650;
    letter-spacing: 0.02em;
  }
  header .meta { color: var(--muted); font-size: 0.85rem; }
  .layout {
    display: grid;
    grid-template-columns: minmax(0, 1.6fr) minmax(280px, 0.9fr);
    gap: 1rem;
    padding: 1rem;
    max-width: 1400px;
    margin: 0 auto;
  }
  @media (max-width: 960px) {
    .layout { grid-template-columns: 1fr; }
  }
  .video-wrap {
    position: relative;
    background: #000;
    border: 1px solid var(--line);
    border-radius: 10px;
    overflow: hidden;
    aspect-ratio: 16 / 9;
  }
  .video-wrap img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
    background: #000;
  }
  .video-wrap.flash { outline: 4px solid var(--ok); outline-offset: -4px; }
  .video-wrap.flash.unknown { outline-color: var(--bad); }
  canvas#overlay {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }
  .panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 1rem 1.1rem;
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
  }
  .phase {
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }
  .phase.watch { color: var(--info); }
  .phase.listen { color: var(--warn); }
  .phase.event { color: var(--ok); }
  .phase.cooldown { color: var(--muted); }
  .kv { display: grid; gap: 0.45rem; font-size: 0.92rem; }
  .kv div {
    display: flex;
    justify-content: space-between;
    gap: 1rem;
    border-bottom: 1px solid var(--line);
    padding-bottom: 0.35rem;
  }
  .kv span:first-child { color: var(--muted); }
  .pill {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    border: 1px solid var(--line);
  }
  .pill.on { background: rgba(62,207,142,0.15); color: var(--ok); border-color: var(--ok); }
  .pill.off { color: var(--muted); }
  .pill.ok { background: rgba(62,207,142,0.15); color: var(--ok); border-color: var(--ok); }
  .pill.fail { background: rgba(232,93,93,0.15); color: var(--bad); border-color: var(--bad); }
  .pill.skip { background: rgba(230,184,77,0.12); color: var(--warn); border-color: var(--warn); }
  .block h2 {
    margin: 0 0 0.4rem;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    font-weight: 600;
  }
  .event-card {
    background: #12161d;
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 0.75rem 0.85rem;
    min-height: 5.5rem;
  }
  .event-card .name { font-size: 1.15rem; font-weight: 700; margin-bottom: 0.25rem; }
  .event-card .sub { color: var(--muted); font-size: 0.85rem; line-height: 1.4; }
  .cooldown-list { display: grid; gap: 0.35rem; font-size: 0.9rem; }
  .cooldown-list div {
    display: flex;
    justify-content: space-between;
    font-variant-numeric: tabular-nums;
  }
  .empty { color: var(--muted); font-size: 0.9rem; }
  footer {
    color: var(--muted);
    font-size: 0.8rem;
    padding: 0 1.25rem 1.25rem;
    max-width: 1400px;
    margin: 0 auto;
  }
</style>
</head>
<body>
  <header>
    <h1>ForgetMeNot · Door camera</h1>
    <div class="meta">Display only · worker is source of truth</div>
  </header>
  <div class="layout">
    <div class="video-wrap" id="videoWrap">
      <img id="stream" src="/stream.mjpg" alt="Door camera stream"/>
      <canvas id="overlay"></canvas>
    </div>
    <aside class="panel">
      <div>
        <div class="phase watch" id="phase">Starting…</div>
        <div class="empty" id="status" style="margin-top:0.35rem"></div>
      </div>
      <div class="kv">
        <div><span>Face</span><span id="face">—</span></div>
        <div><span>Score</span><span id="score">—</span></div>
        <div><span>Streak</span><span id="streak">—</span></div>
        <div><span>Mic</span><span id="mic"><span class="pill off">closed</span></span></div>
        <div><span>FPS</span><span id="fps">—</span></div>
        <div><span>API post</span><span id="postMode">—</span></div>
      </div>
      <div class="block">
        <h2>Last visitor event</h2>
        <div class="event-card" id="lastEvent">
          <div class="empty">No event yet this run.</div>
        </div>
      </div>
      <div class="block">
        <h2>Cooldown</h2>
        <div class="cooldown-list" id="cooldowns">
          <div class="empty">None active.</div>
        </div>
      </div>
    </aside>
  </div>
  <footer>Phase, event, and POST status come from the running worker. Closing this tab does not stop recognition.</footer>
<script>
const img = document.getElementById("stream");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const wrap = document.getElementById("videoWrap");

function phaseLabel(s) {
  if (!s) return { text: "—", cls: "watch" };
  if (s.event_flash) return { text: "EVENT", cls: "event" };
  if (s.phase === "listen") return { text: "LISTENING", cls: "listen" };
  const cool = s.cooldowns || {};
  if (s.face && cool[s.face] > 0) return { text: "COOLDOWN", cls: "cooldown" };
  if ((s.unknown_elapsed_s || 0) > 0) return { text: "UNKNOWN HOLD", cls: "listen" };
  return { text: "WATCHING", cls: "watch" };
}

function postPill(status) {
  if (status === "ok") return '<span class="pill ok">posted</span>';
  if (status === "failed") return '<span class="pill fail">POST failed</span>';
  if (status === "skipped") return '<span class="pill skip">not posted</span>';
  if (status === "disabled") return '<span class="pill skip">--no-post</span>';
  return '<span class="pill off">' + (status || "—") + "</span>";
}

function drawBox(s) {
  const fw = s.frame_w || 1, fh = s.frame_h || 1;
  const rect = img.getBoundingClientRect();
  canvas.width = rect.width;
  canvas.height = rect.height;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!s.box) return;
  const scale = Math.min(rect.width / fw, rect.height / fh);
  const dw = fw * scale, dh = fh * scale;
  const ox = (rect.width - dw) / 2, oy = (rect.height - dh) / 2;
  const [x, y, w, h] = s.box;
  const known = s.face && s.face !== "unknown";
  ctx.strokeStyle = known ? "#3ecf8e" : "#e85d5d";
  ctx.lineWidth = 3;
  ctx.strokeRect(ox + x * scale, oy + y * scale, w * scale, h * scale);
}

function render(s) {
  const ph = phaseLabel(s);
  const phaseEl = document.getElementById("phase");
  phaseEl.textContent = ph.text;
  phaseEl.className = "phase " + ph.cls;
  document.getElementById("status").textContent = s.status || "";
  document.getElementById("face").textContent = s.face == null ? "no face" : s.face;
  document.getElementById("score").textContent = s.face == null ? "—" : Number(s.score || 0).toFixed(3);
  document.getElementById("streak").textContent = (s.streak || 0) + " / " + (s.need || 0);
  document.getElementById("fps").textContent = (s.fps != null) ? s.fps.toFixed(1) : "—";
  document.getElementById("mic").innerHTML = s.mic_open
    ? '<span class="pill on">open</span>'
    : '<span class="pill off">closed</span>';
  document.getElementById("postMode").textContent = s.post_enabled
    ? ("enabled" + (s.patient_id != null ? " · patient " + s.patient_id : ""))
    : "disabled";

  wrap.classList.toggle("flash", !!s.event_flash);
  wrap.classList.toggle("unknown", !!(s.event_flash && s.last_event && !s.last_event.known));

  const ev = s.last_event;
  const box = document.getElementById("lastEvent");
  if (!ev) {
    box.innerHTML = '<div class="empty">No event yet this run.</div>';
  } else {
    const kind = ev.known ? "visitor_recognized" : "visitor_unknown";
    box.innerHTML =
      '<div class="name">' + ev.name + "</div>" +
      '<div class="sub">' + kind + " · via " + ev.via +
      " · score " + Number(ev.confidence).toFixed(3) +
      " · " + ev.label + "</div>" +
      '<div class="sub" style="margin-top:0.45rem">' + postPill(ev.post_status) +
      (ev.post_detail ? ' <span style="color:var(--muted)">' + ev.post_detail + '</span>' : '') +
      '</div>';
  }

  const cool = s.cooldowns || {};
  const names = Object.keys(cool);
  const list = document.getElementById("cooldowns");
  if (!names.length) {
    list.innerHTML = '<div class="empty">None active.</div>';
  } else {
    list.innerHTML = names.map(n =>
      "<div><span>" + n + "</span><span>" + cool[n].toFixed(1) + "s left</span></div>"
    ).join("");
  }
  drawBox(s);
}

async function tick() {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    if (r.ok) render(await r.json());
  } catch (e) {}
}
setInterval(tick, 200);
tick();
window.addEventListener("resize", () => tick());
</script>
</body>
</html>
"""
