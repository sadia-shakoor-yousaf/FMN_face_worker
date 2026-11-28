# ForgetMeNot — Care-PC Face / Visitor Worker

Local **visitor recognition worker** for the ForgetMeNot (FMN) FYP.
Runs on a care-PC / laptop: watches a door camera (or a demo video), decides who
is at the door, and posts a small JSON event to the FMN backend.

Sibling of [`FMN_fall_worker`](https://github.com/sadia-shakoor-yousaf/FMN_fall_worker) —
same event endpoint, same packaging, different sensor. This repo is meant for
**backend (and frontend) integration testing**. Research notebooks and
evaluation live in a separate thesis repo.

> **Backend teammates (start here):**
> Step-by-step clone, Python setup, and how to hit your real API — written for beginners:
> [`docs/BACKEND_README.md`](docs/BACKEND_README.md)

---

## What this does

```text
Door camera / video
  → face detector (largest face)
  → FaceNet 512-d embedding
  → cosine match vs enrolled visitors
  → known face: short streak, then one visitor_recognized
  → unknown face for 10s: mic waits up to 30s for speech to start
       speech matches  → one visitor_recognized
       no speech / no match → one visitor_unknown
  → POST /api/v1/events
```

- **Camera frames stay on the care PC.** Only the event JSON is sent.
- `patient_id` **is an integer** (your `patients.id` PK).
- Push notifications (FCM) are **your** concern after you write `activity_logs`.

More detail:

- [`docs/PIPELINE.md`](docs/PIPELINE.md) — recognition pipeline and design decisions
- [`docs/EVENT_API.md`](docs/EVENT_API.md) — the event contract (shared with the fall worker)
- [`docs/VISITOR_GALLERY_API.md`](docs/VISITOR_GALLERY_API.md) — where enrolled vectors live (Qdrant, or the older HTTP endpoint)
- [`docs/EMBEDDING_CONTRACT.md`](docs/EMBEDDING_CONTRACT.md) — required: the backend generates the vectors it uploads to Qdrant

---

## Requirements

| Item | Notes |
| --- | --- |
| OS | Windows / macOS / Linux |
| Python | **3.11 only** (see `.python-version`) — TensorFlow 2.13 does not support 3.12+ |
| Hardware | CPU. TensorFlow 2.13 on Windows is CPU-only |
| Camera | USB webcam **or** an `.mp4` clip for offline demo |

---

## Project layout

```text
FMN_face_worker/
├── README.md
├── requirements.txt              # worker runtime (pinned — see note below)
├── requirements-mock.txt         # + FastAPI mock server
├── face_cv/                      # detectors, FaceNet, matching, Qdrant + HTTP sync
├── workers/face_worker.py        # main entrypoint
├── scripts/capture_enrollment.py # webcam → enrollment photos
├── scripts/enroll_faces.py       # photos → local gallery.pkl
├── scripts/verify_embedding.py   # prove two machines share an embedding space
├── scripts/smoke_post.py         # POST a visitor event without a camera
├── mock_api/                     # local stand-in for both endpoints
├── docs/                         # pipeline + contracts
└── data/                         # gallery, logs, snapshots (all gitignored)
```

No model weights are committed. FaceNet downloads on first run; Haar cascades
ship inside OpenCV.

---

## Setup

```bash
git clone <this-repo-url> FMN_face_worker
cd FMN_face_worker

py -3.11 -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **The pins are load-bearing.** `keras-facenet` loads a Keras-2 model that
> TensorFlow 2.16+ (Keras 3) refuses, and this package generation predates
> numpy 2.x. Do not upgrade TensorFlow or numpy.

### Optional: mock API, in its own venv

The mock needs a **separate** venv. TensorFlow 2.13 pins
`typing-extensions<4.6` while FastAPI's pydantic v2 needs `>=4.6.1`, so they
cannot coexist. The upside: testing your endpoint shape against the mock
requires no TensorFlow at all.

```bash
py -3.11 -m venv .venv-mock
.venv-mock\Scripts\python.exe -m pip install -r requirements-mock.txt
```

---

## Quick start

### 1) Enrol a few faces

Easiest route — capture straight from the camera the worker will watch:

```bash
python scripts/capture_enrollment.py --name your_name
# uses the USB/JLC webcam by default (not the laptop camera)
```

It saves only frames where a face is detected. Move a little between shots:
turn your head slightly, change expression, glasses off. Enrolling from the
same camera also avoids the photo-vs-video domain gap that makes a known person
score as unknown.

Or drop files in by hand. Folder name = the label the caregiver sees.

```text
data/faces/gallery/
    dr_khan/   1.jpg 2.jpg 3.jpg 4.jpg 5.jpg
    ammi/      1.jpg 2.jpg 3.jpg 4.jpg 5.jpg
```

Five or six varied photos per person. Six frames from one selfie burst teach it
one lighting condition and nothing else.

```bash
python scripts/enroll_faces.py                    # Haar, the default
python scripts/enroll_faces.py --detector mtcnn   # slower; see the note below
```

Both sides must use the **same** detector, and only Haar is fast enough for a
live camera (measured on this machine at 640×480: Haar ~190ms/frame, MTCNN
~2000ms/frame). So Haar is the default for enrollment too. Use MTCNN only if
you also pass `--detector mtcnn` to the worker and can live with ~0.5 FPS.

Nothing under `data/faces/` is committed. It is biometric data of real people;
keep it that way.

### 2) Mock API (no real backend yet)

**Terminal 1 — mock server** (uses the mock venv)

```bash
.venv-mock\Scripts\python.exe -m uvicorn mock_api.app:app --host 127.0.0.1 --port 5155
```

**Terminal 2 — smoke POST (no camera)**

```bash
python scripts/smoke_post.py --api-url http://127.0.0.1:5155 --patient-id 1
python scripts/smoke_post.py --api-url http://127.0.0.1:5155 --patient-id 1 --type visitor_unknown
```

### 3) Run the worker

```bash
# live webcam (auto-picks USB/JLC 1080p, not the laptop camera)
python workers/face_worker.py --api-url http://127.0.0.1:5155 --patient-id 1
python workers/face_worker.py --list-cams
python workers/face_worker.py --cam 1 --api-url http://127.0.0.1:5155 --patient-id 1

# video file, headless
python workers/face_worker.py --source path/to/clip.mp4 --no-preview --api-url http://127.0.0.1:5155 --patient-id 1

# local only, no POST
python workers/face_worker.py --no-post

# same, with browser operator UI (phase / event / POST / cooldown)
python workers/face_worker.py --cam 0 --no-post --ui
```

On an event you should see `POST visitor_recognized ok id=...` in the log. Mock
events are also written to `data/mock_events/events.json`.

Use `--no-post`, not `--api-url ""`: PowerShell silently discards an empty
string argument, so the next flag gets eaten instead.

---

## Test against the **real** FMN backend

1. Implement `POST /api/v1/events` per [`docs/EVENT_API.md`](docs/EVENT_API.md).
2. Enroll visitors by upserting FaceNet vectors into the Qdrant collection `visitor_faces` (see [`docs/VISITOR_GALLERY_API.md`](docs/VISITOR_GALLERY_API.md)). The worker does not read photos.
3. Put the cluster URL and API key in `.env` (`URL` and `API_KEY`, or `QDRANT_URL` and `QDRANT_API_KEY`). `.env` is gitignored.
4. Use a real patient integer id. That id must match the `patient_id` payload on the Qdrant points.
5. Point the worker at Qdrant for the gallery and at the API for events:

```bash
python workers/face_worker.py ^
  --api-url https://YOUR_API_HOST ^
  --from-qdrant ^
  --patient-id 39 ^
  --no-preview
```

(macOS/Linux: use `\` line continuations instead of `^`.)

On startup the log should say `synced N visitor(s) from Qdrant collection visitor_faces`. Confirm a new `activity_logs` row: `type = visitor_recognized`, `source = door_cam`, `label = <visitor name>`.

`--gallery-url` still fetches the older `GET /api/v1/patients/{id}/visitors` endpoint. Omit both `--from-qdrant` and `--gallery-url` to keep using the local `gallery.pkl`.

---

## Where enrolled faces come from

The worker reads vectors through one seam, so the source can change without
touching the frame loop:

| Source | Flag | Use |
| --- | --- | --- |
| Qdrant Cloud `visitor_faces` | `--from-qdrant` | Caregivers enrol in the app; the backend upserts vectors |
| Local `gallery.pkl` | `--gallery` (default) | Development, demos, offline |
| Photo folder | `--gallery data/faces/gallery` | Re-embed on the spot |
| FMN HTTP gallery | `--gallery-url https://host` | Older path: `GET /api/v1/patients/{id}/visitors` |

`--from-qdrant` needs `--patient-id`. It scrolls that patient's points once at startup (not per frame), holds them in memory, and caches them under `data/faces/visitors_patient_<id>.pkl` so a restart during an outage still recognizes people. A mismatched `embedding_model` **fails the sync** instead of silently accepting strangers — see [`docs/EMBEDDING_CONTRACT.md`](docs/EMBEDDING_CONTRACT.md).

---

## Useful flags

| Flag | Example | Meaning |
| --- | --- | --- |
| `--api-url` | `https://api...` | Base URL for the event POST |
| `--no-post` | | Recognize and log only, no API call |
| `--patient-id` | `39` | Required for POST and for `--from-qdrant` |
| `--from-qdrant` | | Load enrolled vectors from Qdrant (`.env`) |
| `--qdrant-collection` | `visitor_faces` | Override the collection name |
| `--gallery` | `data/faces/gallery.pkl` | Local enrolled visitors |
| `--gallery-url` | `https://api...` | Fetch enrolled vectors from the HTTP gallery |
| `--detector` | `mtcnn` / `haar` | **Must match enrollment** |
| `--threshold` | `0.675` | Match cutoff (default comes from the gallery) |
| `--need` | `5` | Consecutive frames on one identity before firing |
| `--cooldown` | `1800` | Seconds before the same identity (known or unknown) fires again (30 min). Different people still alert. |
| `--source` | `clip.mp4` | Offline demo |
| `--cam` | auto USB/JLC | Webcam index (`1` = USB 2.0 Camera on this PC) |
| `--skip` | `3` | Every Nth frame (help slow CPUs) |
| `--no-preview` | | Headless |
| `--ui` | | Browser operator UI (phase, event, POST, cooldown) |
| `--ui-port` | `8765` | Port for `--ui` |
| `--no-snapshot` | | Don't write visitor JPEGs |

Logs, face snapshots, and voice clips land in `data/live_logs/`.

---

## Honest limitations

- **The 0.675 threshold was tuned on photos**, not on a 480p door camera with
  backlight and motion blur. Expect to re-check it with `--threshold` on real
  hardware. A "wrong" unknown is usually a threshold issue, not a broken API.
- **MTCNN is unusable live on CPU** — measured at ~2s/frame here, against
  ~190ms for Haar. Haar is the default on both sides for that reason. Whether
  Haar's looser crops cost accuracy on a real door camera has **not** been
  measured.
- **Largest face only.** Two people at the door produce one event. Matches the
  fall worker's largest-person rule and the solo-elderly deployment this product
  targets.
- **`confidence` is a cosine score, not a probability.** `0.82` means "similar to
  the enrolled photos," not "82% sure."

---

## Environment notes

- First run downloads FaceNet weights and feels slow; later runs are faster.
- Preview window: press `q` or `Esc` to quit.
- POST failures are warnings only — the camera loop keeps running.
- Nothing under `data/` is committed: enrollment photos, embeddings, and visitor
  snapshots are all personal data.

---

## Out of scope (this repo)

- Training / evaluation notebooks (thesis repo)
- Fall / room-cam worker ([`FMN_fall_worker`](https://github.com/sadia-shakoor-yousaf/FMN_fall_worker), same event contract)
- Uploading images or video to the cloud
- Caregiver-app enrollment UI
