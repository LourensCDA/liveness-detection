# Liveness Detection

A Python desktop app that uses your webcam to determine whether the person in
frame is **alive** (live human) or a **spoof** (printed photo, phone/screen
replay, etc.).

## How it works

Two complementary defences run simultaneously:

| Layer | What it does | What it defeats |
|---|---|---|
| **Active challenge–response** | Randomly asks you to blink, turn head, or smile — detected from facial landmarks (MediaPipe FaceMesh) | Static photos, non-animated images |
| **Passive anti-spoofing** | MiniFASNet deep-learning model (via DeepFace) analyses face texture/frequency in the background | High-quality photo printouts, video replays |

**Verdict: ALIVE** — only when all active challenges are passed *and* the passive
model agrees the face is real.

## Setup

### Requirements

- Python 3.9 – 3.12 (recommended; mediapipe / tensorflow wheels are
  pre-built for these versions on Windows/macOS/Linux)
- A working webcam

### Install

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **Note:** `deepface` pulls in TensorFlow (~500 MB). On the first run the app
> will also automatically download the MiniFASNet anti-spoof model weights to
> `~/.deepface/weights/` (~10 MB) — an internet connection is required for that
> one-time download.

## Run

```bash
python app.py
```

## Controls

| Key | Action |
|-----|--------|
| `r` | Restart the liveness session |
| `l` | Toggle landmark overlay |
| `q` / `ESC` | Quit |

## Challenges

The app randomly picks **3 challenges** from:

- **BLINK** — close and reopen your eyes (always included)
- **TURN LEFT** — rotate your head to the left, then return to centre
- **TURN RIGHT** — mirror of above
- **SMILE** — hold a smile for ~0.5 s

Each challenge has a 12-second timeout. Failing any challenge gives an immediate
**SPOOF** verdict.

## Tunable thresholds

Edit the constants at the top of `liveness/challenges.py` and
`liveness/antispoof.py`:

| Constant | File | Meaning |
|---|---|---|
| `BLINK_CLOSE_THRESH` | challenges.py | EAR below this = eye closed |
| `YAW_THRESH` | challenges.py | Head-turn depth required |
| `SMILE_THRESH` | challenges.py | Mouth width/height ratio for a smile |
| `ANTISPOOF_INTERVAL` | antispoof.py | Seconds between passive-model calls |
| `MIN_REAL_SCORE` | antispoof.py | Mean score needed to be called "real" |

## Limitations

- Lighting sensitive: very dark or strongly backlit environments reduce landmark
  accuracy. Use even, front-facing light.
- Not a certified/production liveness solution. For high-security use cases,
  consider ISO 30107-3 certified commercial SDKs.
- The passive model runs on CPU by default; expect ~200 ms per inference on a
  modern laptop.
