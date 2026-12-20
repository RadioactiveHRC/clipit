# ClipIt Verified

**Highlight reels a recruiter can actually trust.**

Built for Cosmo Hacks 2026 (High School division).

## The problem

In 2026, athletes started using AI video tools to insert fake plays into their highlight tapes. A recruiter
watching a 3-minute reel has no way to tell whether a play really happened, or happened in that game.

## What ClipIt does

1. You upload full game film and click on yourself.
2. ClipIt follows you through the game, finds your biggest plays, and cuts a highlight reel.
3. Every clip gets a signed, checkable link back to the original footage. Anyone can open the link, or
   upload a reel to check it, and see exactly where each clip came from in the full game.

## Status

- [x] Milestone 1: monorepo scaffold
- [x] Milestone 2: upload + pick your player
- [x] Milestone 3: player tracking
- [ ] Milestone 4: play detection + reel
- [ ] Milestone 5: signed verification
- [ ] Milestone 6: demo mode + polish

## How it works

### 1. Upload and pick your player

- The upload is streamed to disk in 1 MB pieces while a **SHA-256 fingerprint** is computed. That fingerprint
  identifies the exact original file: change one byte and it changes completely. Every clip ClipIt makes is
  later tied back to it.
- ClipIt grabs the frame at 0:02 and runs **YOLO** (the smallest model, `yolo11n`, on the CPU) to box every
  person. The frame is shrunk to 640 px wide first, which is much faster and still finds players.
- You tap the box around you. If you're not in that frame, jump to any later moment and try again.
- The YOLO weights (about 5 MB) download automatically into `storage/models/` the first time.

### 2. Follow you through the whole game

Tracking runs in two stages. The slow one runs once; the fast one re-runs every time you fix the track.

```mermaid
flowchart LR
    V[Game film] --> A["Stage A, once (slow)<br/>every 3rd frame (~10 fps)<br/>shrink to 640 px<br/>YOLO: people + balls"]
    A --> T["Tracker gives each person<br/>an id that stays the same<br/>frame to frame"]
    T --> D[("detections.json.gz<br/>every box, id and<br/>jersey colors")]
    P["Your pick + your fixes<br/>(anchors)"] --> B
    D --> B["Stage B, instant<br/>follow your id;<br/>if it vanishes, find you again<br/>by jersey color near<br/>where you were"]
    B --> K[("track.json<br/>time, box, confidence<br/>for every sampled frame")]
```

- **Stage A (about 1.7 minutes for a 10-minute 720p game on a laptop CPU).** ClipIt reads every 3rd frame
  of a 30 fps video, shrinks it to 640 px wide and runs YOLO once to find people and the ball. A small
  [ByteTrack](https://arxiv.org/abs/2110.06864)-style tracker (`backend/clipit/bytetrack.py`) gives each
  person an id that stays the same from frame to frame. For every person it also saves a **jersey color
  fingerprint**: a 24-bar color histogram of the middle of their body (the torso, not the head or legs).
- **Stage B (milliseconds).** Starting from the player you picked, ClipIt follows your id forward and
  backward. When your id disappears (someone ran in front of you, or you left the frame) it looks for a
  person **near where you were last seen** whose **jersey colors match**. The search circle grows the
  longer you're gone, and after 3 seconds it only accepts a near-perfect color match.
- **Fixing it.** If the box ever jumps to someone else, pause there and tap yourself. That adds an
  "anchor", and Stage B re-runs from it in milliseconds, with no new AI pass.
- **Debug video.** One button draws the tracking onto a copy of the film: you in green (orange when
  found again by color), everyone else in gray.

## Project layout

```
backend/    Python FastAPI server: video processing, tracking, signing, verification
frontend/   Next.js website
storage/    local files in dev (videos, clips, manifests, signing key). Never committed.
```

## Setup (Mac, no GPU needed)

You need Python 3.11+ and Node.js 20+. ffmpeg comes with the `imageio-ffmpeg` Python package, so you
don't need to install it separately (a system ffmpeg is used if you have one).

```bash
make setup   # creates backend/.venv and installs everything
make dev     # API on http://localhost:8000, website on http://localhost:3000
```

Run every check before committing:

```bash
make check   # ruff + eslint, pytest, next build
```

## Honest limits

- **Tracking can lose you in crowds.** Two players in the **same jersey** who cross paths look identical
  to a color fingerprint, so the box can jump to your teammate. That's why the fix button exists: one tap
  and it's right from that moment on.
- A player who leaves the frame is found again only when they come back looking similar (same jersey,
  roughly the same size). Big lighting changes (sun to shade) can delay that.
- Tracking samples about 10 frames per second, so very fast moments between samples are smoothed over.

## AI use

Claude Code (an AI coding assistant) helped write the code in this repo. I reviewed it and can explain how
each part works.
