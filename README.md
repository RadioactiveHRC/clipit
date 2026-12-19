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
- [ ] Milestone 2: upload + pick your player
- [ ] Milestone 3: player tracking
- [ ] Milestone 4: play detection + reel
- [ ] Milestone 5: signed verification
- [ ] Milestone 6: demo mode + polish

## How it works

_Filled in as each milestone lands._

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

_Filled in as each milestone lands._

## AI use

Claude Code (an AI coding assistant) helped write the code in this repo. I reviewed it and can explain how
each part works.
