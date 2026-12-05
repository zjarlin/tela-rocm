"""`tela-rocm render` / `tela-rocm serve` command line."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def _render(args):
    from .render import Renderer, save_mp4, save_wav

    r = Renderer()
    t0 = time.time()
    px, wave = r.render(args.prompt, args.width, args.height, args.frames, args.seed,
                        args.steps, audio=(args.audio == "on"))
    out = Path(args.out or f"tela_{args.seed}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_mp4(px.permute(0, 3, 1, 2).cpu(), str(out))
    print(f"wrote {out} in {time.time() - t0:.1f}s", file=sys.stderr)
    if wave is not None:
        wav = out.with_suffix(".wav")
        save_wav(wave, str(wav))
        print(f"wrote {wav}", file=sys.stderr)


def _serve(args):
    import uvicorn
    uvicorn.run("tela_rocm.server:app", host=args.host, port=args.port, log_level="info")


def main():
    ap = argparse.ArgumentParser(prog="tela-rocm")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="render one prompt to mp4(+wav)")
    r.add_argument("--prompt", required=True)
    r.add_argument("--width", type=int, default=512)
    r.add_argument("--height", type=int, default=768)
    r.add_argument("--frames", type=int, default=124)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--steps", type=int, default=6)
    r.add_argument("--audio", default="on", choices=["on", "off"])
    r.add_argument("-o", "--out", default=None)

    s = sub.add_parser("serve", help="job-based HTTP API")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8032)

    args = ap.parse_args()
    if args.cmd == "render":
        _render(args)
    else:
        _serve(args)


if __name__ == "__main__":
    main()
