"""Run the demo commands inside the Docker image and save their real output as a transcript.

    uv run python scripts/capture_demo.py            # needs the image (docker build -t tax-agent-eval .) and .env

The transcript (docs/demo/transcript.txt) is what scripts/make_demo_gif.py replays as docs/img/demo.gif. The
commands are shown with $PWD paths for readability; the output lines are exactly what the container printed (all
users are fictional). Two of the three scenes call the real model (about $0.001 in total); the estimated cost is
printed before anything runs. Nothing else is edited: the only filtering is "tail -3" on the third scene, which is
also part of the command shown.

Transcript format (read by make_demo_gif.parse_transcript):
    %% scene            starts a new scene (the screen is cleared)
    %% <anything else>  a comment (e.g. when it was captured)
    $ <command>         a command typed at the prompt
    <other lines>       the output of the previous command
"""
from __future__ import annotations

import argparse
import datetime
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "docs" / "demo" / "transcript.txt"
IMAGE = "tax-agent-eval"
SHOWN_MOUNT = '-v "$PWD/.env:/app/.env:ro"'
EST_COST_USD = 0.002  # one question plus three eval items with the default model, rounded up

SCENES = [
    {
        "shown": f'docker run --rm {SHOWN_MOUNT} {IMAGE} tax-agent "올해 카드 소득공제 얼마나 받을 수 있어?" --user user_a',
        "args": ["tax-agent", "올해 카드 소득공제 얼마나 받을 수 있어?", "--user", "user_a"],
        "mount_env": True,
        "tail": None,
    },
    {
        "shown": f"docker run --rm {SHOWN_MOUNT} {IMAGE} eval --only card-01,rent-01,med-01 --no-save",
        "args": ["eval", "--only", "card-01,rent-01,med-01", "--no-save"],
        "mount_env": True,
        "tail": None,
    },
    {
        "shown": f"docker run --rm {IMAGE} fault-eval | tail -3",
        "args": ["fault-eval"],
        "mount_env": False,
        "tail": 3,
    },
]


def format_transcript(scenes: list[dict], captured_on: str) -> str:
    """scenes: [{"shown": str, "lines": [str]}]. Output lines may not look like markers (checked here)."""
    out = [f"%% captured {captured_on} from the {IMAGE} image; command paths are shortened to $PWD"]
    for scene in scenes:
        for line in scene["lines"]:
            if line.startswith("$ ") or line.startswith("%%"):
                raise ValueError(f"output line collides with a transcript marker: {line!r}")
        out.append("%% scene")
        out.append(f"$ {scene['shown']}")
        out.extend(scene["lines"])
    return "\n".join(out) + "\n"


def run_scene(scene: dict, env_file: Path) -> list[str]:
    cmd = ["docker", "run", "--rm"]
    if scene["mount_env"]:
        cmd += ["-v", f"{env_file}:/app/.env:ro"]
    cmd += [IMAGE, *scene["args"]]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    text = (done.stdout + done.stderr).replace("\r\n", "\n").rstrip("\n")
    if done.returncode != 0:
        raise SystemExit(f"command failed ({done.returncode}): {scene['shown']}\n{text[-600:]}")
    lines = text.split("\n")
    return lines[-scene["tail"]:] if scene["tail"] else lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--env-file", default=str(ROOT / ".env"), help="mounted read-only; never copied or printed")
    args = parser.parse_args()
    env_file = Path(args.env_file)
    if not env_file.is_file():
        raise SystemExit(f"{env_file} not found: the model scenes need the API key (see .env.example)")
    check = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, check=False)
    if check.returncode != 0:
        raise SystemExit(f"image {IMAGE} not found: run `docker build -t {IMAGE} .` first")

    print(f"[capture] 3 scenes, 2 of them call the real model | estimated cost: ~${EST_COST_USD:.3f}")
    scenes = []
    for scene in SCENES:
        print(f"[capture] {scene['shown']}")
        scenes.append({"shown": scene["shown"], "lines": run_scene(scene, env_file)})
    text = format_transcript(scenes, datetime.date.today().isoformat())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"[capture] wrote {out} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    sys.exit(main())
