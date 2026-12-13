"""Deterministic subprocess fault injection; does not load AI or private photos."""

import argparse
import os
import struct
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scene_mask.protocol import PROTOCOL_VERSION, read_json, write_json


def png(width, height):
    def chunk(name, payload):
        return (
            struct.pack(">I", len(payload))
            + name
            + payload
            + struct.pack(">I", zlib.crc32(name + payload))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\x00" + b"\xff" * width) * height))
        + chunk(b"IEND", b"")
    )


def main(job_path):
    job = read_json(job_path)
    directory = job_path.parent
    (directory / "receipts").mkdir()
    for index, photo in enumerate(job["photos"]):
        label = photo["label"]
        if label == "hang":
            time.sleep(120)
        if label == "fallback-crash":
            if job["config"]["device"] == "cpu":
                os._exit(137)
            write_json(directory / "fatal.json", {"error": "GPU unavailable", "retryable": True})
            return 1
        if label == "fatal":
            write_json(
                directory / "fatal.json", {"error": "Model cache unavailable", "retryable": False}
            )
            return 1
        if label == "crash-always" or (label == "crash-once" and job["config"]["device"] != "cpu"):
            os._exit(137)
        receipt = {
            "protocol": PROTOCOL_VERSION,
            "attempt_id": job["attempt_id"],
            "photo": photo,
            "ok": label not in {"invalid", "resource-once"},
        }
        receipt["categories"] = job["config"]["categories"]
        from scene_mask.config import Config

        receipt["classes"] = list(Config.from_dict(job["config"]).selected_labels)
        if label == "wrong-categories":
            receipt["categories"] = ["sky"]
        if label == "resource-once" and job["config"]["device"] == "cpu":
            receipt["ok"] = True
        if receipt["ok"]:
            path = directory / f"mask-{photo['camera_key']}.png"
            width, height = photo["size"]
            path.write_bytes(png(width + (label == "wrong-size"), height))
            receipt["mask"] = str(path)
        else:
            receipt.update(error="Injected failure", retryable=label == "resource-once")
        write_json(directory / "receipts" / f"{photo['camera_key']}.json", receipt)
        write_json(directory / "status.json", {"sequence": index + 1, "message": "Ready"})
        if not sys.stdin.readline():
            return 0
        if label == "resource-once" and job["config"]["device"] != "cpu":
            return 2
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    sys.exit(main(parser.parse_args().job))
