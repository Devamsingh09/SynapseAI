"""
Download the voice models into a folder and check every file's SHA-256.

    python -m voice.download_models            # into backend/models
    python voice/download_models.py /app/models   # what the Dockerfile runs

Runs once while the Docker image is built, so the server never downloads at
start-up. Files that are already there with the right checksum are skipped.
A file with the wrong checksum stops the build.

Sources:
  Smart Turn v3.2, BSD-2-Clause: huggingface.co/pipecat-ai/smart-turn-v3,
  pinned to one commit.
  SenseVoice-Small ONNX, FunASR Model Open Source License Agreement v1.1:
  the official export on ModelScope (iic/SenseVoiceSmall-onnx). ModelScope
  serves it from its main branch, so the checksums are what pins it.
"""
import hashlib
import os
import sys
import time
import urllib.request

SMART_TURN_REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
SMART_TURN = f"https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/{SMART_TURN_REVISION}"
SENSEVOICE = "https://www.modelscope.cn/models/iic/SenseVoiceSmall-onnx/resolve/master"

# (path inside the models folder, url, sha256)
FILES = [
    ("smart-turn-v3.2-cpu.onnx", f"{SMART_TURN}/smart-turn-v3.2-cpu.onnx",
     "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"),
    ("sensevoice/model_quant.onnx", f"{SENSEVOICE}/model_quant.onnx",
     "21dc965f689a78d1604717bf561e40d5a236087c85a95584567835750549e822"),
    ("sensevoice/am.mvn", f"{SENSEVOICE}/am.mvn",
     "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5"),
    ("sensevoice/tokens.json", f"{SENSEVOICE}/tokens.json",
     "a2594fc1474e78973149cba8cd1f603ebed8c39c7decb470631f66e70ce58e97"),
]


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(url: str, target: str, attempts: int = 3) -> None:
    part = target + ".part"
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "model-download"})
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
            os.replace(part, target)
            return
        except OSError as exc:
            if attempt == attempts:
                raise
            print(f"  retry {attempt}: {exc}", flush=True)
            time.sleep(2 * attempt)


def download(folder: str) -> None:
    for name, url, expected in FILES:
        target = os.path.join(folder, name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.exists(target) and _sha256(target) == expected:
            print(f"ok    {name}", flush=True)
            continue
        print(f"fetch {name}", flush=True)
        _fetch(url, target)
        actual = _sha256(target)
        if actual != expected:
            os.remove(target)
            raise SystemExit(f"checksum mismatch for {name}: got {actual}")
        print(f"ok    {name}", flush=True)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    download(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(here), "models"))
