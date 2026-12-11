import base64
import io
import json
import os
import random
import sys
import tarfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ws_client import WebSocket

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CREDENTIALS = os.path.join(os.path.expanduser("~"), ".molab", "credentials.json")
EXCLUDED = {".git", "bin", "build", ".openresearch", ".orx", ".opencode", "__pycache__"}
REMOTE_ROOT = "/tmp/tides"
CHUNK = 1200


def load_credentials():
    with open(CREDENTIALS, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_archive():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for directory, subdirectories, files in os.walk(REPO_ROOT):
            subdirectories[:] = sorted(name for name in subdirectories if name not in EXCLUDED)
            for name in sorted(files):
                path = os.path.join(directory, name)
                relative = os.path.relpath(path, REPO_ROOT).replace("\\", "/")
                archive.add(path, arcname=relative)
    return buffer.getvalue()


class Session:
    def __init__(self, url):
        self.socket = WebSocket(url, timeout=60.0)
        self.counter = 0

    def send(self, text):
        self.socket.send_text(text)

    def drain(self, idle=0.35):
        self.socket.set_timeout(idle)
        collected = []
        while True:
            try:
                collected.append(self.socket.recv_text())
            except OSError:
                break
        return "".join(collected)

    def run(self, script, timeout, echo):
        self.counter += 1
        marker = "ORX%d_%d" % (random.getrandbits(24), self.counter)
        payload = script.strip("\n") + "\nprintf '\\n<<<%s_%s>>>\\n' " + marker + ' "$?"\n'
        self.send(payload)
        collected = []
        deadline = time.time() + timeout
        while time.time() < deadline:
            chunk = self.drain()
            if chunk:
                collected.append(chunk)
                if echo:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                if ("<<<%s_" % marker) in "".join(collected[-4:]):
                    break
        text = "".join(collected)
        index = text.rfind("<<<%s_" % marker)
        code = "?"
        if index >= 0:
            tail = text[index:]
            try:
                code = tail.rsplit("_", 1)[-1].split(">>>", 1)[0]
            except IndexError:
                code = "?"
            text = text[:index]
        return text, code

    def upload(self, archive):
        encoded = base64.b64encode(archive).decode("ascii")
        self.run("rm -rf %s && mkdir -p %s" % (REMOTE_ROOT, REMOTE_ROOT), timeout=30, echo=False)
        for index in range(0, len(encoded), CHUNK):
            piece = encoded[index:index + CHUNK]
            self.send("printf '%%s' '%s' >> %s/payload.b64\n" % (piece, REMOTE_ROOT))
        self.drain(0.6)
        text, code = self.run(
            "base64 -d %s/payload.b64 | tar xzf - -C %s && rm -f %s/payload.b64 && echo unpacked"
            % (REMOTE_ROOT, REMOTE_ROOT, REMOTE_ROOT),
            timeout=120,
            echo=False,
        )
        if "unpacked" not in text:
            sys.stderr.write(text)
            raise SystemExit("unpack failed")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--command", default="bash scripts/remote_run.sh")
    parser.add_argument("--capture", default=None)
    arguments = parser.parse_args()
    credentials = load_credentials()
    archive = build_archive()
    session = Session(credentials["url"])
    transcript = []
    try:
        sys.stdout.write("upload %.1f KiB\n" % (len(archive) / 1024.0))
        sys.stdout.flush()
        session.upload(archive)
        script = "cd %s && %s" % (REMOTE_ROOT, arguments.command)
        text, code = session.run(script, timeout=5400, echo=True)
        transcript.append(text)
        sys.stdout.write("\nremote exit code %s\n" % code)
        sys.stdout.flush()
        if code != "0":
            return 1
    finally:
        session.socket.close()
        if arguments.capture is not None:
            with open(arguments.capture, "w", encoding="utf-8") as handle:
                handle.write("".join(transcript))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

