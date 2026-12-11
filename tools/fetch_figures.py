import base64
import hashlib
import io
import os
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from molab_job import REMOTE_ROOT, Session, build_archive, load_credentials

PART_SIZE = 32000
LINE = 192
ATTEMPTS = 4


def remote(session, command, timeout=600, echo=False):
    return session.run("cd %s && %s" % (REMOTE_ROOT, command), timeout=timeout, echo=echo)


def payload(text, sentinel, expected, length):
    index = text.rfind(sentinel)
    if index < 0:
        return None
    body = text[index + len(sentinel):]
    cut = body.find("<<<")
    if cut >= 0:
        body = body[:cut]
    lines = ["".join(character for character in line if character in
                     "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
             for line in body.splitlines()]
    lines = [line for line in lines if line]
    full = [line for line in lines if len(line) == LINE and "=" not in line]
    tail = [line for line in lines if 0 < len(line) <= LINE and "=" in line]
    if len(full) < expected[0] or (expected[1] and not tail):
        return None
    encoded = "".join(full[:expected[0]] + (tail[:1] if expected[1] else []))
    try:
        data = base64.b64decode(encoded, validate=True)
    except Exception:
        return None
    if len(data) != length:
        return None
    return data


def fetch(session, offset, length):
    if length <= 0:
        return b""
    encoded_length = 4 * ((length + 2) // 3)
    full = encoded_length // LINE
    tail = encoded_length - full * LINE
    sentinel = "PART_%d_BEGIN" % offset
    command = ("echo %s; dd if=results/figures.tar.gz bs=1 skip=%d count=%d 2>/dev/null | "
               "base64 -w %d" % (sentinel, offset, length, LINE))
    for _ in range(ATTEMPTS):
        text, code = remote(session, command)
        if code != "0":
            continue
        chunk = payload(text, sentinel, (full, tail > 0), length)
        if chunk is not None:
            return chunk
    if length > 4096:
        half = length // 2
        sys.stdout.write("split part at %d\n" % offset)
        sys.stdout.flush()
        return fetch(session, offset, half) + fetch(session, offset + half, length - half)
    raise SystemExit("part at %d unreadable" % offset)


def main():
    destination = sys.argv[1]
    credentials = load_credentials()
    session = Session(credentials["url"])
    try:
        session.upload(build_archive())
        text, code = remote(session, "python3 scripts/figures.py --bundle results/figures.tar.gz")
        if code != "0":
            print(text[-3000:])
            raise SystemExit("figures failed with %s" % code)
        text, _ = remote(session, "md5sum results/figures.tar.gz; stat -c %s results/figures.tar.gz")
        digest = None
        size = 0
        for line in text.splitlines():
            parts = line.split()
            if len(parts) == 2 and len(parts[0]) == 32:
                digest = parts[0]
            if len(parts) == 1 and parts[0].isdigit():
                size = int(parts[0])
        print("bundle %d bytes md5 %s" % (size, digest))
        data = b""
        offset = 0
        while offset < size:
            length = min(PART_SIZE, size - offset)
            data += fetch(session, offset, length)
            offset += length
            print("assembled %d/%d" % (len(data), size))
        if digest is not None and hashlib.md5(data).hexdigest() != digest:
            raise SystemExit("checksum mismatch")
        os.makedirs(destination, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive.getmembers():
                name = os.path.basename(member.name)
                source = archive.extractfile(member) if name else None
                if source is None:
                    continue
                with open(os.path.join(destination, name), "wb") as handle:
                    handle.write(source.read())
                print("wrote %s" % name)
    finally:
        session.socket.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

