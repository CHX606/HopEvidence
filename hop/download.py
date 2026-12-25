"""只下载作者公开的文本文件。逐一校验长度与 SHA-256，保留不匹配的本地文件。"""

import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
DATA = HOME / "data"
LOCAL = HOME / "local"


def check(data: bytes, size: int, digest: str) -> bool:
    return len(data) == size and hashlib.sha256(data).hexdigest() == digest


def download(file: str, size: int, url: str, sha256: str) -> None:
    target = DATA / file
    if target.exists():
        if not check(target.read_bytes(), size, sha256):
            raise ValueError(f"{target} 与上游数据不一致。请先自行移出该文件。")
        print("已核对", file, flush=True)
        return
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read(size + 1)
    if not check(payload, size, sha256):
        raise ValueError(f"{file} 下载不完整或版本有变，请检查源文件。")
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("xb") as stream:
        stream.write(payload)
    print("已下载", file, flush=True)


def main() -> None:
    entries = json.loads((HOME / "metaqa.json").read_text(encoding="utf8"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(download, **entry) for entry in entries]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
