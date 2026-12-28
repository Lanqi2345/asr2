"""Verify and unpack original Zenodo ADD 2023 Track 2 archives into separate splits."""
import argparse
import hashlib
import io
from pathlib import Path
import shutil
import tarfile
import tempfile


DATA = Path(__file__).resolve().parents[1] / "data/add2023"
CHECKS = {
    "train": ["496c5ca3aa0c7796d8d787c59fb0b83c", "14c3b5d9c609d2b429c3043947c40cbe",
              "0c86dc203f8da2faa2afeb81f96e295e"],
    "dev": ["1ce04370047e79158959a3ac85a75a80"],
    "test": ["48606a3b68b2074948f9f8cebf18dda6", "ad302b60b75f455839b3349397ec9e4e",
             "4c8bedc26943656dcd13712932b1efe7"],
}


class Parts(io.RawIOBase):
    """Stream split archives without writing an extra multi-GB combined file."""
    def __init__(self, paths):
        self.paths = iter(paths)
        self.part = None

    def readable(self):
        return True

    def readinto(self, buf):
        while True:
            if self.part is None:
                path = next(self.paths, None)
                if path is None:
                    return 0
                self.part = path.open("rb")
            n = self.part.readinto(buf)
            if n:
                return n
            self.part.close()
            self.part = None

    def close(self):
        if self.part:
            self.part.close()
        super().close()


def unpack(folder, split):
    dest = DATA / split
    if dest.exists():
        print("已存在，跳过解压", dest)
        return
    paths = []
    for i, expected in enumerate(CHECKS[split]):
        path = folder / (f"track2-{split}.tar.gz" + ("" if split == "dev" else f".{i:02d}"))
        print("校验", path, flush=True)
        md5 = hashlib.md5(usedforsecurity=False)
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(2**20), b""):
                md5.update(chunk)
        if md5.hexdigest() != expected:
            raise ValueError(f"与 Zenodo 校验值不符，请重新下载 {path}")
        paths.append(path)
    DATA.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        base = Path(tmp) / split
        base.mkdir()
        count = 0
        with io.BufferedReader(Parts(paths)) as stream, tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for entry in tar:
                if not entry.isfile():
                    continue
                target = (base / entry.name).resolve()
                if not target.is_relative_to(base.resolve()) or ":" in entry.name:
                    raise ValueError(f"非法路径 {entry.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(entry) as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
                if target.suffix.lower() in (".wav", ".flac"):
                    count += 1
                else:
                    print("附带文件", target.relative_to(base))
        if not count:
            raise ValueError("没有找到录音，请检查压缩包")
        base.rename(dest)
        print(split, count, "条音频", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="下载文件所在目录")
    parser.add_argument("--splits", nargs="+", choices=CHECKS, default=["train", "dev"])
    args = parser.parse_args()
    for name in args.splits:
        unpack(args.folder, name)
