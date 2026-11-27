"""Read a versioned H5AD with cached, bounded HTTP Range requests."""

import io
import os
from pathlib import Path
import subprocess


class RangeFile(io.RawIOBase):
    def __init__(self, url, size, cache_dir, page_size=1024 * 1024):
        super().__init__()
        self.url = url
        self.size = size
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.page_size = page_size
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_CUR:
            offset += self.position
        elif whence == os.SEEK_END:
            offset += self.size
        elif whence != os.SEEK_SET:
            raise ValueError(f"Unknown seek mode {whence}")
        if offset < 0:
            raise ValueError("Cannot seek before the start of the file")
        self.position = offset
        return offset

    def readinto(self, buffer):
        remaining = min(len(buffer), self.size - self.position)
        if remaining <= 0:
            return 0
        copied = 0
        while copied < remaining:
            start = self.position // self.page_size * self.page_size
            page_offset = self.position - start
            length = min(remaining - copied, self.page_size - page_offset)
            with self._get_page(start).open("rb") as page:
                page.seek(page_offset)
                received = page.readinto(memoryview(buffer)[copied : copied + length])
            if received != length:
                raise OSError(f"Short read in cached page at offset {start}")
            self.position += received
            copied += received
        return copied

    def _get_page(self, start):
        stop = min(start + self.page_size, self.size) - 1
        length = stop - start + 1
        cached = self.cache / f"{start}-{stop}.bin"
        if cached.is_file() and cached.stat().st_size == length:
            return cached

        partial = cached.with_suffix(f".{os.getpid()}.part")
        expected_header = f"content-range: bytes {start}-{stop}/{self.size}"
        try:
            result = subprocess.run(
                [
                    "curl", "--fail", "--location", "--silent", "--show-error",
                    "--retry", "2", "--connect-timeout", "12", "--max-time", "22",
                    "--max-filesize", str(length), "--range", f"{start}-{stop}",
                    "--dump-header", "-", "--output", str(partial), self.url,
                ],
                capture_output=True,
                text=True,
                timeout=75,
            )
            if (
                result.returncode
                or expected_header not in result.stdout.lower().splitlines()
                or not partial.is_file()
                or partial.stat().st_size != length
            ):
                raise OSError(
                    f"Invalid response for {self.url}, bytes {start}-{stop}. "
                    f"{result.stderr.strip()}"
                )
            partial.replace(cached)
            return cached
        finally:
            partial.unlink(missing_ok=True)
