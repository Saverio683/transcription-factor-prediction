"""Read selected ZIP members through size-bounded HTTP range requests."""
from io import SEEK_CUR, SEEK_END, SEEK_SET
import re
from typing import Callable
from urllib.request import Request, urlopen


class RemoteZipReader:
    """Expose a seekable read interface without downloading the whole archive."""

    def __init__(self, url: Callable[[], str], max_transfer: int) -> None:
        self.url = url
        self.max_transfer = max_transfer
        self.transferred = 0
        self.position = 0
        _, self.size = self._fetch(0, 0)

    def _fetch(self, start: int, end: int) -> tuple:
        size = end - start + 1
        if self.transferred + size > self.max_transfer:
            raise ValueError("Requested ZIP ranges exceed the transfer budget")
        request = Request(self.url(), headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=30) as response:
            content_range = response.headers.get("Content-Range", "")
            match = re.fullmatch(rf"bytes {start}-{end}/(\d+)", content_range)
            if response.status != 206 or not match:
                raise OSError("Figshare did not return the requested byte range")
            data = response.read(size + 1)
        if len(data) != size:
            raise OSError("Incomplete ZIP range response")
        self.transferred += size
        return data, int(match[1])

    def tell(self) -> int:
        """Return the current position in the archive."""
        return self.position

    def seekable(self) -> bool:
        """Declare support for random access."""
        return True

    def seek(self, offset: int, whence: int = SEEK_SET) -> int:
        """Move the virtual cursor without transferring bytes."""
        start = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: self.size}[whence]
        if start + offset < 0:
            raise OSError("Invalid ZIP seek")
        self.position = start + offset
        return self.position

    def read(self, size: int = -1) -> bytes:
        """Fetch only the requested bytes through the current archive end."""
        end = self.size if size < 0 else min(self.position + size, self.size)
        if end <= self.position:
            return b""
        data, total = self._fetch(self.position, end - 1)
        if total != self.size:
            raise OSError("Archive size changed across HTTP requests")
        self.position = end
        return data
