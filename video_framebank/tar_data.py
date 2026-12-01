"""Read SA-1B and SA-V straight from their downloaded tar files (scratch has a per-user file-count limit, so the data is
kept as a few large files instead of ~1M small ones).

Each tar gets a one-time index (`<tar>.idx.json`: member name -> data offset, size); members are then read with a plain
seek, so random access works from any DataLoader worker.
"""

import io
import json
import os
import tarfile


def tar_index(path):
    idx_path = path + ".idx.json"
    if os.path.exists(idx_path):
        return json.load(open(idx_path))
    idx = {}
    with tarfile.open(path, "r|") as tf:  # stream: one pass, no seeking needed
        for m in tf:
            if m.isfile():
                idx[os.path.basename(m.name)] = (m.offset_data, m.size)
    json.dump(idx, open(idx_path + ".tmp", "w"))
    os.replace(idx_path + ".tmp", idx_path)
    return idx


class TarReader:
    """Random access to the members of several tars; file handles are opened lazily per worker process."""

    def __init__(self, paths):
        self.paths = list(paths)
        self.index = {}
        for i, p in enumerate(self.paths):
            for name, (off, size) in tar_index(p).items():
                self.index[name] = (i, off, size)
        self._fh = {}

    def names(self):
        return self.index.keys()

    def read(self, name):
        i, off, size = self.index[name]
        key = (os.getpid(), i)
        if key not in self._fh:
            self._fh[key] = open(self.paths[i], "rb")
        fh = self._fh[key]
        fh.seek(off)
        return fh.read(size)

    def __getstate__(self):  # do not pickle open files into DataLoader workers
        d = dict(self.__dict__)
        d["_fh"] = {}
        return d


def decode_frames(mp4_bytes, frame_ids):
    """Decode the given 0-based frame numbers from an in-memory mp4 (PyAV), as RGB uint8 arrays.
    Seeks to the keyframe before the first wanted frame instead of decoding from the start of the video."""
    import av

    want, out = set(frame_ids), {}
    with av.open(io.BytesIO(mp4_bytes)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"  # FFmpeg frame threads deadlock inside DataLoader workers (seen in stage B)
        stream.thread_count = 1
        fps = float(stream.average_rate or 24)
        tb = float(stream.time_base)
        t0 = stream.start_time or 0
        first = min(frame_ids)
        if first > 0:
            container.seek(t0 + int(first / fps / tb), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            n = int(round((frame.pts - t0) * tb * fps)) if frame.pts is not None else -1
            if n in want:
                out[n] = frame.to_ndarray(format="rgb24")
                if len(out) == len(want):
                    break
            if n > max(want):
                break
    return [out[i] for i in frame_ids if i in out]
