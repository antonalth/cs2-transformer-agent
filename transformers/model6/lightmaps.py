"""Area downsample Source 2 Viewer lighting to the cs2.c v3 map format."""
from pathlib import Path
import sys

import av
import numpy as np
from PIL import Image


def convert(source, dest):
    dest.mkdir(exist_ok=True, parents=True)
    decoder = av.CodecContext.create("exr", "r")
    frame, = decoder.decode(av.Packet((source / "irradiance.exr").read_bytes()))
    if frame.format.name not in ("gbrapf32le", "gbrpf32le", "gbrapf16le", "gbrpf16le"):
        raise ValueError(f"Unexpected EXR format {frame.format.name}")
    size = 2048
    dtype = np.dtype("<f2" if "f16" in frame.format.name else "<f4")
    w, h = frame.width, frame.height
    if w % size or h % size:
        raise ValueError(f"Unexpected EXR size {w}x{h}")
    out = np.ones((size, size, 4), dtype="<f2")
    for i, index in enumerate((2, 0, 1, 3)[:len(frame.planes)]):
        p = frame.planes[index]
        values = np.frombuffer(p, dtype).reshape(-1, p.line_size // dtype.itemsize)[:h, :w]
        out[:, :, i] = values.reshape(size, h//size, size, w//size).mean((1, 3), dtype=np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Invalid HDR data")
    out.tofile(dest / "irradiance_2048.f16")
    with Image.open(source / "direct_light_shadows.png") as img:
        if img.size != (w, h) or img.mode != "RGBA":
            raise ValueError("Unexpected shadow format")
        # Each channel is a separate shadow mask, including alpha.
        shadow = np.asarray(img).reshape(size, h//size, size, w//size, 4).mean((1, 3), dtype=np.float32)
        shadow.round().astype(np.uint8).tofile(dest / "direct_shadows_2048.rgba8")


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
