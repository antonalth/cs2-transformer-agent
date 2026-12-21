"""Only read Gamescope. Mirror to the private desktop and publish newest RGB frame."""
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import threading
import time

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

SIZE = 320 * 240 * 3
SEAT = Path('/frames/seat')


def record(sink, stop, name='game.mjpg', limit=4_000_000_000):
    # Separate leaky queue and writer. Record only game frames under a current
    # input lease. The fixed-size header uses the server's monotonic clock.
    path = SEAT/name
    next_frame = 0
    with path.open('wb', buffering=0) as out:
        os.fchmod(out.fileno(),0o640)
        while not stop.is_set():
            sample = sink.emit('try-pull-sample', Gst.SECOND)
            if sample is None:
                continue
            now = time.monotonic_ns()
            if now<next_frame:
                continue
            next_frame = max(now+1,next_frame+16_666_667)
            try:
                ack, token, _, _ = struct.unpack('<qqqq',(SEAT/'ack').read_bytes())
                stamp, active = struct.unpack('<qq',(SEAT/'active').read_bytes())
            except (FileNotFoundError, struct.error):
                continue
            if (not active or active!=token or not 0<=now-ack<100_000_000 or
                    not 0<=now//1_000_000-stamp<80 or out.tell()>=limit):
                continue
            buf = sample.get_buffer()
            data = buf.extract_dup(0,buf.get_size())
            out.write(struct.pack('<QI',now,len(data))+data)


def source():
    for _ in range(120):
        nodes = json.loads(subprocess.check_output(["pw-dump"]))
        for node in nodes:
            if node["type"] != "PipeWire:Interface:Node":
                continue
            props = node["info"]["props"]
            if props.get("node.name") == "gamescope" and props.get("media.class") == "Video/Source":
                return node["id"]
        time.sleep(0.25)
    raise RuntimeError("Gamescope PipeWire node missing")


def main():
    Gst.init(None)
    node = source()
    height = int(os.getenv("ARENA_HEIGHT", "480"))
    width = height * 4 // 3
    enabled = (SEAT/'record').is_file() and (SEAT/'record').read_text().strip()=='1'
    branch = """
        out. ! queue leaky=downstream max-size-buffers=2 !
            videorate drop-only=true max-rate=60 ! videoconvert ! video/x-raw,format=I420 ! jpegenc quality=90 !
            appsink name=footage sync=false max-buffers=2 drop=true
    """ if enabled else ""
    graph = Gst.parse_launch(f"""
        pipewiresrc path={node} do-timestamp=true !
        video/x-raw,format=BGRx,width={width},height={height} ! tee name=out
        out. ! queue leaky=downstream max-size-buffers=1 !
            videoconvertscale ! video/x-raw,format=RGB,width=320,height=240 !
            appsink name=frames sync=false max-buffers=1 drop=true
        out. ! queue leaky=downstream max-size-buffers=1 !
            videorate drop-only=true max-rate=16 ! videoscale ! video/x-raw,width=960,height=720 !
            ximagesink display=:7 sync=false
        {branch}
    """)
    frames = graph.get_by_name("frames")
    path = Path("/frames/game.rgb")
    # Keep one shared mapping. Readers retry if the timestamp changes during copy.
    # Never truncate a mapping under the GPU reader when relaunching the game.
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o640)
    with os.fdopen(fd, "r+b") as f:
        os.fchmod(fd, 0o640)
        if os.fstat(fd).st_size != 8 + SIZE:
            f.truncate(8 + SIZE)
        shared = mmap.mmap(fd, 0)
    graph.set_state(Gst.State.PLAYING)
    if enabled:
        stop = threading.Event()
        writer = threading.Thread(target=record,args=(graph.get_by_name('footage'),stop),daemon=True)
        writer.start()
    count = 0
    start = time.monotonic()
    try:
        while True:
            sample = frames.emit("try-pull-sample", 2 * Gst.SECOND)
            if sample is None:
                message = graph.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if message is None:  # Shader compilation can take longer than a frame timeout.
                    continue
                if message.type == Gst.MessageType.ERROR:
                    raise RuntimeError(message.parse_error())
                break
            buf = sample.get_buffer()
            if buf.get_size() != SIZE:
                raise RuntimeError("Unexpected RGB stride")
            now = time.monotonic_ns()
            shared[:8] = bytes(8)
            shared[8:] = buf.extract_dup(0, SIZE)
            shared[:8] = struct.pack("<Q", now)
            count += 1
            if count == 128:
                print(f"Gamescope capture {count/(time.monotonic() - start):.1f} fps", flush=True)
                count, start = 0, time.monotonic()
    finally:
        shared[:8] = bytes(8)
        shared.close()
        if enabled:
            stop.set()
            writer.join(2)
        graph.set_state(Gst.State.NULL)


if __name__ == "__main__":
    main()
