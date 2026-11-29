"""List Windows camera devices in the order used by the capture backend."""

import re
from threading import Lock


_LOG_LEVEL_LOCK = Lock()
_DIRECTSHOW_DEVICE = re.compile(r'^"(.+)" \((video|audio)\)\s*$')
_ALTERNATIVE_NAME = re.compile(r'^\s*Alternative name "(.+)"\s*$')


def directshow_devices(lines):
    """Convert FFmpeg's listing into device indices without opening a camera."""
    cameras = []
    last_camera = None
    for line in lines.splitlines():
        device = _DIRECTSHOW_DEVICE.fullmatch(line)
        if device:
            last_camera = None
            name, kind = device.groups()
            if kind == "video":
                last_camera = {"index": len(cameras), "name": name, "virtual": False}
                cameras.append(last_camera)
        elif last_camera is not None:
            alternative = _ALTERNATIVE_NAME.fullmatch(line)
            if alternative:
                identifier = alternative[1]
                last_camera.update(id=identifier, virtual=identifier.startswith("@device_sw_"))
                last_camera = None
    return cameras


def list_directshow_cameras():
    import av

    with _LOG_LEVEL_LOCK:
        previous = av.logging.get_level()
        av.logging.set_level(av.logging.INFO)
        try:
            with av.logging.Capture(local=True) as reports:
                try:
                    with av.open("dummy", format="dshow", options={"list_devices": "true"}):
                        pass
                except av.error.ExitError:
                    # DirectShow exits after listing instead of opening the named input.
                    pass
            return directshow_devices("".join(text for _, component, text in reports if component == "dshow"))
        finally:
            av.logging.set_level(previous)
