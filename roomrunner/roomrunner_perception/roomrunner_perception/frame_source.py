"""One fresh picture from the overhead camera: a USB camera or a phone streaming over Wi-Fi (no ROS).

    frame = read_frame(device, width, height)        # BGR image (numpy), or None if no picture came

device (overhead_camera.yaml):
    "0", "2", ...                   a USB camera: /dev/video number (as before)
    "http://192.168.1.23:8080"      a phone running the IP Webcam app (Android): its /shot.jpg is fetched, a
                                    new still picture taken at the moment of the request (no stale frames
                                    from a video buffer). A full URL ending in .jpg is used as it is.
The phone's picture size is set in the app (Video resolution); width and height are only used for USB.
"""
import urllib.request

import cv2
import numpy as np


def is_url(device):
    return str(device).startswith(("http://", "https://"))


def snapshot_url(device):
    device = str(device).rstrip("/")
    return device if device.endswith(".jpg") else device + "/shot.jpg"


def read_frame(device, width=1920, height=1080, warmup=5, timeout=5.0):
    if is_url(device):
        try:
            with urllib.request.urlopen(snapshot_url(device), timeout=timeout) as reply:
                data = np.frombuffer(reply.read(), np.uint8)
        except OSError:
            return None
        if data.size == 0:             # the app answers with nothing while it (re)starts its camera
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)   # None if the bytes are not a picture
    camera = cv2.VideoCapture(int(device))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok, frame = False, None
    for _ in range(warmup):            # let auto-exposure settle
        ok, frame = camera.read()
    camera.release()
    return frame if ok else None
