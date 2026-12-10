"""The overhead frame from a phone over HTTP (IP Webcam's /shot.jpg), tested with a local web server."""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np

from roomrunner_perception.frame_source import is_url, read_frame, snapshot_url

PICTURE = np.zeros((48, 64, 3), np.uint8)
PICTURE[:, 32:] = (0, 0, 255)                       # right half red (BGR)


class Phone(BaseHTTPRequestHandler):
    body = None                                      # None: a JPEG of PICTURE; else these bytes

    def do_GET(self):
        if self.path != "/shot.jpg":
            self.send_error(404)
            return
        data = cv2.imencode(".jpg", PICTURE)[1].tobytes() if self.body is None else self.body
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_urls():
    assert is_url("http://192.168.1.23:8080") and not is_url("0")
    assert snapshot_url("http://192.168.1.23:8080/") == "http://192.168.1.23:8080/shot.jpg"
    assert snapshot_url("http://phone/photo.jpg") == "http://phone/photo.jpg"


def test_a_picture_from_the_phone():
    server = HTTPServer(("127.0.0.1", 0), Phone)
    threading.Thread(target=server.handle_request, daemon=True).start()
    frame = read_frame(f"http://127.0.0.1:{server.server_port}")
    server.server_close()
    assert frame.shape == (48, 64, 3)
    assert frame[24, 50, 2] > 200 and frame[24, 10, 2] < 50      # the red half is where it should be


def test_no_phone_gives_none():
    assert read_frame("http://127.0.0.1:9", timeout=1.0) is None


def test_an_empty_or_broken_reply_gives_none():
    """While the app restarts its camera it can answer with nothing; that is no picture, not a crash."""
    for body in (b"", b"not a jpeg"):
        Phone.body = body
        server = HTTPServer(("127.0.0.1", 0), Phone)
        threading.Thread(target=server.handle_request, daemon=True).start()
        assert read_frame(f"http://127.0.0.1:{server.server_port}") is None
        server.server_close()
    Phone.body = None
