#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from threading import Event, Thread

import numpy as np
import pytest

pytest.importorskip("zmq")

from lerobot.cameras.zmq import ZMQCamera, ZMQCameraConfig
from lerobot.cameras.zmq.image_server import encode_image


@pytest.mark.parametrize(("color_mode", "expected"), [("rgb", (255, 0, 0)), ("bgr", (0, 0, 255))])
def test_read_latest_follows_color_mode(color_mode, expected):
    import zmq

    red_rgb = np.full((16, 16, 3), (255, 0, 0), dtype=np.uint8)
    message = {"images": {"zmq_camera": encode_image(red_rgb)}}

    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.LINGER, 0)
    port = publisher.bind_to_random_port("tcp://127.0.0.1")
    stop_event = Event()

    def publish():
        while not stop_event.is_set():
            publisher.send_json(message)
            stop_event.wait(0.01)

    thread = Thread(target=publish, daemon=True)
    thread.start()
    camera = ZMQCamera(ZMQCameraConfig(server_address="127.0.0.1", port=port, color_mode=color_mode))
    try:
        camera.connect()
        frame = camera.read_latest()
    finally:
        if camera.is_connected:
            camera.disconnect()
        stop_event.set()
        thread.join()
        publisher.close()
        context.term()

    # JPEG is lossy, so allow a few levels of error.
    np.testing.assert_allclose(frame[8, 8], expected, atol=5)
