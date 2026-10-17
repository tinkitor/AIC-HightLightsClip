"""Single-video sequential decoding and disk-free scene frame access for SAM2.

Keep the old OpenCV JPEG encoding and PIL preprocessing so that removing the
temporary JPEG files does not also change the model's image inputs.
"""

from __future__ import annotations

from collections import OrderedDict
from io import BytesIO
import operator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from video_highlight.common.exceptions import ArtifactValidationError


class SceneFrames:
    """Only compressed JPEG payloads are retained for the current scene span."""

    def __init__(self, payloads: list[bytes]) -> None:
        if not payloads:
            raise ArtifactValidationError("SAM2 scene contains no frames")
        self.payloads = payloads

    def __len__(self) -> int:
        return len(self.payloads)

    def read_bgr(self, index: int) -> np.ndarray:
        frame = cv2.imdecode(np.frombuffer(self.payloads[index], dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ArtifactValidationError(f"Cannot decode SAM2 scene frame {index}")
        return frame

    def write_bootstrap(self, directory: Path) -> None:
        # The public SAM2 init_state API accepts a path. Supply just frame zero
        # to preserve its initialization and backbone warmup without forking SAM2.
        (directory / "000000.jpg").write_bytes(self.payloads[0])


class SharedVideoDecoder:
    """One capture per video, advanced by absolute frame index without seeking.

    Normal Stage 4 intervals are ordered and disjoint. On an out-of-order retry,
    reopen and decode from zero rather than trusting approximate codec seeking.
    Opening is lazy so empty videos and interval-level error handling stay intact.
    """

    def __init__(self, video_path: Path) -> None:
        self.video_path = Path(video_path)
        self.capture: Any = None
        self.next_frame = 0
        self.stats = {
            "capture_open_count": 0, "grabbed_frames": 0, "read_frames": 0,
            "jpeg_encoded_frames": 0, "bootstrap_jpeg_files_written": 0,
        }

    def _open(self) -> None:
        if self.capture is not None:
            return
        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            capture.release()
            raise ArtifactValidationError(f"OpenCV 无法打开视频: {self.video_path}")
        self.capture = capture
        self.next_frame = 0
        self.stats["capture_open_count"] += 1

    @property
    def fps(self) -> float:
        self._open()
        return float(self.capture.get(cv2.CAP_PROP_FPS))

    def read_scene(self, start: int, end: int) -> SceneFrames:
        if start < 0 or end <= start:
            raise ArtifactValidationError(f"Invalid SAM2 scene interval [{start}, {end})")
        self._open()
        if start < self.next_frame:
            self.close()
            self._open()
        payloads: list[bytes] = []
        try:
            while self.next_frame < start:
                if not self.capture.grab():
                    raise ArtifactValidationError("SAM2 镜头起点前解码结束")
                self.next_frame += 1
                self.stats["grabbed_frames"] += 1
            for frame_index in range(start, end):
                ok, frame = self.capture.read()
                if not ok:
                    raise ArtifactValidationError(f"SAM2 镜头解码在 frame={frame_index} 提前结束")
                self.next_frame += 1
                self.stats["read_frames"] += 1
                # Same default JPEG quality/options as the old cv2.imwrite path.
                ok, encoded = cv2.imencode(".jpg", frame)
                if not ok:
                    raise ArtifactValidationError(f"SAM2 帧编码失败: frame={frame_index}")
                payloads.append(encoded.tobytes())
                self.stats["jpeg_encoded_frames"] += 1
        except Exception:
            # A failed decoder/encoder must not leave a stale cursor for the next
            # interval; Stage 4 still decides whether to fall back or raise.
            self.close()
            raise
        return SceneFrames(payloads)

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.next_frame = 0


class SAM2SceneImages:
    """SAM2's indexable images, with a bounded cache of normalized tensors.

    The public predictor only reads images[frame_idx]. All its tracking state,
    object state and cached backbone features are left untouched.
    """

    def __init__(self, frames: SceneFrames, torch_module: Any, image_size: int,
                 device: Any, offload_video_to_cpu: bool,
                 async_loading_frames: bool = False) -> None:
        self.frames = frames
        self.torch = torch_module
        self.image_size = int(image_size)
        self.storage_device = "cpu" if offload_video_to_cpu else device
        self.async_loading_frames = async_loading_frames
        # The official async loader normalizes float64 on CPU before transfer;
        # its synchronous loader first casts to float32 on the storage device.
        normalize_device = "cpu" if async_loading_frames else self.storage_device
        self.mean = self.torch.tensor((0.485, 0.456, 0.406), dtype=self.torch.float32)[:, None, None].to(normalize_device)
        self.std = self.torch.tensor((0.229, 0.224, 0.225), dtype=self.torch.float32)[:, None, None].to(normalize_device)
        self._cache: OrderedDict[int, Any] = OrderedDict()

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> Any:
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index not in self._cache:
            from PIL import Image

            with Image.open(BytesIO(self.frames.payloads[index])) as image:
                pixels = np.array(image.convert("RGB").resize((self.image_size, self.image_size)))
            # Official synchronous JPEG loading divides uint8 into float64,
            # copies to a float32 CHW buffer, then normalizes on the storage device.
            tensor = self.torch.from_numpy(pixels / 255.0).permute(2, 0, 1)
            if not self.async_loading_frames:
                tensor = tensor.to(dtype=self.torch.float32).contiguous().to(self.storage_device)
            tensor -= self.mean
            tensor /= self.std
            if self.async_loading_frames:
                tensor = tensor.to(self.storage_device)
            self._cache[index] = tensor
            while len(self._cache) > 2:
                self._cache.popitem(last=False)
        self._cache.move_to_end(index)
        return self._cache[index]
