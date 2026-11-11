"""Video files through FFmpeg and camera devices through V4L2."""
import subprocess
import time
import threading
from pathlib import Path

import cv2

from .configuration import source_type


class InputSource:
    def __init__(self, config, root):
        self.kind = source_type(config)
        self.live = self.kind == 'camera'
        self.config = config
        self.opened_at = time.perf_counter()
        self.cap = None
        self._state_lock = threading.Lock()
        self._reading = False
        self._closing = False
        self.rejected_properties = []
        value = config['input']
        if self.live:
            if isinstance(value, int) or value.isdigit():
                value = f'/dev/video{int(value)}'
            self.location = str(Path(value).expanduser())
            if not Path(self.location).exists():
                raise RuntimeError(f'找不到摄像头：{self.location}')
            # Refuse a device already opened by another program, never stop its owner.
            try:
                owner = subprocess.run(['fuser', self.location], capture_output=True, text=True,
                                       timeout=3, check=False)
                if owner.returncode == 0 and owner.stdout.strip():
                    raise RuntimeError(f'摄像头 {self.location} 正被进程 {owner.stdout.strip()} 占用，请等其退出')
            except FileNotFoundError:
                pass
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f'检查摄像头占用超时：{self.location}') from exc
            self.cap = cv2.VideoCapture(self.location, cv2.CAP_V4L2)
        else:
            self.location = str((Path(root)/Path(str(value)).expanduser()).resolve())
            if not Path(self.location).is_file():
                raise RuntimeError(f'找不到视频文件：{self.location}')
            self.cap = cv2.VideoCapture(self.location, cv2.CAP_FFMPEG)
        try:
            if not self.cap.isOpened():
                raise RuntimeError(f'无法打开{self.kind}输入：{self.location}')
            if self.live:
                properties = []
                if config['camera_fourcc']:
                    properties.append(('camera_fourcc', cv2.CAP_PROP_FOURCC,
                                       cv2.VideoWriter_fourcc(*config['camera_fourcc'])))
                properties.extend([('width', cv2.CAP_PROP_FRAME_WIDTH, config['width']),
                                   ('height', cv2.CAP_PROP_FRAME_HEIGHT, config['height']),
                                   ('fps', cv2.CAP_PROP_FPS, config['fps']),
                                   ('camera_buffer_size', cv2.CAP_PROP_BUFFERSIZE, config['camera_buffer_size'])])
                for name, prop, requested in properties:
                    if not self.cap.set(prop, requested):
                        self.rejected_properties.append(name)
            elif config['start_frame'] and not self.cap.set(cv2.CAP_PROP_POS_FRAMES, config['start_frame']):
                raise RuntimeError('视频无法跳转到 start_frame 指定帧')
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if self.width <= 0 or self.height <= 0:
                raise RuntimeError('输入未返回有效画面尺寸')
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.frame_count = None if self.live else int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            code = int(self.cap.get(cv2.CAP_PROP_FOURCC))
            self.fourcc = ''.join(chr((code >> (8*i)) & 0xff) for i in range(4)).strip('\x00')
        except Exception:
            self.close()
            raise

    def read(self):
        with self._state_lock:
            if self._closing or self.cap is None:
                return False, None
            self._reading = True
            capture = self.cap
        try:
            return capture.read()
        finally:
            with self._state_lock:
                self._reading = False
                if self._closing:
                    self._release()


    def timestamp_ms(self):
        if self.live:
            return (time.perf_counter()-self.opened_at)*1000
        return self.cap.get(cv2.CAP_PROP_POS_MSEC)

    def _release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def close(self):
        # Never release a V4L2 handle concurrently with its native read().
        with self._state_lock:
            self._closing = True
            if not self._reading:
                self._release()


    def metadata(self):
        return dict(type=self.kind, input=self.location, width=self.width, height=self.height,
                    negotiated_fps=self.fps, fourcc=self.fourcc,
                    frame_count=self.frame_count, rejected_properties=self.rejected_properties,
                    timestamp_basis='capture_monotonic' if self.live else 'video_pts')
