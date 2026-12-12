"""CPU-only HTTP boundary for the extracted HOMR structural detector.

SPDX-License-Identifier: AGPL-3.0-or-later
"""
from hashlib import sha256
from hmac import compare_digest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

MAX_BYTES = 32 * 1024 * 1024
MAX_PIXELS = 24_000_000
MODEL_SHA256 = '6ed36640db4ef5d223098b6d5efe4eda97c66b24a2c72faab8a018c749003a8d'


class RequestError(Exception):
    def __init__(self, status, code):
        self.status, self.code = status, code


class StructuralService:
    def __init__(self, token, model, detector=None, source_url='', preloader=None):
        if not token or len(token) < 32:
            raise ValueError('A private service credential is required')
        self.token = token
        self.model = Path(model)
        self.detector = detector
        self.source_url = source_url
        self.lock = Lock()
        self.worker_id = uuid4().hex[:12]
        self.calls = 0
        self.model_ready = False
        self.preloader = preloader
        self.preload_seconds = None

    def prepare(self):
        """Load the same pinned session before traffic; never infer a chart."""
        with self.lock:
            if not self.model_ready:
                started=perf_counter()
                if self.preloader is not None:self.preloader(self.model)
                else:
                    from structural.detector import _verify_model
                    from structural.runtime import session_for
                    session_for(_verify_model(self.model))
                self.preload_seconds=round(perf_counter()-started,6)
                self.model_ready=True
        return self.model_ready

    def detect(self, authorization, data, expected_hash=None, *, profile_cpu=False):
        received = perf_counter()
        if not compare_digest(authorization or '', 'Bearer ' + self.token):
            raise RequestError(401, 'unauthorized')
        if not data or len(data) > MAX_BYTES:
            raise RequestError(413, 'invalid_image_size')
        digest = sha256(data).hexdigest()
        if expected_hash and not compare_digest(expected_hash, digest):
            raise RequestError(400, 'image_identity_mismatch')
        try:
            with Image.open(BytesIO(data)) as image:
                if image.format != 'PNG' or image.width * image.height > MAX_PIXELS or max(image.size) > 16000:
                    raise RequestError(400, 'invalid_png')
                image.verify()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise RequestError(400, 'invalid_png') from None
        def invoke(directory):
            path = Path(directory) / 'source.png'
            path.write_bytes(data)  # Exact uploaded PNG, never recompressed or resized here.
            return self.detector(path, model_path=self.model)
        return self._run(digest, invoke, received, profile_cpu)

    def detect_pixels(self, authorization, rgb, digest, *, mask_format='png', profile_cpu=False):
        """Same detection from already-decoded RGB pixels (local process callers only).

        digest is the SHA-256 of the exact raw pixel bytes the caller verified.
        """
        import numpy as np
        received = perf_counter()
        if not compare_digest(authorization or '', 'Bearer ' + self.token):
            raise RequestError(401, 'unauthorized')
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                or rgb.shape[0] * rgb.shape[1] > MAX_PIXELS or max(rgb.shape[:2]) > 16000 or min(rgb.shape[:2]) < 1):
            raise RequestError(400, 'invalid_pixels')
        def invoke(directory):
            return self.detector(Path(directory) / 'source.rgb', model_path=self.model, rgb=rgb,
                                 source_sha256=digest, mask_format=mask_format)
        return self._run(digest, invoke, received, profile_cpu)

    def _run(self, digest, invoke, received, profile_cpu):
        started = perf_counter()
        # The loaded model session is shared; image and geometry results are not cached.
        # Serialise inference per CPU instance; Azure scales independent instances.
        with self.lock:
            acquired = perf_counter()
            first_call = self.calls == 0
            ready_before = self.model_ready
            with TemporaryDirectory(prefix='homr-') as directory:
                if self.detector is None:
                    from structural.detector import detect
                    self.detector = detect
                probe = None
                if profile_cpu:
                    from structural.cpu_profile import CPUProbe
                    try:
                        probe = CPUProbe().start()
                    except Exception:
                        probe = None
                detector_started = perf_counter()
                result = invoke(directory)
                detector_seconds = perf_counter()-detector_started
                cpu_profile = None
                if probe is not None:
                    try:
                        cpu_profile = probe.finish()
                    except Exception:
                        cpu_profile = {'available': False}
                elif profile_cpu:
                    cpu_profile = {'available': False}
            self.calls += 1
            self.model_ready=True
        result = dict(result, source='uploaded-page', source_sha256=digest,
                      runtime='azure-cpu', service_seconds=round(perf_counter()-started, 6),
                      source_url=self.source_url, worker_id=self.worker_id,
                      service_timing=dict(validation_seconds=round(started-received,6),
                          lock_wait_seconds=round(acquired-started,6),
                          detector_seconds=round(detector_seconds,6), first_call=first_call,
                          model_ready_before=ready_before,preload_seconds=self.preload_seconds))
        if cpu_profile is not None:
            result['service_timing']['cpu_profile'] = cpu_profile
        return result
