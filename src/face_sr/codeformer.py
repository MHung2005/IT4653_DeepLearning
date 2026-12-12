"""Optional CodeFormer pass with RetinaFace 10G alignment for the portrait demo."""

from importlib.util import find_spec
import logging
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps


DEFAULT_MODEL = Path("runs/demo_models/codeformer.onnx")
DEFAULT_DETECTOR = Path("runs/demo_models/retinaface_10g.onnx")
LEGACY_YUNET_DETECTOR = Path("runs/demo_models/face_detection_yunet_2023mar.onnx")
FACE_SIZE = 512
DETECTOR_SIZE = 640
FIDELITY = 0.5
DETECTION_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
LOGGER = logging.getLogger(__name__)

# Official CodeFormer / facexlib five-point FFHQ template (512x512).
FFHQ_LANDMARKS = np.array([
    [192.98138, 239.94708],
    [318.90277, 240.19360],
    [256.63416, 314.01935],
    [201.26117, 371.41043],
    [313.08905, 371.15118],
], dtype=np.float32)


def _build_blend_mask(
    size: int = FACE_SIZE,
    *,
    margin_top: float = 18.0,
    margin_side: float = 36.0,
    margin_bottom: float = 32.0,
) -> np.ndarray:
    """Build a soft-feathered square mask covering face, hair, and upper neck."""
    yy, xx = np.ogrid[:size, :size]
    left = xx / margin_side
    right = (size - 1 - xx) / margin_side
    top = yy / margin_top
    bottom = (size - 1 - yy) / margin_bottom
    alpha = np.clip(np.minimum(np.minimum(left, right), np.minimum(top, bottom)), 0.0, 1.0)
    return (alpha * alpha * (3.0 - 2.0 * alpha)).astype(np.float32)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Standard greedy non-maximum suppression for [x1, y1, x2, y2] boxes."""
    if len(scores) == 0:
        return []
    order = scores.argsort()[::-1]
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[idx, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[idx, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[idx, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[idx, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[rest] - inter + 1e-6
        order = rest[(inter / union) <= iou_threshold]
    return keep


class CodeFormerEnhancer:
    """Align faces from the input image and blend CodeFormer restorations into an SR base."""

    def __init__(
        self,
        model: Path,
        detector: Path,
        *,
        use_cuda: bool = False,
        fidelity: float = FIDELITY,
    ):
        self.model = model
        self.detector = detector
        self.use_cuda = use_cuda
        self.fidelity = float(np.clip(fidelity, 0.0, 1.0))
        self._session = None
        self._detector_session = None
        self._face_detector = None
        self._lock = Lock()
        self._mask = _build_blend_mask(FACE_SIZE)

    def _resolve_detector_path(self) -> Path | None:
        if self.detector.is_file():
            return self.detector
        if self.detector == DEFAULT_DETECTOR and LEGACY_YUNET_DETECTOR.is_file():
            return LEGACY_YUNET_DETECTOR
        return None

    @property
    def available(self) -> bool:
        return (
            self.model.is_file()
            and self._resolve_detector_path() is not None
            and find_spec("cv2") is not None
            and find_spec("onnxruntime") is not None
        )

    def _ort_providers(self) -> list[str]:
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if self.use_cuda and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        return providers

    def _create_ort_session(self, model_path: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        return ort.InferenceSession(str(model_path), sess_options=options, providers=self._ort_providers())

    def _predict(self, rgb: np.ndarray, fidelity: float = FIDELITY) -> np.ndarray:
        if self._session is None:
            self._session = self._create_ort_session(self.model)
            LOGGER.info("CodeFormer providers: %s", self._session.get_providers())

        weight = float(np.clip(fidelity, 0.0, 1.0))
        image = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 127.5 - 1.0
        feed = {"input": image, "weight": np.array(weight, dtype=np.float64)}
        output = self._session.run([self._session.get_outputs()[0].name], feed)[0]
        if output.shape != (1, 3, FACE_SIZE, FACE_SIZE) or not np.isfinite(output).all():
            raise RuntimeError("CodeFormer returned an invalid image")
        return (output[0].transpose(1, 2, 0).clip(-1.0, 1.0) + 1.0) * 127.5

    def _run_retinaface_once(self, rgb: np.ndarray, score_threshold: float) -> list[np.ndarray]:
        import cv2

        h, w = rgb.shape[:2]
        scale = min(DETECTOR_SIZE / w, DETECTOR_SIZE / h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
        canvas = np.zeros((DETECTOR_SIZE, DETECTOR_SIZE, 3), dtype=np.uint8)
        canvas[:nh, :nw] = resized

        blob = ((canvas.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
        input_name = self._detector_session.get_inputs()[0].name
        outputs = self._detector_session.run(None, {input_name: blob})

        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_kps: list[np.ndarray] = []
        for idx, stride in enumerate((8, 16, 32)):
            scores = outputs[idx].reshape(-1)
            mask = scores >= score_threshold
            if not np.any(mask):
                continue
            fh, fw = DETECTOR_SIZE // stride, DETECTOR_SIZE // stride
            centers = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32) * stride
            centers = np.repeat(centers.reshape(-1, 2), 2, axis=0)[mask]
            bboxes = outputs[idx + 3][mask] * stride
            kpss = outputs[idx + 6][mask] * stride

            x1y1 = centers - bboxes[:, :2]
            x2y2 = centers + bboxes[:, 2:4]
            boxes = np.concatenate([x1y1, x2y2], axis=1) / scale
            kps = (centers[:, None, :] + kpss.reshape(-1, 5, 2)) / scale

            all_boxes.append(boxes)
            all_scores.append(scores[mask])
            all_kps.append(kps)

        if not all_scores:
            return []

        boxes_cat = np.concatenate(all_boxes, axis=0)
        scores_cat = np.concatenate(all_scores, axis=0)
        kps_cat = np.concatenate(all_kps, axis=0)
        keep = _nms_boxes(boxes_cat, scores_cat, NMS_THRESHOLD)
        return [kps_cat[i].astype(np.float32) for i in keep]

    def _detect_retinaface(self, rgb: np.ndarray, detector_path: Path) -> list[np.ndarray]:
        import cv2

        if self._detector_session is None:
            self._detector_session = self._create_ort_session(detector_path)
            LOGGER.info("RetinaFace providers: %s", self._detector_session.get_providers())

        landmarks_list = self._run_retinaface_once(rgb, DETECTION_THRESHOLD)
        if landmarks_list:
            return landmarks_list

        # Tight face crops (e.g. 64x64) benefit from replicate border padding for detection.
        ph = max(16, int(round(rgb.shape[0] * 0.25)))
        pw = max(16, int(round(rgb.shape[1] * 0.25)))
        padded = cv2.copyMakeBorder(rgb, ph, ph, pw, pw, cv2.BORDER_REPLICATE)
        padded_landmarks = self._run_retinaface_once(padded, DETECTION_THRESHOLD)
        offset = np.array([[pw, ph]], dtype=np.float32)
        return [lm - offset for lm in padded_landmarks]

    def _detect_yunet(self, rgb: np.ndarray, detector_path: Path | None) -> list[np.ndarray]:
        import cv2

        frame = ImageOps.contain(Image.fromarray(rgb), (FACE_SIZE, FACE_SIZE), Image.Resampling.BICUBIC)
        fw, fh = frame.size
        left, top = (FACE_SIZE - fw) // 2, (FACE_SIZE - fh) // 2
        padded = cv2.copyMakeBorder(
            np.asarray(frame), top, FACE_SIZE - fh - top, left, FACE_SIZE - fw - left,
            cv2.BORDER_REPLICATE,
        )
        if self._face_detector is None:
            if detector_path is None:
                return []
            self._face_detector = cv2.FaceDetectorYN.create(
                str(detector_path), "", (FACE_SIZE, FACE_SIZE), score_threshold=0.8,
            )
        _, detections = self._face_detector.detect(cv2.cvtColor(padded, cv2.COLOR_RGB2BGR))
        if detections is None or len(detections) == 0:
            return []

        src_h, src_w = rgb.shape[:2]
        scale_x, scale_y = src_w / fw, src_h / fh
        centres = detections[:, :2] + detections[:, 2:4] / 2.0
        index = int(np.argmin(np.square(centres - FACE_SIZE / 2.0).sum(axis=1)))
        lm = detections[index, 4:14].reshape(5, 2).astype(np.float32)
        lm[:, 0] = (lm[:, 0] - left) * scale_x
        lm[:, 1] = (lm[:, 1] - top) * scale_y
        return [lm]

    def _detect_faces(self, rgb: np.ndarray) -> list[np.ndarray]:
        if self._face_detector is not None:
            return self._detect_yunet(rgb, None)
        detector_path = self._resolve_detector_path()
        if detector_path is None:
            return []
        if "yunet" in detector_path.name.lower():
            return self._detect_yunet(rgb, detector_path)
        return self._detect_retinaface(rgb, detector_path)

    def enhance(
        self,
        preview: Image.Image,
        base: Image.Image,
        *,
        fidelity: float | None = None,
    ) -> Image.Image | None:
        """Detect faces from preview, restore with CodeFormer, and blend onto base."""
        import cv2

        src_rgb = np.asarray(preview.convert("RGB"))
        src_h, src_w = src_rgb.shape[:2]
        weight = self.fidelity if fidelity is None else float(np.clip(fidelity, 0.0, 1.0))

        with self._lock:
            landmarks_list = self._detect_faces(src_rgb)
            if not landmarks_list:
                return None

            blended = np.asarray(base.convert("RGB"), dtype=np.float32)
            base_w, base_h = base.size
            scale_xy = np.array([base_w / src_w, base_h / src_h], dtype=np.float64)
            restored_any = False

            for landmarks in landmarks_list:
                matrix, _ = cv2.estimateAffinePartial2D(
                    landmarks.astype(np.float32), FFHQ_LANDMARKS, method=cv2.LMEDS,
                )
                if matrix is None or not np.isfinite(matrix).all():
                    continue

                aligned = cv2.warpAffine(
                    src_rgb, matrix, (FACE_SIZE, FACE_SIZE),
                    flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
                )
                face = self._predict(aligned, fidelity=weight)

                inverse = cv2.invertAffineTransform(matrix)
                inverse *= scale_xy[:, None]
                opacity = cv2.warpAffine(self._mask, inverse, (base_w, base_h), flags=cv2.INTER_LINEAR)[..., None]
                layer = cv2.warpAffine(
                    face * self._mask[..., None], inverse, (base_w, base_h), flags=cv2.INTER_LINEAR,
                )
                blended = blended * (1.0 - opacity) + layer
                restored_any = True

        if not restored_any:
            return None
        return Image.fromarray(np.rint(blended).clip(0, 255).astype(np.uint8))
