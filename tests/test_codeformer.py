from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from face_sr.codeformer import (
    CodeFormerEnhancer,
    FACE_SIZE,
    FFHQ_LANDMARKS,
    FIDELITY,
    _build_blend_mask,
    _nms_boxes,
)


def test_missing_face_skips_loading_codeformer():
    pytest.importorskip("cv2")
    enhancer = CodeFormerEnhancer(Path("model.onnx"), Path("detector.onnx"))
    enhancer._face_detector = Mock()
    enhancer._face_detector.detect.return_value = (0, None)
    image = Image.new("RGB", (256, 256))

    assert enhancer.enhance(image, image) is None
    assert enhancer._session is None


@pytest.mark.parametrize("size", [(256, 256), (512, 512), (256, 512)])
def test_codeformer_blends_face_at_original_output_size(size, monkeypatch):
    pytest.importorskip("cv2")
    enhancer = CodeFormerEnhancer(Path("model.onnx"), Path("detector.onnx"))
    enhancer._face_detector = Mock()
    face_detection = np.array([[128, 180, 256, 220, *FFHQ_LANDMARKS.ravel(), .99]], dtype=np.float32)
    enhancer._face_detector.detect.return_value = (1, face_detection)
    base = Image.new("RGB", size, (30, 60, 90))
    seen_fidelities = []

    def predict(aligned, fidelity=FIDELITY):
        seen_fidelities.append(fidelity)
        assert aligned.shape == (FACE_SIZE, FACE_SIZE, 3)
        assert tuple(aligned[0, 0]) == (30, 60, 90)
        restored = np.empty_like(aligned, dtype=np.float32)
        restored[...] = (100, 150, 200)
        return restored

    monkeypatch.setattr(enhancer, "_predict", predict)
    enhanced = enhancer.enhance(base, base)
    assert enhanced.size == base.size
    assert seen_fidelities == [pytest.approx(0.5)]
    assert enhanced.getpixel((size[0] // 2, int(.59 * size[1]))) == (100, 150, 200)
    assert enhanced.getpixel((0, 0)) == base.getpixel((0, 0))


def test_blend_mask_preserves_hairline_and_feathers_edges():
    mask = _build_blend_mask(FACE_SIZE)
    assert mask.shape == (FACE_SIZE, FACE_SIZE)
    assert mask[0, FACE_SIZE // 2] == 0.0
    assert mask[FACE_SIZE // 2, 0] == 0.0
    # Upper crown / hair region is preserved at full weight
    assert mask[30, FACE_SIZE // 2] == pytest.approx(1.0)
    assert mask[FACE_SIZE // 2, FACE_SIZE // 2] == pytest.approx(1.0)


def test_nms_boxes_suppresses_duplicates_and_keeps_distinct_faces():
    boxes = np.array([
        [10, 10, 110, 110],
        [12, 12, 108, 108],
        [300, 10, 400, 110],
    ], dtype=np.float32)
    scores = np.array([0.95, 0.80, 0.90], dtype=np.float32)
    assert _nms_boxes(boxes, scores, iou_threshold=0.4) == [0, 2]


def test_codeformer_custom_fidelity_and_multi_face(monkeypatch):
    pytest.importorskip("cv2")
    enhancer = CodeFormerEnhancer(Path("model.onnx"), Path("detector.onnx"))
    base = Image.new("RGB", (512, 256), (20, 40, 60))
    left_lm = FFHQ_LANDMARKS * 0.4 + np.array([[20.0, 20.0]], dtype=np.float32)
    right_lm = FFHQ_LANDMARKS * 0.4 + np.array([[276.0, 20.0]], dtype=np.float32)
    monkeypatch.setattr(enhancer, "_detect_faces", lambda rgb: [left_lm, right_lm])

    seen = []

    def predict(aligned, fidelity=FIDELITY):
        seen.append(fidelity)
        out = np.empty_like(aligned, dtype=np.float32)
        out[...] = (180, 120, 90)
        return out

    monkeypatch.setattr(enhancer, "_predict", predict)
    result = enhancer.enhance(base, base, fidelity=0.35)
    assert result is not None
    assert len(seen) == 2 and all(v == pytest.approx(0.35) for v in seen)
    assert result.getpixel((120, 140)) == (180, 120, 90)
    assert result.getpixel((376, 140)) == (180, 120, 90)
