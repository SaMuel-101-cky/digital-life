from io import BytesIO
import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np

from workbench import app


def png(image):
    stream = BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


class SceneTests(unittest.TestCase):
    def test_invalid_inputs(self):
        for raw in (b"", b"bad", bytes(app.PHOTO_LIMIT + 1),
                    png(Image.new("RGB", (16, 32))),
                    png(Image.new("RGBA", (80, 80)))):
            with self.subTest(length=len(raw)), self.assertRaises(ValueError):
                app.cutout_png(raw)

    def test_transparent_portrait_preserves_color_and_soft_edges_without_model(self):
        image = Image.new("RGBA", (80, 80))
        image.paste((180, 25, 5, 200), (10, 10, 70, 80))
        with patch.object(app.cv2.dnn, "readNetFromONNX") as load:
            output = Image.open(BytesIO(app.cutout_png(png(image))))
            load.assert_not_called()
        np.testing.assert_array_equal(np.asarray(output), np.asarray(image))

    def test_opaque_photo_requires_weights(self):
        with patch.object(app, "MATTE_MODEL", app.ROOT / "missing-scene-model.onnx"):
            with self.assertRaisesRegex(ValueError, "modnet"):
                app.cutout_png(png(Image.new("RGB", (64, 64))))

    @unittest.skipUnless(app.MATTE_MODEL.is_file(), "Local MODNet weights unavailable")
    def test_real_portraits(self):
        for demo in ("P1", "P2"):
            paths = app.resolve_demo_paths(demo)
            if not paths:
                self.skipTest("Local examples unavailable")
            raw = paths[0].read_bytes()
            result = Image.open(BytesIO(app.cutout_png(raw)))
            alpha = np.asarray(result)[:, :, 3]
            h, w = alpha.shape
            self.assertLess(alpha[0, 0], 30)
            self.assertGreater(alpha[h // 2, w // 2], 225)
            np.testing.assert_array_equal(np.asarray(result)[:, :, :3],
                                          np.asarray(Image.open(BytesIO(raw)).convert("RGB")))
