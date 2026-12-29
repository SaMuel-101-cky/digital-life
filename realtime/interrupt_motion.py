"""Consumer-side inhale on a speech cut. All timing is in displayed frames."""
import math


class InterruptMotion:
    def __init__(self, fps, strength=1.0):
        self.strength = max(0.0, min(2.0, strength))
        self.rise = max(1, round(0.20 * fps))
        self.duration = self.rise + max(1, round(0.36 * fps))
        self.step = self.duration
        self.last_cut = None
        self.last_speech = None
        self.count = 0
        self.lift = 0.0
        self.clip = []
        self.clip_index = None
        self.pose_map = None
        self.region = None

    @staticmethod
    def _region(frame, box):
        """Feather inside the face and central chest, never across the frame edge."""
        if box is None:
            return None
        import numpy as np
        x1, y1, x2, y2 = map(float, box)
        w, h = x2 - x1, y2 - y1
        if min(w, h) < 32:
            return None
        cx = (x1+x2)/2
        left, right = max(0, int(cx-w)), min(frame.shape[1], int(cx+w)+1)
        top, bottom = max(0, int(y1)), min(frame.shape[0], int(y2+0.84*h))
        roi = np.s_[top:bottom, left:right]
        x = (np.arange(left, right, dtype=np.float32)[None, :] - cx)/w
        y = (np.arange(top, bottom, dtype=np.float32)[:, None] - y1)/h
        face = (x/0.48)**2 + ((y-0.5)/0.49)**2
        chest = (x/0.97)**2 + ((y-1.42)/0.40)**2
        alpha = np.clip((1-np.minimum(face, chest))/0.53, 0, 1)
        return roi, (alpha*alpha*(3-2*alpha))[..., None]

    @staticmethod
    def _align_head(reference, target, box):
        """Match a small head tilt once per cut, leaving the suit and hands fixed."""
        if box is None:
            return None
        import cv2
        import numpy as np
        x1, y1, x2, y2 = map(float, box)
        w, h = x2-x1, y2-y1
        if min(w, h) < 32:
            return None
        points = np.float32([(x1 + u*w, y1 + v*h)
                             for v in (0.1, 0.26, 0.38, 0.53)
                             for u in (0.2, 0.5, 0.8)])
        a, b = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (reference, target)]
        matched, status, err = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(31, 31), maxLevel=2)
        valid = ((status == 1) & (err < 25)).ravel()
        if valid.sum() < 6:
            return None
        matrix, inliers = cv2.estimateAffinePartial2D(matched[valid], points[valid])
        if matrix is None or inliers.sum() < 6 or abs(matrix[1, 0]) > 0.22:
            return None
        bottom = min(a.shape[0], round(y2 + 0.25*h))
        y, x = np.mgrid[:bottom, :a.shape[1]].astype(np.float32)
        weight = np.clip((bottom - y) / (0.45*h), 0, 1)
        weight *= np.clip(1.9 - abs(x - (x1+x2)/2) / w, 0, 1)
        dx = ((matrix[0, 0]-1)*x + matrix[0, 1]*y + matrix[0, 2])*weight
        dy = (matrix[1, 0]*x + (matrix[1, 1]-1)*y + matrix[1, 2])*weight
        if max(abs(dx).max(), abs(dy).max()) > 0.3*w:
            return None
        return (x+dx).astype(np.float32), (y+dy).astype(np.float32)

    def _play_clip(self, frame, box, speaking, cut):
        import cv2
        if speaking:
            self.clip_index = None
            self.last_speech = frame
            return frame
        if cut and self.last_speech is not None and self.clip_index is None:
            self.clip_index = 0
            self.pose_map = self._align_head(self.clip[0], frame, box)
            self.region = self._region(frame, box)
            self.count += 1
        previous = self.last_speech
        if self.clip_index is None:
            self.last_speech = None
            return frame
        i = self.clip_index
        remaining = len(self.clip) - i
        self.clip_index = i + 1 if remaining > 1 else None
        # Return to the currently advancing idle/listening pose, never a stale frame.
        weight = min(1.0, (i + 1) / 3, remaining / 4, self.strength)
        base = previous if i < 2 else frame
        if i == 1:
            self.last_speech = None
        sample = self.clip[i]
        if self.pose_map is not None:
            sample = sample.copy()
            sample[:self.pose_map[0].shape[0]] = cv2.remap(
                self.clip[i], *self.pose_map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if self.region is None:
            return cv2.addWeighted(base, 1 - weight, sample, weight, 0)
        roi, alpha = self.region
        blended = cv2.addWeighted(base[roi], 1 - weight, sample[roi], weight, 0)
        result = frame.copy()
        result[roi] = cv2.convertScaleAbs(frame[roi]*(1-alpha) + blended*alpha)
        return result

    def apply(self, frame, box, speaking, interrupted_at):
        if not self.strength:
            return frame
        cut = self.last_cut != interrupted_at
        self.last_cut = interrupted_at
        if self.clip:
            return self._play_clip(frame, box, speaking, cut)
        if speaking:
            self.last_speech = frame
            # Keep the new lips live while easing the shoulders down.
            self.step = self.duration
            self.lift = max(0.0, self.lift - 0.25)
        else:
            if cut and self.last_speech is not None:
                self.step = 0
                self.count += 1
                if self.last_speech.shape == frame.shape:
                    import cv2
                    frame = cv2.addWeighted(self.last_speech, 0.45, frame, 0.55, 0)
            self.last_speech = None
            if self.step < self.duration:
                self.step += 1
                phase = min(self.step / self.rise, (self.duration - self.step) / (self.duration - self.rise))
                self.lift = 0.5 - 0.5 * math.cos(math.pi * phase)
            else:
                self.lift = max(0.0, self.lift - 0.25)
        if not self.lift or box is None:
            return frame
        return self._inhale(frame, box, self.lift * self.strength)

    @staticmethod
    def _inhale(frame, box, amount):
        import cv2
        import numpy as np

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(float, box)
        fw, fh = x2 - x1, y2 - y1
        if fw <= 0 or fh <= 0:
            return frame
        # A small rigid head lift, a larger shoulder lift below the chin,
        # and a soft falloff at the torso and sides of the portrait.
        x = np.arange(w, dtype=np.float32)[None, :]
        y = np.arange(h, dtype=np.float32)[:, None]
        dx = (x - (x1 + x2) / 2) / fw
        dy = (y - y2) / fh
        head = np.clip(2.1 - np.abs(dx) * 1.6, 0, 1) * np.clip(1 - dy * 3, 0, 1)
        shoulders = np.exp(-((dy - 0.34) / 0.44) ** 2) * np.exp(-(dx / 1.48) ** 4)
        shift = fh * amount * (0.009 * head + 0.031 * shoulders)
        return cv2.remap(frame, np.broadcast_to(x, (h, w)), y + shift,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
