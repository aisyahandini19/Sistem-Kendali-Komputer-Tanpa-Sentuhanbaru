
import cv2
import mediapipe as mp
import time


class HandDetector:

    def __init__(self):

        # Lokasi model MediaPipe
        self.model_path = "models/hand_landmarker.task"

        # Pengaturan model
        base_options = mp.tasks.BaseOptions(
            model_asset_path=self.model_path
        )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Membuat detektor tangan
        self.detector = (
            mp.tasks.vision.HandLandmarker.create_from_options(
                options
            )
        )

        print("Model MediaPipe berhasil dimuat!")

    def detect(self, frame):

        # Mengubah BGR menjadi RGB
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Mengubah gambar ke format MediaPipe
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Membuat timestamp video
        timestamp = time.monotonic_ns() // 1_000_000

        # Mendeteksi tangan
        result = self.detector.detect_for_video(
            mp_image,
            timestamp
        )

        return result

    def draw_landmarks(self, frame, hand_landmarks):

        height, width, _ = frame.shape

        # Garis penghubung 21 landmark
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

        # Menggambar garis hijau
        for start, end in connections:

            x1 = int(hand_landmarks[start].x * width)
            y1 = int(hand_landmarks[start].y * height)

            x2 = int(hand_landmarks[end].x * width)
            y2 = int(hand_landmarks[end].y * height)

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        # Menggambar titik merah tanpa angka
        for landmark in hand_landmarks:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 0, 255),
                -1
            )

    def close(self):

        # Menutup model MediaPipe
        self.detector.close()
        print("Model MediaPipe ditutup.")
