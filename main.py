import cv2
import mediapipe as mp
import pyautogui
import math
import time

# ==================================================
# 1. PENGATURAN PROGRAM
# ==================================================

MODEL_PATH = "models/hand_landmarker.task"

CAMERA_INDEX = 0

PINCH_THRESHOLD = 0.05

SCROLL_THRESHOLD = 0.015

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01


# ==================================================
# 2. KELAS UTAMA SISTEM KENDALI TANGAN
# ==================================================

class TouchlessComputerControl:

    def __init__(self):

        # Mengambil ukuran layar Windows
        self.screen_width, self.screen_height = pyautogui.size()

        # Membuat model MediaPipe
        base_options = mp.tasks.BaseOptions(
            model_asset_path=MODEL_PATH
        )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = (
            mp.tasks.vision.HandLandmarker.create_from_options(
                options
            )
        )

        # Status gesture
        self.current_gesture = "NONE"
        self.previous_gesture = "NONE"

        # Pengaturan FPS
        self.previous_time = time.time()
        self.fps = 0

        # Pengaturan gerakan kursor
        self.cursor_x = None
        self.cursor_y = None
        self.smoothing = 0.35

        # Pengaturan scroll
        self.previous_scroll_y = None

        print("Model MediaPipe berhasil dimuat!")
        print("Ukuran layar:", self.screen_width, "x", self.screen_height)

    # ==================================================
    # 3. DETEKSI TANGAN
    # ==================================================

    def detect_hand(self, frame):

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = time.monotonic_ns() // 1_000_000

        result = self.detector.detect_for_video(
            mp_image,
            timestamp
        )

        return result

    # ==================================================
    # 4. MENGGAMBAR 21 LANDMARK TANGAN
    # ==================================================

    def draw_landmarks(self, frame, landmarks):

        height, width, _ = frame.shape

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

        # Menggambar garis antar landmark
        for start, end in connections:

            x1 = int(landmarks[start].x * width)
            y1 = int(landmarks[start].y * height)

            x2 = int(landmarks[end].x * width)
            y2 = int(landmarks[end].y * height)

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        # Menggambar titik landmark
        for landmark in landmarks:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 0, 255),
                -1
            )

    # ==================================================
    # 5. MEMERIKSA POSISI JARI
    # ==================================================

    def get_finger_states(self, landmarks):

        fingers = []

        # Telunjuk
        fingers.append(
            landmarks[8].y < landmarks[6].y
        )

        # Jari tengah
        fingers.append(
            landmarks[12].y < landmarks[10].y
        )

        # Jari manis
        fingers.append(
            landmarks[16].y < landmarks[14].y
        )

        # Jari kelingking
        fingers.append(
            landmarks[20].y < landmarks[18].y
        )

        return fingers

    # ==================================================
    # 6. MENGHITUNG JARAK ANTAR JARI
    # ==================================================

    def calculate_distance(self, point1, point2):

        distance = math.sqrt(
            (point1.x - point2.x) ** 2 +
            (point1.y - point2.y) ** 2
        )

        return distance

    # ==================================================
    # 7. PENGENALAN EMPAT GESTURE
    # ==================================================

    def recognize_gesture(self, landmarks):

        fingers = self.get_finger_states(landmarks)

        index_finger = fingers[0]
        middle_finger = fingers[1]
        ring_finger = fingers[2]
        pinky_finger = fingers[3]

        # Jarak ibu jari dan telunjuk
        thumb_index = self.calculate_distance(
            landmarks[4],
            landmarks[8]
        )

        # Jarak ibu jari dan jari tengah
        thumb_middle = self.calculate_distance(
            landmarks[4],
            landmarks[12]
        )

        # Memeriksa gesture klik
        left_pinch = thumb_index < PINCH_THRESHOLD
        right_pinch = thumb_middle < PINCH_THRESHOLD

        # Jika kedua jarak memenuhi batas,
        # pilih pasangan jari dengan jarak paling dekat
        if left_pinch and right_pinch:

            if thumb_index <= thumb_middle:
                return "LEFT_CLICK"

            else:
                return "RIGHT_CLICK"

        elif left_pinch:
            return "LEFT_CLICK"

        elif right_pinch:
            return "RIGHT_CLICK"

        # Gesture scroll
        elif (
            index_finger
            and middle_finger
            and not ring_finger
            and not pinky_finger
        ):
            return "SCROLL"

        # Gesture menggerakkan kursor
        elif (
            index_finger
            and not middle_finger
            and not ring_finger
            and not pinky_finger
        ):
            return "MOVE_CURSOR"

        else:
            return "NONE"

    # ==================================================
    # 8. MENGGERAKKAN KURSOR WINDOWS
    # ==================================================

    def move_cursor(self, landmarks):

        index_tip = landmarks[8]

        # Mengubah koordinat tangan menjadi koordinat layar
        target_x = int(
            index_tip.x * self.screen_width
        )

        target_y = int(
            index_tip.y * self.screen_height
        )

        # Membatasi posisi agar tidak keluar layar
        target_x = max(
            0,
            min(target_x, self.screen_width - 1)
        )

        target_y = max(
            0,
            min(target_y, self.screen_height - 1)
        )

        # Menghaluskan gerakan kursor
        if self.cursor_x is None:

            self.cursor_x = target_x
            self.cursor_y = target_y

        else:

            self.cursor_x += (
                target_x - self.cursor_x
            ) * self.smoothing

            self.cursor_y += (
                target_y - self.cursor_y
            ) * self.smoothing

        pyautogui.moveTo(
            int(self.cursor_x),
            int(self.cursor_y)
        )

    # ==================================================
    # 9. MENJALANKAN KLIK KIRI DAN KLIK KANAN
    # ==================================================

    def perform_click(self, gesture):

        # Klik hanya dijalankan saat gesture baru dimulai
        if gesture != self.previous_gesture:

            if gesture == "LEFT_CLICK":

                pyautogui.click()
                print("Klik kiri dilakukan")

            elif gesture == "RIGHT_CLICK":

                pyautogui.rightClick()
                print("Klik kanan dilakukan")

    # ==================================================
    # 10. MENJALANKAN SCROLL
    # ==================================================

    def perform_scroll(self, landmarks):

        # Mengambil posisi telunjuk dan jari tengah
        index_y = landmarks[8].y
        middle_y = landmarks[12].y

        # Menghitung posisi tengah kedua jari
        current_y = (index_y + middle_y) / 2

        if self.previous_scroll_y is not None:

            difference = self.previous_scroll_y - current_y

            # Scroll ke atas
            if difference > SCROLL_THRESHOLD:

                amount = min(
                    30,
                    max(2, int(difference * 300))
                )

                pyautogui.scroll(amount)

            # Scroll ke bawah
            elif difference < -SCROLL_THRESHOLD:

                amount = min(
                    30,
                    max(2, int(abs(difference) * 300))
                )

                pyautogui.scroll(-amount)

        self.previous_scroll_y = current_y

    # ==================================================
    # 11. MENGHITUNG FPS
    # ==================================================

    def calculate_fps(self):

        current_time = time.time()

        elapsed_time = current_time - self.previous_time

        if elapsed_time > 0:

            self.fps = 1 / elapsed_time

        self.previous_time = current_time

        return int(self.fps)

    # ==================================================
    # 12. MENAMPILKAN INFORMASI PROGRAM
    # ==================================================

    def draw_interface(self, frame, gesture, hand_detected):

        fps = self.calculate_fps()

        # Status tangan
        if hand_detected:
            hand_status = "HAND DETECTED"
            color = (0, 255, 0)

        else:
            hand_status = "NO HAND DETECTED"
            color = (0, 0, 255)

        # Nama gesture
        cv2.putText(
            frame,
            "GESTURE: " + gesture,
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # Status tangan
        cv2.putText(
            frame,
            hand_status,
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        # FPS
        cv2.putText(
            frame,
            "FPS: " + str(fps),
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # Informasi tombol keluar
        cv2.putText(
            frame,
            "Press ESC to Exit",
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

    # ==================================================
    # 13. MENUTUP MODEL
    # ==================================================

    def close(self):

        self.detector.close()

        print("Model MediaPipe ditutup.")


# ==================================================
# 14. PROGRAM UTAMA
# ==================================================

def main():

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():

        print("Webcam gagal dibuka!")
        return

    print("Webcam berhasil dibuka!")

    system = None

    try:

        system = TouchlessComputerControl()

        while True:

            success, frame = camera.read()

            if not success:

                print("Gagal mengambil gambar!")
                break

            # Membalik tampilan kamera
            frame = cv2.flip(frame, 1)

            # Mendeteksi tangan
            result = system.detect_hand(frame)

            gesture = "NONE"
            hand_detected = False

            if result.hand_landmarks:

                hand_detected = True

                # Mengambil data tangan pertama
                landmarks = result.hand_landmarks[0]

                # Menggambar landmark
                system.draw_landmarks(
                    frame,
                    landmarks
                )

                # Mengenali gesture
                gesture = system.recognize_gesture(
                    landmarks
                )

                # Menggerakkan kursor
                if gesture == "MOVE_CURSOR":

                    system.move_cursor(landmarks)

                # Melakukan klik
                elif gesture in [
                    "LEFT_CLICK",
                    "RIGHT_CLICK"
                ]:

                    system.perform_click(gesture)

                # Melakukan scroll
                elif gesture == "SCROLL":

                    system.perform_scroll(landmarks)

                else:

                    system.previous_scroll_y = None

            else:

                system.previous_scroll_y = None

            # Memperbarui status gesture
            system.previous_gesture = gesture
            system.current_gesture = gesture

            # Menampilkan tampilan program
            system.draw_interface(
                frame,
                gesture,
                hand_detected
            )

            cv2.imshow(
                "Touchless Computer Control",
                frame
            )

            # Tekan ESC untuk keluar
            if cv2.waitKey(1) & 0xFF == 27:
                break

    except pyautogui.FailSafeException:

        print("Program dihentikan melalui PyAutoGUI FailSafe.")

    finally:

        camera.release()

        if system is not None:
            system.close()

        cv2.destroyAllWindows()

        print("Program selesai.")


# Menjalankan program
if __name__ == "__main__":
    main()