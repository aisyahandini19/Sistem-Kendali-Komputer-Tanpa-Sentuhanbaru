
import cv2

from modules.hand_detection import HandDetector
from modules.gesture_recognition import GestureRecognizer


# Membuka webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Webcam gagal dibuka!")
    exit()

print("Webcam berhasil dibuka!")

# Memanggil deteksi dan pengenalan gesture
detector = HandDetector()
recognizer = GestureRecognizer()

try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Gagal mengambil gambar!")
            break

        # Membalik tampilan kamera
        frame = cv2.flip(frame, 1)

        # Mendeteksi tangan
        result = detector.detect(frame)

        gesture = "NONE"

        if result.hand_landmarks:

            for hand_landmarks in result.hand_landmarks:

                # Menggambar landmark tangan
                detector.draw_landmarks(
                    frame, hand_landmarks
                )

                # Mengenali gesture
                gesture = recognizer.recognize_gesture(
                    hand_landmarks
                )

            color = (0, 255, 0)

        else:
            color = (0, 0, 255)

        # Menampilkan nama gesture
        cv2.putText(
            frame,
            "GESTURE: " + gesture,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

        cv2.imshow("Pengujian Empat Gesture", frame)

        # Tekan ESC untuk keluar
        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    camera.release()
    detector.close()
    cv2.destroyAllWindows()

    print("Pengujian gesture selesai.")