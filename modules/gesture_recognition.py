
import math


class GestureRecognizer:

    def __init__(self):
        self.gesture = "NONE"

    # Memeriksa posisi empat jari
    def get_finger_states(self, landmarks):

        fingers = []

        # Telunjuk
        fingers.append(landmarks[8].y < landmarks[6].y)

        # Jari tengah
        fingers.append(landmarks[12].y < landmarks[10].y)

        # Jari manis
        fingers.append(landmarks[16].y < landmarks[14].y)

        # Kelingking
        fingers.append(landmarks[20].y < landmarks[18].y)

        return fingers

    # Menghitung jarak dua titik landmark
    def calculate_distance(self, point1, point2):

        distance = math.sqrt(
            (point1.x - point2.x) ** 2 +
            (point1.y - point2.y) ** 2
        )

        return distance

    # Mengenali empat gesture tangan
    def recognize_gesture(self, landmarks):

        fingers = self.get_finger_states(landmarks)

        index_finger = fingers[0]
        middle_finger = fingers[1]
        ring_finger = fingers[2]
        pinky_finger = fingers[3]

        # Menghitung jarak ibu jari dengan telunjuk
        thumb_index = self.calculate_distance(
            landmarks[4], landmarks[8]
        )

        # Menghitung jarak ibu jari dengan jari tengah
        thumb_middle = self.calculate_distance(
            landmarks[4], landmarks[12]
        )

        # Gesture klik kiri
        if thumb_index < 0.05:
            self.gesture = "LEFT_CLICK"

        # Gesture klik kanan
        elif thumb_middle < 0.05:
            self.gesture = "RIGHT_CLICK"

        # Gesture scroll
        elif (
            index_finger
            and middle_finger
            and not ring_finger
            and not pinky_finger
        ):
            self.gesture = "SCROLL"

        # Gesture menggerakkan kursor
        elif (
            index_finger
            and not middle_finger
            and not ring_finger
            and not pinky_finger
        ):
            self.gesture = "MOVE_CURSOR"

        else:
            self.gesture = "NONE"

        return self.gesture
