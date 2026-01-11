import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time

# Initialize camera
cap = cv2.VideoCapture(0)

# MediaPipe hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Canvas and buffers
canvas = None
prev_x, prev_y = None, None
x_buffer = deque(maxlen=5)
y_buffer = deque(maxlen=5)
min_dist = 3

# Drawing state
draw_mode = False
draw_color = (0, 0, 139)  # default dark red

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        h, w, _ = frame.shape

        # Finger landmarks for color gestures
        index_tip = hand_landmarks.landmark[8]
        middle_tip = hand_landmarks.landmark[12]
        ring_tip = hand_landmarks.landmark[16]
        pinky_tip = hand_landmarks.landmark[20]

        index_y = index_tip.y * h
        middle_y = middle_tip.y * h
        ring_y = ring_tip.y * h
        pinky_y = pinky_tip.y * h

        x = int(index_tip.x * w)
        y = int(index_tip.y * h)

        # Smooth coordinates
        x_buffer.append(x)
        y_buffer.append(y)
        smooth_x = int(sum(x_buffer)/len(x_buffer))
        smooth_y = int(sum(y_buffer)/len(y_buffer))

        # ---- Color gestures ----
        # RED: index+middle UP
        if index_y < middle_y and middle_y < ring_y:
            draw_color = (0, 0, 255)
        # BLUE: index+ring UP
        elif index_y < ring_y and ring_y < middle_y:
            draw_color = (255, 0, 0)
        # GREEN: index+pinky UP
        elif index_y < pinky_y and pinky_y < middle_y:
            draw_color = (0, 255, 0)

        # ---- Draw only if draw_mode ON ----
        if draw_mode and prev_x is not None:
            dist = np.hypot(smooth_x - prev_x, smooth_y - prev_y)
            if dist > min_dist:
                cv2.line(
                    canvas,
                    (prev_x, prev_y),
                    (smooth_x, smooth_y),
                    draw_color,
                    5
                )
        if draw_mode:
            prev_x, prev_y = smooth_x, smooth_y

        # Draw landmarks
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    else:
        prev_x, prev_y = None, None
        x_buffer.clear()
        y_buffer.clear()

    # Overlay canvas
    mask = canvas.astype(bool)
    frame[mask] = canvas[mask]

    # UI
    status = "DRAWING" if draw_mode else "STOPPED"
    cv2.putText(frame, f"Mode: {status}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)
    cv2.putText(frame, f"Color: {draw_color}", (20,80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255),2)

    cv2.imshow("Virtual Hand Canvas", frame)

    # Keyboard controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('d'):   # start drawing
        draw_mode = True
    elif key == ord('s'):   # stop drawing
        draw_mode = False
        prev_x, prev_y = None, None
    elif key == ord('c'):   # clear canvas manually
        canvas = np.zeros_like(frame)
        prev_x, prev_y = None, None
    elif key == ord('v'):   # save drawing
        filename = f"drawing_{int(time.time())}.png"
        cv2.imwrite(filename, canvas)
        print(f"Saved drawing as {filename}")

cap.release()
cv2.destroyAllWindows()

