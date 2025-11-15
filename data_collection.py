import cv2
import mediapipe as mp
import pandas as pd
import os

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def collect_data(label, num_samples=300):
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
    data = []
    count = 0
    while count < num_samples:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        if results.multi_hand_landmarks:
            hand_lm = results.multi_hand_landmarks[0]
            lm_list = []
            for lm in hand_lm.landmark:
                lm_list.extend([lm.x, lm.y, lm.z])
            data.append(lm_list + [label])
            count += 1
            mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)
        cv2.putText(frame, f'Collecting {label}: {count}/{num_samples}', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow('Collect', frame)
        if cv2.waitKey(1) == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    df = pd.DataFrame(data, columns=[str(i) for i in range(63)] + ['label'])
    file = 'gesture_data.csv'
    if os.path.exists(file):
        df.to_csv(file, mode='a', header=False, index=False)
    else:
        df.to_csv(file, mode='w', index=False)

# Gestures to collect (add 'none' for random movements)
gestures = ['hello', 'thank you', 'please', 'yes', 'no', 'none']
for g in gestures:
    input(f"Press Enter to start collecting for {g}")
    collect_data(g, 300)