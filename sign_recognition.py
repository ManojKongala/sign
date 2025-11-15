import cv2
import mediapipe as mp
import numpy as np
import pyttsx3

# Initialize MediaPipe Holistic
mp_holistic = mp.solutions.holistic
mp_draw = mp.solutions.drawing_utils
holistic = mp_holistic.Holistic(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Initialize text-to-speech
engine = pyttsx3.init()

def detect_gesture(results):
    hand_lm = None
    handedness = None
    if results.right_hand_landmarks:
        hand_lm = results.right_hand_landmarks.landmark
        handedness = 'right'
    elif results.left_hand_landmarks:
        hand_lm = results.left_hand_landmarks.landmark
        handedness = 'left'
    if hand_lm is None or results.face_landmarks is None:
        return "Unknown", 0.0

    face_lm = results.face_landmarks.landmark
    pose_lm = results.pose_landmarks.landmark if results.pose_landmarks else None

    # Key hand landmarks
    wrist = hand_lm[0]
    thumb_cmc = hand_lm[1]
    thumb_mcp = hand_lm[2]
    thumb_ip = hand_lm[3]
    thumb_tip = hand_lm[4]
    index_mcp = hand_lm[5]
    index_pip = hand_lm[6]
    index_dip = hand_lm[7]
    index_tip = hand_lm[8]
    middle_mcp = hand_lm[9]
    middle_pip = hand_lm[10]
    middle_dip = hand_lm[11]
    middle_tip = hand_lm[12]
    ring_mcp = hand_lm[13]
    ring_pip = hand_lm[14]
    ring_dip = hand_lm[15]
    ring_tip = hand_lm[16]
    pinky_mcp = hand_lm[17]
    pinky_pip = hand_lm[18]
    pinky_dip = hand_lm[19]
    pinky_tip = hand_lm[20]

    def distance(p1, p2):
        return np.sqrt((p2.x - p1.x)**2 + (p2.y - p1.y)**2 + (p2.z - p1.z)**2)

    def is_finger_extended(tip, dip, pip, mcp):
        sum_segments = distance(mcp, pip) + distance(pip, dip) + distance(dip, tip)
        straight_distance = distance(mcp, tip)
        return straight_distance > sum_segments * 0.75 if sum_segments > 0 else False

    def is_thumb_extended():
        sum_segments = distance(thumb_cmc, thumb_mcp) + distance(thumb_mcp, thumb_ip) + distance(thumb_ip, thumb_tip)
        straight_distance = distance(thumb_cmc, thumb_tip)
        return straight_distance > sum_segments * 0.75 if sum_segments > 0 else False

    def is_open_hand():
        return (is_finger_extended(index_tip, index_dip, index_pip, index_mcp) and
                is_finger_extended(middle_tip, middle_dip, middle_pip, middle_mcp) and
                is_finger_extended(ring_tip, ring_dip, ring_pip, ring_mcp) and
                is_finger_extended(pinky_tip, pinky_dip, pinky_pip, pinky_mcp) and
                is_thumb_extended())

    def is_fist():
        return not (is_finger_extended(index_tip, index_dip, index_pip, index_mcp) or
                    is_finger_extended(middle_tip, middle_dip, middle_pip, middle_mcp) or
                    is_finger_extended(ring_tip, ring_dip, ring_pip, ring_mcp) or
                    is_finger_extended(pinky_tip, pinky_dip, pinky_pip, pinky_mcp) or
                    is_thumb_extended())

    def is_peace():
        # Peace sign: index and middle extended, ring/pinky folded, thumb folded
        return (is_finger_extended(index_tip, index_dip, index_pip, index_mcp) and
                is_finger_extended(middle_tip, middle_dip, middle_pip, middle_mcp) and
                not is_finger_extended(ring_tip, ring_dip, ring_pip, ring_mcp) and
                not is_finger_extended(pinky_tip, pinky_dip, pinky_pip, pinky_mcp) and
                not is_thumb_extended())

    def is_thumbs_up():
        # Thumb extended, all other fingers folded, thumb above wrist
        return (is_thumb_extended() and
                not is_finger_extended(index_tip, index_dip, index_pip, index_mcp) and
                not is_finger_extended(middle_tip, middle_dip, middle_pip, middle_mcp) and
                not is_finger_extended(ring_tip, ring_dip, ring_pip, ring_mcp) and
                not is_finger_extended(pinky_tip, pinky_dip, pinky_pip, pinky_mcp) and
                thumb_tip.y < wrist.y)

    def is_thumbs_down():
        # Thumb extended, all other fingers folded, thumb below wrist
        return (is_thumb_extended() and
                not is_finger_extended(index_tip, index_dip, index_pip, index_mcp) and
                not is_finger_extended(middle_tip, middle_dip, middle_pip, middle_mcp) and
                not is_finger_extended(ring_tip, ring_dip, ring_pip, ring_mcp) and
                not is_finger_extended(pinky_tip, pinky_dip, pinky_pip, pinky_mcp) and
                thumb_tip.y > wrist.y)

    def is_stop():
        # Open hand, palm perpendicular to camera, fingers up
        return is_open_hand() and abs(wrist.x - face_lm[1].x) < 0.2 and abs(wrist.y - face_lm[1].y) < 0.2

    def is_love_you():
        # ASL "I love you": Thumb, index, pinky extended; middle/ring folded
        return (is_thumb_extended() and
                is_finger_extended(index_tip, index_dip, index_pip, index_mcp) and
                not is_finger_extended(middle_tip, middle_dip, middle_pip, middle_mcp) and
                not is_finger_extended(ring_tip, ring_dip, ring_pip, ring_mcp) and
                is_finger_extended(pinky_tip, pinky_dip, pinky_pip, pinky_mcp))

    # Face and pose key points
    nose_x = face_lm[1].x
    nose_y = face_lm[1].y
    eye_y = (face_lm[33].y + face_lm[263].y) / 2  # Average eye y
    mouth_y = (face_lm[13].y + face_lm[14].y) / 2  # Average mouth y
    if pose_lm:
        chest_y = (pose_lm[11].y + pose_lm[12].y) / 2
        chest_x = (pose_lm[11].x + pose_lm[12].x) / 2
    else:
        chest_y = mouth_y + 0.25  # Approximate chest
        chest_x = nose_x

    fingers_up = index_tip.y < wrist.y and middle_tip.y < wrist.y

    confidence = 0.0
    gesture = "Unknown"

    # Hello: Open hand anywhere (for user request)
    if is_open_hand():
        confidence = 0.9
        gesture = "hello"

    # Thank you: Open hand near mouth/chin, fingers up
    if is_open_hand() and abs(wrist.y - mouth_y) < 0.25 and abs(wrist.x - nose_x) < 0.25 and fingers_up:
        confidence = 0.95
        gesture = "thank you"

    # Please: Open hand near chest
    elif is_open_hand() and abs(wrist.y - chest_y) < 0.25 and abs(wrist.x - chest_x) < 0.25:
        confidence = 0.92
        gesture = "please"

    # Yes: Closed fist
    elif is_fist():
        confidence = 0.9
        gesture = "yes"

    # No: Index and middle extended, ring/pinky folded, thumb extended but close
    elif (is_finger_extended(index_tip, index_dip, index_pip, index_mcp) and
          is_finger_extended(middle_tip, middle_dip, middle_pip, middle_mcp) and
          not is_finger_extended(ring_tip, ring_dip, ring_pip, ring_mcp) and
          not is_finger_extended(pinky_tip, pinky_dip, pinky_pip, pinky_mcp) and
          is_thumb_extended() and
          distance(thumb_tip, index_tip) < 0.15 and distance(thumb_tip, middle_tip) < 0.15):
        confidence = 0.9 - (distance(thumb_tip, index_tip) / 0.15)
        gesture = "no"

    # Peace: V sign
    elif is_peace():
        confidence = 0.9
        gesture = "peace"

    # Thumbs up
    elif is_thumbs_up():
        confidence = 0.9
        gesture = "thumbs up"

    # Thumbs down
    elif is_thumbs_down():
        confidence = 0.9
        gesture = "thumbs down"

    # Stop
    elif is_stop():
        confidence = 0.9
        gesture = "stop"

    # I love you (ASL)
    elif is_love_you():
        confidence = 0.9
        gesture = "I love you"

    return gesture, max(0.0, confidence)

# Main loop
cap = cv2.VideoCapture(0)
last_gesture = None
gesture_buffer = []
buffer_size = 5  # Hold for 5 frames for stability

while True:
    ret, frame = cap.read()
    if not ret:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = holistic.process(rgb)
    gesture, confidence = detect_gesture(results)

    # Draw landmarks
    if results.right_hand_landmarks or results.left_hand_landmarks:
        if results.face_landmarks:
            mp_draw.draw_landmarks(frame, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
                                   mp_draw.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
                                   mp_draw.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1))
        if results.pose_landmarks:
            mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        if results.right_hand_landmarks:
            mp_draw.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        if results.left_hand_landmarks:
            mp_draw.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

    gesture_buffer.append(gesture)
    if len(gesture_buffer) > buffer_size:
        gesture_buffer.pop(0)

    # If consistent and not Unknown
    if len(gesture_buffer) == buffer_size and len(set(gesture_buffer)) == 1 and gesture_buffer[0] != "Unknown":
        current_gesture = gesture_buffer[0]
        if current_gesture != last_gesture:
            cv2.putText(frame, current_gesture.upper(), (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            engine.say(current_gesture)
            engine.runAndWait()
            last_gesture = current_gesture
            gesture_buffer = []  # Reset to avoid repeats

    # Display current gesture and confidence
    cv2.putText(frame, f"{gesture} ({confidence:.2f})", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.imshow('Sign Recognition', frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()