import cv2
import mediapipe as mp
import math

# starting camera
cap = cv2.VideoCapture(0)

if cap.isOpened() == False:
    print("camera not opening, try 1 or 2")
    exit()

mpHands = mp.solutions.hands
hands = mpHands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mpDraw = mp.solutions.drawing_utils

# small list to reduce flickering
last_gestures = []

# function to check fingers
def checkFingers(handLms, label):
    fingers = []
    tips = [4, 8, 12, 16, 20]

    # thumb
    if label == "Right":
        if handLms.landmark[4].x < handLms.landmark[3].x:
            fingers.append(1)
        else:
            fingers.append(0)
    else:
        if handLms.landmark[4].x > handLms.landmark[3].x:
            fingers.append(1)
        else:
            fingers.append(0)

    # other fingers
    for i in range(1,5):
        if handLms.landmark[tips[i]].y < handLms.landmark[tips[i]-2].y - 0.02:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


# function to detect gesture
def getGesture(fingers, handLms):

    thumb = handLms.landmark[4]
    index = handLms.landmark[8]

    # distance for OK sign
    dist = math.sqrt((thumb.x - index.x)**2 + (thumb.y - index.y)**2)

    if dist < 0.05:
        return "OK"

    if fingers == [0,0,0,0,0]:
        return "Fist"

    if fingers == [1,1,1,1,1]:
        return "Palm"

    if fingers[0] == 1 and sum(fingers[1:]) == 0:
        return "Thumbs Up"

    if fingers[1] == 1 and sum(fingers) == 1:
        return "One"

    if fingers[1] == 1 and fingers[2] == 1:
        return "Two"

    if fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1:
        return "Three"

    if fingers[1] == 1 and fingers[4] == 1:
        return "Rock"

    return "Unknown"


while True:
    success, img = cap.read()

    if not success:
        print("frame not received")
        break

    img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    text = "show hand"

    if results.multi_hand_landmarks:

        for handLms, handType in zip(results.multi_hand_landmarks,
                                     results.multi_handedness):

            # drawing hand
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

            label = handType.classification[0].label

            fingers = checkFingers(handLms, label)

            gesture = getGesture(fingers, handLms)

            # smoothing (basic)
            last_gestures.append(gesture)
            if len(last_gestures) > 5:
                last_gestures.pop(0)

            text = max(set(last_gestures), key=last_gestures.count)

    else:
        text = "no hand"

    cv2.putText(img, text, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("Hand Gesture", img)

    if cv2.waitKey(10) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()