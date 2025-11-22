import cv2
import mediapipe as mp
import pydirectinput
import math
import time

#DEĞER BÜYÜDÜKÇE MOUSE YUMUŞAKLIĞI ARTAR
SMOOTHING = 4.0

# X ve Y SENS AYARLARI
SENS_X = 1.0 
SENS_Y = 1.1  

# PARKMAKLAR NE KADAR YAKINSA TIKLAYACAĞIZ?
CLICK_DIST = 30  

pydirectinput.PAUSE = 0
pydirectinput.FAILSAFE = False

mpHands = mp.solutions.hands
hands = mpHands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

camW, camH = 640, 480
centerX, centerY = camW // 2, camH // 2

plocX, plocY = 0, 0 
clocX, clocY = 0, 0 
shootingState = False

while True:
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    cv2.circle(img, (centerX, centerY), 2, (0, 255, 0), -1)

    if results.multi_hand_landmarks:
        for handLandmarks in results.multi_hand_landmarks:
            
            indexTip = handLandmarks.landmark[8] 
            thumbTip = handLandmarks.landmark[4] 
            
            ix = int(indexTip.x * camW)
            iy = int(indexTip.y * camH)
            tx, ty = int(thumbTip.x * camW), int(thumbTip.y * camH)

            clocX = plocX + (ix - plocX) / SMOOTHING
            clocY = plocY + (iy - plocY) / SMOOTHING
            
            diff_x = clocX - centerX
            diff_y = clocY - centerY
            
            moveX, moveY = 0, 0
            
            noiseThreshold = 3 

            if abs(diff_x) > noiseThreshold:
                sign = 1 if diff_x > 0 else -1
                val = abs(diff_x)
                moveX = int(sign * (val ** 1.4) * (SENS_X / 5))

            if abs(diff_y) > noiseThreshold:
                sign = 1 if diff_y > 0 else -1
                val = abs(diff_y)
                moveY = int(sign * (val ** 1.4) * (SENS_Y / 5))

            if moveX != 0 or moveY != 0:
                pydirectinput.moveRel(moveX, moveY, relative=True)

            # ---(TRIGGER) ---
            distance = math.hypot(ix - tx, iy - ty)
            
            if distance < CLICK_DIST:
                if not shootingState:
                    pydirectinput.mouseDown()
                    shootingState = True
                
                cv2.circle(img, (int(clocX), int(clocY)), 8, (0, 0, 255), cv2.FILLED)
                cv2.line(img, (ix, iy), (tx, ty), (0, 0, 255), 2)
            
            else:
                if shootingState:
                    pydirectinput.mouseUp()
                    shootingState = False
                
                cv2.circle(img, (int(clocX), int(clocY)), 5, (0, 255, 255), cv2.FILLED)

            plocX, plocY = clocX, clocY
    
    cv2.imshow("VIRTUAL MOUSE", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()