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

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

cam_w, cam_h = 640, 480
center_x, center_y = cam_w // 2, cam_h // 2

plocX, plocY = 0, 0 
clocX, clocY = 0, 0 
shooting_state = False

while True:
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    cv2.circle(img, (center_x, center_y), 2, (0, 255, 0), -1)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            
            index_tip = hand_landmarks.landmark[8] 
            thumb_tip = hand_landmarks.landmark[4] 
            
            ix = int(index_tip.x * cam_w)
            iy = int(index_tip.y * cam_h)
            tx, ty = int(thumb_tip.x * cam_w), int(thumb_tip.y * cam_h)

            clocX = plocX + (ix - plocX) / SMOOTHING
            clocY = plocY + (iy - plocY) / SMOOTHING
            
            diff_x = clocX - center_x
            diff_y = clocY - center_y
            
            move_x, move_y = 0, 0
            
            noise_threshold = 3 

            if abs(diff_x) > noise_threshold:
                sign = 1 if diff_x > 0 else -1
                val = abs(diff_x)
                move_x = int(sign * (val ** 1.4) * (SENS_X / 5))

            if abs(diff_y) > noise_threshold:
                sign = 1 if diff_y > 0 else -1
                val = abs(diff_y)
                move_y = int(sign * (val ** 1.4) * (SENS_Y / 5))

            if move_x != 0 or move_y != 0:
                pydirectinput.moveRel(move_x, move_y, relative=True)

            # ---(TRIGGER) ---
            distance = math.hypot(ix - tx, iy - ty)
            
            if distance < CLICK_DIST:
                if not shooting_state:
                    pydirectinput.mouseDown()
                    shooting_state = True
                
                cv2.circle(img, (int(clocX), int(clocY)), 8, (0, 0, 255), cv2.FILLED)
                cv2.line(img, (ix, iy), (tx, ty), (0, 0, 255), 2)
            
            else:
                if shooting_state:
                    pydirectinput.mouseUp()
                    shooting_state = False
                
                cv2.circle(img, (int(clocX), int(clocY)), 5, (0, 255, 255), cv2.FILLED)

            plocX, plocY = clocX, clocY
    
    cv2.imshow("VIRTUAL MOUSE", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()