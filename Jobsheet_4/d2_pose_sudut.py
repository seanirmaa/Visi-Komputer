import cv2
from cvzone.PoseModule import PoseDetector

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Kamera tidak bisa dibuka.")

detector = PoseDetector(
    staticMode=False,
    modelComplexity=1,
    enableSegmentation=False,
    detectionCon=0.5,
    trackCon=0.5,
)

while True:
    success, img = cap.read()
    if not success:
        break

    # Temukan pose manusia dalam frame
    img = detector.findPose(img)

    # Temukan landmark, bounding box, dan pusat tubuh dalam frame
    lmList, bboxInfo = detector.findPosition(img, draw=True, bboxWithHands=False)

    if lmList:
        center = bboxInfo["center"]
        cv2.circle(img, center, 5, (255, 0, 255), cv2.FILLED)

        # Hitung jarak antara landmark 11 (bahu kiri) dan 15 (pergelangan kiri)
        length, img, info = detector.findDistance(
            lmList[11][0:2],
            lmList[15][0:2],
            img=img,
            color=(255, 0, 0),
            scale=10,
        )

        # Hitung sudut antara landmark 11, 13, 15 (bahu-siku-pergelangan)
        angle, img = detector.findAngle(
            lmList[11][0:2],
            lmList[13][0:2],
            lmList[15][0:2],
            img=img,
            color=(0, 0, 255),
            scale=10,
        )

        # Periksa apakah sudut mendekati 50 derajat dengan offset 10
        isCloseAngle50 = detector.angleCheck(
            myAngle=angle, targetAngle=50, offset=10
        )
        print(isCloseAngle50)

    cv2.imshow("Pose + Angle", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
