
import cv2

HEADLESS = any(
    "GUI:" in line.upper() and "NONE" in line.upper()
    for line in cv2.getBuildInformation().splitlines()
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not found!")
    exit()

print("Webcam connected successfully!")
print("Press Q to close the webcam.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Unable to read webcam frame.")
        break

    if not HEADLESS:
        cv2.imshow("EdgeSentinel - Webcam Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
if not HEADLESS:
    cv2.destroyAllWindows()
