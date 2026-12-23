
import cv2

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

    cv2.imshow("EdgeSentinel - Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
