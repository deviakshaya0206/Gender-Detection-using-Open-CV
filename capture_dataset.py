import cv2
import os
import time

name = input("Enter name: ")
gender = input("Enter gender (male/female): ").lower()

folder = f"dataset/{gender}/{name}"
os.makedirs(folder, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0
max_images = 100   # 🔥 number of images you want

print("Starting capture... look at camera")

time.sleep(2)  # give camera time to warm up

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Capturing Dataset", frame)

    # Save image automatically
    img_path = f"{folder}/{count}.jpg"
    cv2.imwrite(img_path, frame)
    print("Saved:", img_path)
    count += 1

    # small delay so frames are different
    time.sleep(0.2)

    if count >= max_images:
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Dataset collection completed!")