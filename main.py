import cv2
import numpy as np

# Load video
cap = cv2.VideoCapture("highway_video.mp4")

if not cap.isOpened():
    raise FileNotFoundError("❌ highway_video.mp4 not found. Place your video in this folder.")

# Read the first frame
ret, old_frame = cap.read()
if not ret:
    raise ValueError("❌ Cannot read video frame. Check your file.")

# Resize for consistency
old_frame = cv2.resize(old_frame, (800, 450))

# Convert to grayscale
old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)

# Select ROI (Region of Interest) for the car manually
print("👉 Select the car you want to track and press ENTER or SPACE.")
roi = cv2.selectROI("Select Car", old_frame)
cv2.destroyWindow("Select Car")

x, y, w, h = roi
roi_gray = old_gray[y:y+h, x:x+w]

# Detect corners (good features to track) in ROI
feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
p0 = cv2.goodFeaturesToTrack(roi_gray, mask=None, **feature_params)

# Adjust coordinates to full frame
p0[:, 0, 0] += x
p0[:, 0, 1] += y

# Create a mask image for drawing trajectories
mask = np.zeros_like(old_frame)

# Lucas-Kanade optical flow parameters
lk_params = dict(winSize=(15, 15),
                 maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 450))
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Calculate optical flow
    p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)

    if p1 is None or len(p1) == 0:
        break

    # Select good points
    good_new = p1[st == 1]
    good_old = p0[st == 1]

    # Draw trajectories
    for i, (new, old) in enumerate(zip(good_new, good_old)):
        a, b = new.ravel()
        c, d = old.ravel()
        mask = cv2.line(mask, (int(a), int(b)), (int(c), int(d)), (0, 255, 0), 2)
        frame = cv2.circle(frame, (int(a), int(b)), 5, (0, 0, 255), -1)

    img = cv2.add(frame, mask)

    cv2.putText(img, "Tracking Car Movement", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 0), 2)

    cv2.imshow("Car Tracking - Optical Flow", img)

    # Update previous frame and points
    old_gray = frame_gray.copy()
    p0 = good_new.reshape(-1, 1, 2)

    # Press 'q' to quit
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
