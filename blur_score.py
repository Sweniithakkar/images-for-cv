import cv2
import numpy as np
import pandas as pd
import os


# ----------------------------
VIDEO_PATH = "input_video.mp4"
OUTPUT_DIR = "output"
FRAMES_DIR = os.path.join(OUTPUT_DIR, "frames")
CSV_PATH = os.path.join(OUTPUT_DIR, "blur_scores.csv")

FRAME_SKIP = 10

# ----------------------------
os.makedirs(FRAMES_DIR, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
print(f" Video FPS: {fps}")

results = []
frame_id = 0
saved_blur = False

# ----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break


    if frame_id % FRAME_SKIP != 0:
        frame_id += 1
        continue


    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    
    frame_name = f"frame_{frame_id}.jpg"
    frame_path = os.path.join(FRAMES_DIR, frame_name)
    cv2.imwrite(frame_path, frame)

    # Store result
    results.append({
        "frame_id": frame_id,
        "frame_name": frame_name,
        "blur_score": blur_score
    
    })
    if not saved_blur:
            blurred = cv2.GaussianBlur(frame, (21, 21), 0)
            cv2.imwrite("blur.jpg", blurred)
            saved_blur = True

    frame_id += 1

cap.release()


# ----------------------------
df = pd.DataFrame(results)
df.to_csv(CSV_PATH, index=False)

print(f" Saved blur scores to {CSV_PATH}")

# ----------------------------
# Lower blur_score = more blurred
top_10_blurry = df.sort_values("blur_score").head(10)

print("\n Top 10 Most Blurred Frames:")
print(top_10_blurry)


# ----------------------------
'''if not top_10_blurry.empty:
    sample_frame = top_10_blurry.iloc[0]["frame_name"]
    img = cv2.imread(os.path.join(FRAMES_DIR, sample_frame))
    cv2.imshow("Most Blurred Frame", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()'''

# Read blurred image
img = cv2.imread("blur.jpg")

if img is None:
    print("❌ blur.jpg not found or not readable")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Ensure correct datatype
gray = gray.astype(np.uint8)

# Enhance contrast
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
enhanced = clahe.apply(gray)

# Unsharp masking (Deblur)
blur = cv2.GaussianBlur(enhanced, (9, 9), 10)
deblur = cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)

# Ensure uint8 before saving
deblur = np.clip(deblur, 0, 255).astype(np.uint8)

# Save deblurred image
cv2.imwrite("deblur.jpg", deblur)

print("✅ Deblur image saved successfully as deblur.jpg")
