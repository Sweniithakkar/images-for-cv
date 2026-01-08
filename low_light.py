import cv2
import numpy as np

def enhance_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Contrast improve
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    # Sharpening
    kernel = np.array([[0,-1,0],
                       [-1,5,-1],
                       [0,-1,0]])
    sharp = cv2.filter2D(enhanced, -1, kernel)

    return sharp

img = cv2.imread("r1.jpg")
processed = enhance_image(img)

cv2.imwrite("enhanced.jpg", processed)
print("Enhanced image saved")
