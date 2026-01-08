import cv2
import numpy as np

img = cv2.imread("blur.jpg")

if img is None:
    print("Image not found")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Sharpening kernel
kernel = np.array([[0, -1, 0],
                   [-1, 5, -1],
                   [0, -1, 0]])

sharpened = cv2.filter2D(gray, -1, kernel)

cv2.imwrite("deblur_simple.jpg", sharpened)
