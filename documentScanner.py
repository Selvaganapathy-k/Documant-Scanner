import cv2
import numpy as np

# -----------------------------
# SETTINGS
# -----------------------------
widthImg = 640
heightImg = 480

# -----------------------------
# PREPROCESSING
# -----------------------------
def preProcessing(img):
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (5, 5), 1)
    imgCanny = cv2.Canny(imgBlur, 100, 200)

    kernel = np.ones((5, 5))
    imgDial = cv2.dilate(imgCanny, kernel, iterations=2)
    imgThres = cv2.erode(imgDial, kernel, iterations=1)

    return imgThres


# -----------------------------
# REORDER CORNER POINTS
# -----------------------------
def reorder(points):
    points = points.reshape((4, 2))
    newPoints = np.zeros((4, 2), dtype=np.int32)

    add = points.sum(1)
    newPoints[0] = points[np.argmin(add)]
    newPoints[3] = points[np.argmax(add)]

    diff = np.diff(points, axis=1)
    newPoints[1] = points[np.argmin(diff)]
    newPoints[2] = points[np.argmax(diff)]

    return newPoints


# -----------------------------
# FIND BIGGEST CONTOUR
# -----------------------------
def getContours(img):
    biggest = np.array([])
    maxArea = 0

    contours, _ = cv2.findContours(
        img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area > 5000:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

            if area > maxArea and len(approx) == 4:
                biggest = approx
                maxArea = area

    return biggest


# -----------------------------
# WARP IMAGE
# -----------------------------
def getWarp(img, biggest):
    biggest = reorder(biggest)

    pts1 = np.float32(biggest)
    pts2 = np.float32([
        [0, 0],
        [widthImg, 0],
        [0, heightImg],
        [widthImg, heightImg]
    ])

    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    imgWarp = cv2.warpPerspective(img, matrix, (widthImg, heightImg))

    # Crop small borders
    imgWarp = imgWarp[20:imgWarp.shape[0]-20, 20:imgWarp.shape[1]-20]
    imgWarp = cv2.resize(imgWarp, (widthImg, heightImg))

    return imgWarp


# -----------------------------
# MAIN
# -----------------------------
def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, widthImg)
    cap.set(4, heightImg)

    while True:
        success, img = cap.read()
        if not success:
            print("Camera not accessible.")
            break

        img = cv2.resize(img, (widthImg, heightImg))
        imgContour = img.copy()

        imgThres = preProcessing(img)
        biggest = getContours(imgThres)

        if biggest.size != 0:
            cv2.drawContours(imgContour, [biggest], -1, (0, 255, 0), 3)

            imgWarped = getWarp(img, biggest)

            # Convert to grayscale scan effect
            imgGrayWarp = cv2.cvtColor(imgWarped, cv2.COLOR_BGR2GRAY)
            imgAdaptive = cv2.adaptiveThreshold(
                imgGrayWarp,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11,
                2
            )

            cv2.imshow("Scanned Document", imgAdaptive)

        cv2.imshow("Original", img)
        cv2.imshow("Threshold", imgThres)

        key = cv2.waitKey(1) & 0xFF

        # Press S to save
        if key == ord('s') and biggest.size != 0:
            cv2.imwrite("scanned_output.png", imgAdaptive)
            print("Document Saved!")

        # Press Q to quit
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
