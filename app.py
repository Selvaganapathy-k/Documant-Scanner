import streamlit as st
import cv2
import numpy as np

st.title("📄 Document Scanner Web App")

widthImg = 640
heightImg = 480

# -----------------------------
# FUNCTIONS
# -----------------------------
def preProcessing(img):
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (5, 5), 1)
    imgCanny = cv2.Canny(imgBlur, 100, 200)

    kernel = np.ones((5, 5))
    imgDial = cv2.dilate(imgCanny, kernel, iterations=2)
    imgThres = cv2.erode(imgDial, kernel, iterations=1)

    return imgThres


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

    imgWarp = imgWarp[20:imgWarp.shape[0]-20, 20:imgWarp.shape[1]-20]
    imgWarp = cv2.resize(imgWarp, (widthImg, heightImg))

    return imgWarp


def process_image(img):
    img = cv2.resize(img, (widthImg, heightImg))
    imgThres = preProcessing(img)
    biggest = getContours(imgThres)

    if biggest.size != 0:
        imgWarped = getWarp(img, biggest)

        imgGrayWarp = cv2.cvtColor(imgWarped, cv2.COLOR_BGR2GRAY)
        imgAdaptive = cv2.adaptiveThreshold(
            imgGrayWarp,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

        return imgAdaptive
    else:
        return None


# -----------------------------
# IMAGE SOURCE SELECTION
# -----------------------------
option = st.radio("Choose Input Method:", ("Upload Image", "Use Camera"))

image = None

if option == "Upload Image":
    uploaded_file = st.file_uploader("Upload Document Image", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)

elif option == "Use Camera":
    camera_image = st.camera_input("Take a picture")
    if camera_image is not None:
        file_bytes = np.asarray(bytearray(camera_image.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)


# -----------------------------
# PROCESS & DISPLAY
# -----------------------------
if image is not None:
    st.image(image, caption="Original Image")

    scanned = process_image(image)

    if scanned is not None:
        st.image(scanned, caption="Scanned Document")

        _, buffer = cv2.imencode(".png", scanned)
        st.download_button(
            label="Download Scanned Image",
            data=buffer.tobytes(),
            file_name="scanned_document.png",
            mime="image/png"
        )
    else:
        st.warning("No document detected. Try adjusting angle or lighting.")
