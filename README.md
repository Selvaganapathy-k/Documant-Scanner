📄 Document Scanner Web App

A browser-based Document Scanner built using Python, OpenCV, and Streamlit.

This application automatically detects document boundaries, applies perspective correction, and generates a clean scanned output.

🌐 Live Demo

Try the deployed application here:

👉 https://25lvv7ycaxzwcjgvec3vsq.streamlit.app/

(Allow camera permission if using camera mode.)

🚀 Features

📥 Upload image from device

📸 Capture image using browser camera

📄 Automatic document edge detection

🔄 Perspective transformation

🖤 Black & white scan effect

📤 Download scanned output

🛠 Tech Stack

Python

OpenCV

NumPy

Streamlit

📂 Project Structure
document-scanner/
│
├── app.py
├── requirements.txt
├── runtime.txt
└── README.md

⚙️ Local Setup
1️⃣ Clone Repository
git clone https://github.com/your-username/document-scanner.git
cd document-scanner

2️⃣ Create Virtual Environment (Recommended)
python -m venv venv


Activate (Windows):

venv\Scripts\activate


Activate (Mac/Linux):

source venv/bin/activate

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Run the App
streamlit run app.py

📦 requirements.txt
streamlit
opencv-python-headless
numpy

📌 runtime.txt
python-3.11

🧠 How It Works

Capture or upload an image

Convert image to grayscale

Apply edge detection

Detect the largest 4-corner contour

Apply perspective transform

Generate scanned (binary) output

Allow user to download the result

👨‍💻 Author

Selvaganapathy K