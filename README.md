# Face Recognition Lock System

A Python project that uses face recognition to unlock a screen and automatically lock a Windows PC when the user leaves.

## Features

- Register your face using a webcam.
- Recognize your face in real time.
- Use a PIN as a backup.
- Automatically lock Windows when you leave.
- Detect unknown faces.
- Fullscreen lock screen.

## Technologies Used

- Python
- OpenCV
- NumPy
- YuNet (Face Detection)
- SFace (Face Recognition)

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/abhijeetvr1/Face-Lock.git
```

**2. Open the project folder**

```bash
cd Face-Lock
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Run the project**

```bash
python main.py
```

## How to Use

Choose an option from the menu:

1. Enroll your face.
2. Open the face lock screen.
3. Start automatic Windows locking.
4. Exit the program.

During enrollment, look at the camera until 25 face samples are collected. Then create a backup PIN.

## Project Structure

```text
Face-Lock/
├── main.py
├── requirements.txt
└── README.md

```

## Requirements

- Windows 10 or 11
- Python 3.9 or newer
- Webcam


## Note

This is a learning project. Face recognition is not perfect, and the current version does not include liveness detection. Do not use it as a replacement for Windows security.

## Author

**Abhijeet Verma**


GitHub: [abhijeetvr1](https://github.com/abhijeetvr1)
