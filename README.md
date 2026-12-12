# ✍️ Handwriting Recognizer AI

**An AI-powered desktop application that converts handwritten images into editable digital text using Deep Learning, PyTorch, and Computer Vision.**

<p align="center">
  <strong>Upload Handwriting → AI Recognition → Editable Digital Text</strong>
</p>

---

## 🚀 About The Project

Handwriting Recognizer AI is a desktop-based application designed to recognize handwritten digits, individual characters, and complete text lines from images.

The system uses Deep Learning and Computer Vision techniques to process handwriting images and convert recognized content into editable digital text.

It provides an interactive interface where users can upload images, recognize handwriting, edit extracted text, and export their results.

## ✨ Key Features

- 📝 **Handwriting Recognition:** Recognize digits, characters, and text lines.
- 🖼️ **Image Upload:** Upload handwriting images for recognition.
- 📷 **Camera Support:** Capture handwriting images using a camera.
- 🧠 **Deep Learning Models:** CNN and CRNN-based recognition models.
- 🔍 **Image Preprocessing:** Noise removal, thresholding, enhancement, and deskewing.
- 📊 **Confidence Indicators:** Identify characters with low recognition confidence.
- ✏️ **Text Editor:** Edit and correct recognized text.
- 📁 **Batch Recognition:** Process multiple images.
- 🕘 **Recognition History:** Save and review previous results.
- 📥 **Export Options:** Download recognized text in TXT and CSV formats.
- 🎨 **Modern GUI:** Dark and light themes.
- ⚙️ **Model Training:** Train and evaluate recognition models.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| PyTorch | Deep Learning |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Pandas | Data handling |
| CustomTkinter | Desktop GUI |
| Pillow | Image handling |
| Matplotlib | Training visualization |
| SQLite | Recognition history |

## 🧠 AI Models

The project implements three main deep learning architectures:

1. **DigitCNN** – Handwritten digit recognition.
2. **CharCNN** – Individual character recognition.
3. **CRNN (CNN + BiLSTM + CTC)** – Text-line recognition.

The CRNN architecture combines visual feature extraction with sequence modeling to recognize complete text lines.

## 📸 How It Works

1. Open the desktop application.
2. Navigate to the Recognize section.
3. Upload a handwritten image or use the camera.
4. Select the recognition mode:
   - Text Lines
   - Digits
   - Characters
5. Click the Recognize button.
6. View the extracted text.
7. Edit, copy, or download the recognized content.

## 💻 Installation & Setup

### Prerequisites

- Python 3.10 or newer
- Git
- Windows, Linux, or macOS

### 1. Clone the Repository

```bash
git clone https://github.com/Awais-Faraz/Handwriting-Recognizer-AI.git
```

### 2. Navigate to Project Directory

```bash
cd Handwriting-Recognizer-AI
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run Application

```bash
python main.py
```

## 📂 Project Structure

```text
Handwriting-Recognizer-AI/
│
├── main.py
├── requirements.txt
├── requirements-dev.txt
│
├── assets/
│   └── sample_images/
│
├── checkpoints/
│   └── trained_models/
│
├── config/
│
├── handwriting_ai/
│   ├── models/
│   ├── preprocessing/
│   ├── recognition/
│   ├── decoding/
│   ├── training/
│   ├── evaluation/
│   ├── database/
│   ├── data/
│   └── gui/
│
├── scripts/
├── tests/
├── docs/
│
├── LICENSE
└── README.md
```

## 📊 Model Performance & Testing

The bundled models have been evaluated on synthetic datasets.

| Model | Test Result |
|---|---:|
| DigitCNN | 99.87% Accuracy |
| CharCNN | 95.07% Accuracy |
| CRNN | 97.5% Exact-line Accuracy |

**Important:** These results are measured on synthetic data generated using computer fonts and distortions. They do not represent accuracy on real human handwriting.

The project includes a test suite covering preprocessing, models, training, recognition, database, and GUI functionality.

Run tests using:

```bash
python -m pytest
```

## ⚠️ Current Limitations

- Bundled models are trained on synthetic data.
- Real human handwriting accuracy has not yet been established.
- Real datasets such as MNIST, EMNIST, and IAM require separate setup and training.
- Cursive handwriting recognition requires a suitably trained text-line model.
- Recognition results may vary depending on image quality and handwriting style.

See the `docs/` directory for dataset, training, architecture, and evaluation documentation.

## 🔮 Future Improvements

- Improve recognition accuracy on real handwritten documents.
- Train models using real handwriting datasets.
- Enhance cursive handwriting recognition.
- Add multilingual handwriting support.
- Improve recognition speed and performance.
- Explore additional deep learning architectures.

## 👨‍💻 Developer

**Awais Faraz**

BS Artificial Intelligence Student | AI & Machine Learning Enthusiast

GitHub: [@Awais-Faraz](https://github.com/Awais-Faraz)

## ⭐ Support

If you find this project interesting, consider giving the repository a ⭐ on GitHub.

---

**Built with Python, Deep Learning, and Computer Vision.**
