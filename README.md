# DigitVision AI – Handwritten Digit Recognition Using PyTorch MLP

DigitVision AI is a web-based handwritten digit recognition system that uses a PyTorch Multi-Layer Perceptron (MLP) model trained on the MNIST dataset. It recognizes handwritten digits (0–9) from drawn or uploaded images and displays prediction results with confidence scores.

## Project Details
- **Student Name:** Aswini R I
- **Internship Organization:** The Entrepreneurship Network (TEN)
- **Domain:** Artificial Intelligence / Machine Learning
- **Task:** Day 4 – PyTorch MLP

## Features
- Handwritten digit recognition (0–9).
- Interactive digit drawing canvas.
- Upload handwritten digit images.
- Display predicted digit and confidence score.
- Probability distribution for all ten digits.
- Model performance dashboard.
- Prediction history using SQLite.
- FastAPI backend integration.

## Technologies Used

**Frontend:**
- React.js
- Vite
- Tailwind CSS
- Recharts
- Lucide React
- Axios

**Backend:**
- Python
- FastAPI

**AI / Machine Learning:**
- PyTorch
- Torchvision
- NumPy
- Pillow
- Scikit-learn
- Matplotlib

**Database:** SQLite

## Dataset – MNIST
The project uses the MNIST handwritten digit dataset.

- 60,000 training images
- 10,000 testing images
- Image size: 28 × 28 pixels
- Grayscale images
- 10 digit classes (0–9)

## Model Architecture

The project uses a Multi-Layer Perceptron (MLP).

**Architecture:**
`784 → 256 → 128 → 10`

- Input Layer: 784 features
- Hidden Layer 1: 256 neurons
- Hidden Layer 2: 128 neurons
- Output Layer: 10 neurons
- Activation Function: ReLU
- Loss Function: CrossEntropyLoss
- Optimizer: Adam

## System Workflow

1. User draws or uploads a handwritten digit.
2. Image is converted into grayscale.
3. Image is resized to 28 × 28 pixels.
4. Pixel values are normalized.
5. The image is passed to the PyTorch MLP model.
6. The model predicts the digit.
7. Prediction and confidence scores are displayed.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check system status |
| POST | `/predict` | Predict a digit |
| POST | `/predict/upload` | Upload and predict an image |
| GET | `/model/info` | Display model information |
| GET | `/history` | View prediction history |

*These are proposed endpoints; verify them against the implemented backend.*

## Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/DigitVision-AI-Handwritten-Digit-Recognition.git
```

Navigate to the project:

```bash
cd DigitVision-AI-Handwritten-Digit-Recognition
```

Install backend dependencies:

```bash
pip install -r requirements.txt
```

Run the backend:

```bash
uvicorn main:app --reload
```

Install frontend dependencies:

```bash
cd frontend
npm install
```

Run the frontend:

```bash
npm run dev
```

## Expected Output
The application is designed to display:
- Predicted handwritten digit.
- Confidence percentage.
- Probability distribution.
- Model performance metrics.
- Prediction history.

Any sample screenshots or metrics should be labelled as illustrative until verified through actual execution.

## Advantages
- Simple and user-friendly interface.
- Fast digit classification.
- Deep learning-based prediction.
- Modular frontend and backend.
- Lightweight SQLite database.

## Future Enhancements
- Implement CNN-based digit recognition.
- Improve prediction accuracy.
- Support batch image uploads.
- Add downloadable prediction reports.
- Deploy the application online.

## Conclusion
DigitVision AI demonstrates the application of Artificial Intelligence and Deep Learning in handwritten digit recognition using PyTorch MLP. It combines machine learning, React frontend development and FastAPI backend integration to provide an interactive digit classification system.

## References
- https://pytorch.org/
- https://pytorch.org/vision/
- https://fastapi.tiangolo.com/
- https://react.dev/
- https://vite.dev/
- http://yann.lecun.com/exdb/mnist/

---

**Developed by:** Aswini R I  
**Internship Organization:** The Entrepreneurship Network (TEN)  
**Project:** DigitVision AI – Handwritten Digit Recognition Using PyTorch MLP
