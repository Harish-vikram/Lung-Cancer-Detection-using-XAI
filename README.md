# Lung Cancer Detection using Explainable AI (XAI)

Final Year Project – B.E. Computer Science and Engineering  
**SRM Valliammai Engineering College**  
Academic Year: 2024–2025  

## 🧠 Project Overview

This project aims to classify lung cancer subtypes (Adenocarcinoma, Benign, and Squamous Cell Carcinoma) using a ResNet50-based deep learning model. To enhance transparency, it integrates **Explainable AI (XAI)** techniques – **LIME** and **Grad-CAM** – that visually and interpretably justify the model's predictions.

## 🔧 Technologies Used

- Python 3.8+
- PyTorch
- Flask
- OpenCV
- NumPy, Matplotlib
- LIME (for XAI)
- Grad-CAM (for heatmap)
- HTML, CSS, JS (for frontend)

## 📁 Folder Structure

```
Lung-Cancer-Detection-XAI/
│
├── Codes/                    # All Python scripts
├── templates/                # Frontend (Flask)
├── Pre-Trained_Model/        # Saved PyTorch .pth model
├── Phase1_Code/              # CNN for synthetic stage classification
├── Docs/                     # SDG certificate, paper, readme
├── requirements.txt
└── README.md
```

## 🚀 How to Run the Project

1. Clone this repo  
2. Create a virtual environment  
3. Install dependencies  
4. Run `pre-train.py` to train the model  
5. Run `LIME_XAI.py` and `GRAD-CAM.py` to visualize  
6. Launch the web app via `app.py`

```bash
# Example
python Codes/pre-train.py
python Codes/LIME_XAI.py
python Codes/GRAD-CAM.py
python Codes/app.py
```

Then open your browser:  
`http://127.0.0.1:5000`

## 📄 Documents

- SDG Certificate ✅
- Conference Paper ✅
- Team Readme ✅

## 🙌 Authors

- Dinesh Kumar M
- Harish S
- Harshavardhan G

Supervised by **Mrs. Vidhya A**, SRM Valliammai Engineering College

## 📜 License

This project is licensed for educational and research use.
