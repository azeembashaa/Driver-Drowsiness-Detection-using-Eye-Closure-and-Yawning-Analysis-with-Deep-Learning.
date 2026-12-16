# Driver Drowsiness Detection Using Deep Learning

A deep learning-based Driver Drowsiness Detection System that identifies potential driver fatigue by analyzing eye closure and yawning behavior using three MobileNetV2-based image classification models.

## Project Overview

Driver fatigue is a major road safety concern. This project aims to identify visual signs of fatigue by analyzing a driver's facial image using deep learning and computer vision techniques.

The system uses three independently trained MobileNetV2 classifiers to detect eye state, mouth state, and overall facial condition. Based on the predictions, a decision fusion mechanism classifies the driver's fatigue level into three categories: Alert, Mild Fatigue, and Severe Fatigue.

The application is developed using Streamlit, providing an interactive interface for image upload, fatigue analysis, model performance visualization, and prediction history.

## Key Features

- **Four-Class Classification:** Identifies Closed, Open, no_yawn, and yawn.
- **Eye State Detection:** Classifies eyes as Open or Closed.
- **Mouth State Detection:** Identifies yawning and non-yawning conditions.
- **Decision Fusion:** Combines eye and mouth predictions to determine fatigue levels.
- **Fatigue Classification:** Categorizes driver condition into Alert, Mild Fatigue, and Severe Fatigue.
- **Fatigue Progression Curve:** Visualizes simulated fatigue scores across driving-session intervals.
- **Model Performance Dashboard:** Displays test accuracy and model comparisons.
- **Prediction History:** Stores predictions and supports CSV export.

## Model Performance

| Model | Test Accuracy |
|---|---:|
| Four-Class MobileNetV2 | 88.05% |
| Eye State Classifier | 99.08% |
| Mouth State Classifier | 95.85% |

## Technology Stack

- Python
- TensorFlow
- Keras
- MobileNetV2
- Streamlit
- OpenCV
- NumPy
- Pandas
- Matplotlib

## Dataset

The project uses a dataset containing 2,900 images across four categories:

- Closed
- Open
- no_yawn
- yawn

Dataset distribution:
- Training: 2,030 images
- Validation: 435 images
- Testing: 435 images

## Fatigue Classification Logic

| Fatigue Level | Condition | Status |
|---|---|---|
| 0 | Open eyes and no yawning | Alert |
| 1 | Yawning detected | Mild Fatigue |
| 2 | Closed eyes detected | Severe Fatigue |

## Project Limitations

The current application analyzes uploaded facial images rather than monitoring a live video stream.

The fatigue progression curve is generated using a simulated sequence of shuffled test images because the dataset does not contain chronological driving video. It demonstrates the analysis methodology and does not represent actual time-based fatigue progression.

## Project Objective

To demonstrate how deep learning and computer vision can be applied to driver fatigue analysis through image classification, decision fusion, model evaluation, and an interactive web application.

**Project Type:** Academic Deep Learning Project  
**Domain:** Deep Learning | Computer Vision | Artificial Intelligence
