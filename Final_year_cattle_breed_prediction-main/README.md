<<<<<<< HEAD
# Image-Based Cattle and Buffalo Breed Recognition System

This project is a deep learning-based web application that identifies cattle and buffalo breeds from images using the MobileNetV2 model and displays detailed breed information.

## Project Overview

The system allows users to upload an image of cattle or buffalo and predicts the breed along with additional details such as region, milk yield, fat percentage, lifespan, scientific name, price range, and gestation period.

The model is deployed using a Flask web framework for real-time prediction.

## Features

- Upload cattle/buffalo image
- Predict breed name using MobileNetV2
- Display top 3 prediction probabilities
- Identify animal type (Cow or Buffalo)
- Show breed information:
  - Region
  - Milk yield
  - Fat percentage
  - Lifespan
  - Scientific name
  - Price range
  - Heat tolerance
  - Gestation period
- Simple and interactive web interface

## Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- Flask
- HTML
- CSS

cattle-breed-recognition/
│
├── app.py
├── breed_info.py
├── class_names.txt
├── train_final.py
├── requirements.txt
│
├── templates/
│
├── static/
│
└── model/


## How to Run the Project

Step 1: Clone the repository
git clone https://github.com/komal2822005/cattle-breed-recognition.git


Step 2: Install dependencies
pip install -r requirements.txt

### Step 3: Run application
python app.py


Step 4: Open browser
http://127.0.0.1:5000/



## Dataset Information

The dataset used for training contains images of multiple cattle and buffalo breeds.

Due to large dataset size, it is not included in this repository.

Dataset Link:
(Add your Google Drive dataset link here)

## Model Information

Model used: MobileNetV2 (Transfer Learning)

The model was trained on multiple cattle and buffalo breed classes for classification.

## Future Improvements

- Deploy model on cloud platform
- Add mobile compatibility
- Improve prediction accuracy with larger dataset
- Add multilingual support for farmers

## Author
Komal Wakodikar




=======
# Final_year_cattle_breed_prediction
Image-based breed recognition system for cattle and buffalo using deep learning techniques for automatic classification from input images.
>>>>>>> c43c53b1c4a489d5b06155e1266767782172b682
