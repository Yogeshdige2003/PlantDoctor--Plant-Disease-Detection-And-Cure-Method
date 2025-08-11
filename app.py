from flask import Flask, render_template, request, redirect, url_for, flash
import os
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing import image
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import io
import base64

# Define the Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.secret_key = 'supersecretkey'

# Ensure the upload folder exists
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# Load models for each plant category
models = {}

def load_models():
    plant_models = {
        'Apple': 'apple_model.keras',
        'Bell Pepper': 'bell_paper_model.keras',
        'Cherry': 'cherry_model.keras',
        'Corn': 'corn_model.keras',
        'Grape': 'grape_model.keras',
        'Peach': 'peach_model.keras',
        'Potato': 'potato_model.keras',
        'Strawberry': 'strawberry_model.keras',
        'Tomato': 'tomato_model.keras'
    }
    for plant, model_file in plant_models.items():
        try:
            models[plant] = load_model(model_file)
        except Exception as e:
            print(f"Error loading model for {plant}: {e}")

load_models()

# Preprocess the input image
def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(256, 256))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array /= 255.0  # Normalize pixel values
    return img_array

# Disease names and cure methods are defined as dictionaries
disease_names = {
    'Apple': {0: 'Apple Scab', 1: 'Black Rot', 2: 'Cedar Apple Rust', 3: 'Healthy'},
    'Bell Pepper': {0: 'Bacterial Spot', 1: 'Healthy'},
    'Cherry': {0: 'Healthy', 1: 'Powdery Mildew'},
    'Corn': {0: 'Cercospora Leaf Spot', 1: 'Common Rust', 2: 'Healthy', 3: 'Northern Leaf Blight'},
    'Grape': {0: 'Black Rot', 1: 'Esca (Black Measles)', 2: 'Healthy', 3: 'Leaf Blight'},
    'Peach': {0: 'Bacterial Spot', 1: 'Healthy'},
    'Potato': {0: 'Early Blight', 1: 'Healthy', 2: 'Late Blight'},
    'Strawberry': {0: 'Healthy', 1: 'Leaf Scorch'},
    'Tomato': {0: 'Bacterial Spot', 1: 'Early Blight', 2: 'Healthy', 3: 'Late Blight', 4: 'Seporia Leaf Spot', 5: 'Yellow Leaf Curl Virus'}
}

# Cure methods are defined as a dictionary of lists
disease_cure_methods = {
    ('Apple', 'Apple Scab'): [
        "Apply fungicide sprays like captan or myclobutanil.",
        "Prune affected areas to improve air circulation.",
        "Clean up fallen leaves to prevent reinfection."
    ],
    ('Apple', 'Black Rot'): [
        "Use copper-based fungicide sprays.",
        "Remove infected plant material immediately.",
        "Ensure good irrigation and fertilization practices."
    ],
    ('Apple', 'Cedar Apple Rust'): [
        "Apply fungicide during early stages of infection.",
        "Prune infected branches and remove fallen leaves.",
        "Ensure proper air circulation around the plant."
    ],
    ('Bell Pepper', 'Bacterial Spot'): [
        "Use copper-based bactericides to reduce bacterial spread.",
        "Remove and destroy infected leaves.",
        "Rotate crops to prevent future outbreaks."
    ],
    ('Cherry', 'Powdery Mildew'): [
        "Use sulfur-based fungicides or neem oil.",
        "Improve air circulation by pruning dense areas.",
        "Water plants from below to avoid wetting leaves."
    ],
    ('Corn', 'Cercospora Leaf Spot'): [
        "Apply fungicides like mancozeb.",
        "Plant resistant varieties to prevent infection.",
        "Ensure proper crop rotation."
    ],
    ('Corn', 'Common Rust'): [
        "Use resistant corn varieties.",
        "Apply fungicides at the early stage of rust infection.",
        "Maintain proper plant spacing to improve air circulation."
    ],
    ('Corn', 'Northern Leaf Blight'): [
        "Use hybrid resistant varieties for prevention.",
        "Apply fungicides during the early stages.",
        "Practice crop rotation to prevent the disease from recurring."
    ],
    ('Grape', 'Black Rot'): [
        "Apply fungicides like mancozeb or myclobutanil.",
        "Remove diseased leaves and fruit.",
        "Ensure good air circulation and avoid overhead irrigation."
    ],
    ('Grape', 'Esca (Black Measles)'): [
        "Prune out dead wood to limit fungal spread.",
        "Avoid water stress and maintain proper irrigation.",
        "Apply fungicides where appropriate, especially in warm climates."
    ],
    ('Grape', 'Leaf Blight'): [
        "Apply fungicide sprays containing copper or sulfur.",
        "Remove infected leaves and plant debris.",
        "Ensure good air circulation through pruning."
    ],
    ('Peach', 'Bacterial Spot'): [
        "Apply copper sprays during early leaf development.",
        "Use resistant varieties if possible.",
        "Prune trees to allow for better airflow."
    ],
    ('Potato', 'Early Blight'): [
        "Apply fungicides like mancozeb or chlorothalonil.",
        "Ensure proper crop rotation to reduce infection.",
        "Remove affected plant debris."
    ],
    ('Potato', 'Late Blight'): [
        "Apply fungicides like chlorothalonil or copper sprays.",
        "Avoid overhead irrigation to reduce leaf wetness.",
        "Ensure proper crop rotation and sanitation."
    ],
    ('Strawberry', 'Leaf Scorch'): [
        "Apply fungicides to prevent the spread of the disease.",
        "Remove infected leaves and destroy them.",
        "Ensure good irrigation practices, avoiding wetting the leaves."
    ],
    ('Tomato', 'Bacterial Spot'): [
        "Use resistant plant varieties if available.",
        "Apply copper sprays to manage bacterial spread.",
        "Avoid overhead watering to reduce moisture on leaves."
    ],
    ('Tomato', 'Early Blight'): [
        "Apply fungicides such as mancozeb or chlorothalonil.",
        "Remove infected plant debris and prune diseased leaves.",
        "Practice crop rotation to reduce soil-borne diseases."
    ],
    ('Tomato', 'Late Blight'): [
        "Apply fungicides like chlorothalonil.",
        "Remove and destroy infected plants immediately.",
        "Avoid overhead irrigation and wetting the leaves."
    ],
    ('Tomato', 'Seporia Leaf Spot'): [
        "Use copper-based fungicides as a preventive measure.",
        "Remove infected leaves and avoid watering from above.",
        "Ensure proper plant spacing for better airflow."
    ],
    ('Tomato', 'Yellow Leaf Curl Virus'): [
        "Use resistant plant varieties.",
        "Control whitefly populations that spread the virus.",
        "Remove infected plants to prevent further spread."
    ]
}

# Predict disease for a given image and plant category
def predict_disease(img_path, plant_category):
    img_array = preprocess_image(img_path)
    model = models.get(plant_category)
    
    if model is None:
        return None, None

    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions)

    if plant_category in disease_names:
        plant_disease_names = disease_names[plant_category]
        predicted_disease = plant_disease_names.get(predicted_class, 'Unknown')
    else:
        print(f"Error: Disease names not found for plant category: {plant_category}")
        return None, None

    return predicted_disease, predictions[0][predicted_class]

# Predict and suggest cure methods
def predict_and_suggest_cure(img_path, plant_category):
    predicted_disease, confidence = predict_disease(img_path, plant_category)
    if predicted_disease == 'Healthy':
        cure_methods = ["The plant is healthy. No cure methods are needed."]
    else:
        cure_methods = disease_cure_methods.get((plant_category, predicted_disease), ["No cure methods available."])
    
    return predicted_disease, confidence, cure_methods

# Flask routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        flash('No file part')
        return redirect(request.url)

    file = request.files['file']
    if file.filename == '':
        flash('No selected file')
        return redirect(request.url)

    if file:
        filename = secure_filename(file.filename)
        img_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(img_path)

        plant_category = request.form['plant_category']
        predicted_disease, confidence, cure_methods = predict_and_suggest_cure(img_path, plant_category)

        # Prepare image for display
        img = plt.imread(img_path)
        fig, ax = plt.subplots()
        ax.imshow(img)
        ax.axis('off')
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png')
        img_buffer.seek(0)
        img_str = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
        plt.close(fig)  # Close the figure to free memory

        return render_template('result.html', predicted_disease=predicted_disease,
                               confidence=confidence, cure_methods=cure_methods, img_str=img_str)

if __name__ == '__main__':
    app.run(debug=True)
