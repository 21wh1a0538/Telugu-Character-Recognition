from flask import Flask, request, render_template, jsonify, redirect, url_for
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import os

# Initialize Flask app
app = Flask(__name__)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the model
num_classes = 51
model = models.resnet18(weights=None)
model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# Load saved model weights
model_path = "model/telugu_character_classifier.pth"
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Model loaded successfully!")
else:
    print("Error: model.pth not found!")

# Define image preprocessing
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Class labels
class_labels = [
    'అ', 'ఆ', 'అః', 'ఐ', 'అం', 'ఔ','ఛ', 'ఈ', 'ఇ', 'ఈ', 'ధ' , 'ఓ', 'ఋ', 'ౠ', 'ఉ', 'ఊ',
    'ప', 'క', 'ఙ', 'క్ష','ల','ళ','మ', 'న','ర','ఱ', 'ఘ','స', 'ఝ', 'ఞ', 'జ','త' ,
    'ఖ', 'బ', 'య','చ' ,'ఎ','డ' ,'ఢ' ,'ఒ','హ', 'శ', 'ష', 'ట', 'థ', 'ద','ఫ',
    'ఠ', 'వ', 'భ'
]

@app.route('/')
def landing_page():
    return render_template('landing.html')

@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded!"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected!"}), 400
    
    image = Image.open(file).convert('RGB')
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
        predicted_class = class_labels[predicted.item()]
    
    return render_template('result.html', prediction=predicted_class)

if __name__ == '__main__':
    app.run(debug=True)
