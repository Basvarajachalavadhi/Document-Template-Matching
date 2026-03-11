import cv2
import pytesseract
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json

# Update this path to the location where Tesseract is installed
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'  # Windows

# Load templates
with open('templates.json', 'r') as file:
    templates = json.load(file)

# Initialize the TF-IDF Vectorizer
vectorizer = TfidfVectorizer(stop_words='english')

def extract_text_from_image(image_path):
    text = ""
    if image_path.lower().endswith('.pdf'):
        from pdf2image import convert_from_path
        pages = convert_from_path(image_path)
        for page in pages:
            text += pytesseract.image_to_string(page)
    else:
        img = cv2.imread(image_path)
        text = pytesseract.image_to_string(img)
    return text

def fit_vectorizer_on_templates():
    # Fit the vectorizer on all template texts
    template_texts = [" ".join(template['keywords']) for template in templates]
    vectorizer.fit(template_texts)

def extract_features(text):
    vectors = vectorizer.transform([text])
    dense = vectors.todense()
    denselist = dense.tolist()
    return denselist[0]

def match_template(text):
    fit_vectorizer_on_templates()  # Ensure vectorizer is fitted on templates

    doc_features = extract_features(text)
    
    best_match = None
    highest_similarity = 0

    for template in templates:
        template_text = " ".join(template['keywords'])
        template_features = extract_features(template_text)
        similarity = cosine_similarity([doc_features], [template_features])[0][0]

        if similarity > highest_similarity:
            highest_similarity = similarity
            best_match = template['name']

    return best_match, highest_similarity
