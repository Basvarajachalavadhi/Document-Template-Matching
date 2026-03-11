from flask import Flask, request, render_template, redirect, url_for
from document_matching import extract_text_from_image, match_template

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)

    if file:
        file_path = f"./uploads/{file.filename}"
        file.save(file_path)
        text = extract_text_from_image(file_path)
        best_match, similarity = match_template(text)
        return render_template('result.html', match=best_match, similarity=similarity)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
