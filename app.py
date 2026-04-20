import os
import requests
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from bs4 import BeautifulSoup
from nlp_utils import clean_text, tokenize_sentences, filter_sentences_by_topic, summarize_text, translate_text, detect_topic

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'txt'}

app = Flask(__name__)
app.secret_key = 'supersecretkey'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def fetch_article_from_url(url):
    """Fetch and extract article text from a website URL."""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Try to find article content
        article_text = ''
        
        # Try article tag
        article_tag = soup.find('article')
        if article_tag:
            article_text = article_tag.get_text(separator=' ', strip=True)
        
        # Fallback to paragraphs
        if not article_text or len(article_text.split()) < 50:
            paragraphs = soup.find_all('p')
            article_text = ' '.join(p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 20)
        
        return article_text.strip() if article_text else None
    except Exception as e:
        print(f"Error fetching URL: {e}")
        return None

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        url = request.form.get('url', '').strip()
        text = request.form.get('text', '')
        file = request.files.get('file')
        target_lang = request.form.get('target_lang', 'fr')
        topic = request.form.get('topic', 'auto')
        translate_stage = request.form.get('translate_stage', 'after')

        # Handle URL input
        if url:
            text = fetch_article_from_url(url)
            if not text:
                flash('Could not extract article from the provided URL.', 'danger')
                return redirect(url_for('index'))
        # Handle file upload
        elif file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            with open(filepath, 'r', encoding='utf-8') as f:
                text = f.read()
        elif not text:
            flash('Please provide a URL, text, or upload a .txt file.', 'danger')
            return redirect(url_for('index'))

        # Use new robust NLP pipeline
        from src.nlp_utils import process_news
        nlp_result = process_news(text, target_language=target_lang, topic=None if topic == 'auto' else topic)

        return render_template('result.html',
                       original=text,
                       detected_topic=nlp_result['detected_topic'],
                       summary=nlp_result['english_summary'],
                       short_summary=nlp_result['short_summary'],
                       translated=nlp_result['translated_summary'],
                       translated_summary=nlp_result['translated_summary'],
                       keywords=nlp_result['keywords'],
                       plagiarism=nlp_result['plagiarism'],
                       target_lang=target_lang)
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process():
    # For API/JS use if needed
    return {'status': 'ok'}

if __name__ == '__main__':
    app.run(debug=True)