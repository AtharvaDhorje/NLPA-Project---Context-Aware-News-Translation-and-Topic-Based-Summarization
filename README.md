# NLP Flask Application

This project is a Flask web application that allows users to generate summaries and translations of news articles using Natural Language Processing (NLP) techniques. The application utilizes various NLP libraries to extract content from news articles, detect topics, summarize the content, and translate it into different languages.

## Project Structure

```
nlp-flask-app
├── app.py                # Main entry point of the Flask application
├── requirements.txt      # Lists all dependencies required for the project
├── src
│   ├── nlp_utils.py      # Contains NLP functions for processing news articles
│   └── __init__.py       # Marks the src directory as a Python package
├── templates
│   └── index.html        # HTML template for the web application
├── static
│   └── style.css         # CSS styles for the web application
└── README.md             # Documentation for the project
```

## Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd nlp-flask-app
   ```

2. **Create a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install the required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Run the Flask application**:
   ```bash
   python app.py
   ```

2. **Access the application**:
   Open your web browser and go to `http://127.0.0.1:5000`.

3. **Input Parameters**:
   - Enter the URL of the news article you want to summarize.
   - Select the desired language for translation.
   - Adjust any other parameters as needed.

4. **View Results**:
   After submitting the form, the application will display the original title, detected topic, English summary, and translated summary of the news article.

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.