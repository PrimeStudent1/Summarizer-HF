# 📝 Text Summarizer App (T5 Transformer & FastAPI)

An AI-powered web application built with **FastAPI** and **Hugging Face Transformers (T5)** that automatically cleans and generates concise summaries from user-provided text or dialogue transcripts.

---

## ✨ Features

- **🚀 AI-Powered Abstractive Summarization**: Utilizes a fine-tuned T5 (`T5ForConditionalGeneration`) model to generate human-like text summaries.
- **⚡ Fast & Async Backend**: High-performance FastAPI server with automatic request validation using Pydantic schemas.
- **💻 Hardware Acceleration**: Automatic device detection supporting **NVIDIA CUDA**, **Apple Silicon MPS**, and **CPU fallback**.
- **🎨 Modern Web UI**: Warm, intuitive, responsive front-end interface built with HTML5, CSS3, and JavaScript (`fetch` API).
- **🧹 Pre-processing Pipeline**: Built-in regex text cleaner to remove HTML tags, excess line returns, and normalize text before model inference.
- **🔍 Beam Search Generation**: Configured with `num_beams=4`, `early_stopping=True`, and `max_length=150` for coherent summaries.

---

## 🛠️ Tech Stack

- **Language**: Python 3.8+
- **Backend Framework**: FastAPI & Uvicorn
- **ML & NLP Frameworks**: PyTorch, Hugging Face Transformers
- **Templating**: Jinja2
- **Frontend**: HTML5, Vanilla JavaScript, CSS3

---

## 📁 Project Structure

```text
TextSummarizer App/
├── app.py                   # Main FastAPI application & model inference logic
├── index.html               # Web UI layout & interactive frontend script
├── .gitignore               # Git ignore patterns for cache & large weight binaries
├── README.md                # Project documentation
└── saved_summary_model/     # Local T5 model configuration & tokenizer
    ├── config.json
    ├── generation_config.json
    ├── model.safetensors    # (Download / place weight binary here)
    ├── tokenizer.json
    └── tokenizer_config.json
```

---

## 🚀 Getting Started

### Prerequisites

Ensure you have **Python 3.8+** installed on your system.

### 1. Clone the Repository

```bash
git clone https://github.com/PrimeStudent1/Summarizer-HF.git
cd Summarizer-HF
```

### 2. Create and Activate Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

Install the required Python packages:

```bash
pip install fastapi uvicorn transformers torch jinja2 pydantic
```

---

## 🤖 Model Setup

The project uses model tokenizer and configuration files in `./saved_summary_model`.

Due to GitHub's 100MB file size limit, large model weight files (`model.safetensors` or `pytorch_model.bin`) are ignored by `.gitignore`.

If you are setting up this repository on a new environment:
1. Place your trained T5 model checkpoint files inside `./saved_summary_model/`.
2. Ensure `./saved_summary_model/` contains `config.json`, `model.safetensors`, `tokenizer.json`, and `tokenizer_config.json`.

---

## 🏃 Running the Application

Start the development server using **Uvicorn**:

```bash
python -m uvicorn app:app --reload
```

Once running, open your browser and navigate to:
- **Web App UI**: `http://127.0.0.1:8000/`
- **Interactive API Docs (Swagger UI)**: `http://127.0.0.1:8000/docs`
- **ReDoc**: `http://127.0.0.1:8000/redoc`

---

## 🔌 API Endpoints

### 1. Home Interface
- **Endpoint**: `GET /`
- **Description**: Renders the text summarization web page interface.

### 2. Summarize Text
- **Endpoint**: `POST /summarize/`
- **Content-Type**: `application/json`
- **Request Body**:
  ```json
  {
    "dialogue": "Enter long text or transcript here to be summarized..."
  }
  ```
- **Response**:
  ```json
  {
    "summary": "Generated abstractive summary text."
  }
  ```

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
