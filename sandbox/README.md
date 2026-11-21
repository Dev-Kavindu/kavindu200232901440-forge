# Personal Expense Tracker

A lightweight, lightning-fast, self-contained **Personal Expense Tracker** built with **FastAPI (Python)**, **SQLite**, and a responsive **Vanilla JavaScript / HTML5 / CSS3** frontend. Designed for effortless local execution and containerized deployment with zero heavy external build toolchains.

---

## 🌟 Features

* **Expense Management:** Add, view, filter by category (`Food`, `Transport`, `Bills`, `Other`), and delete expenses.
* **Real-Time Summary Dashboard:** Instant calculation of total spend and categorized subtotals.
* **Zero Build Frontend:** Clean, responsive UI built with pure HTML5, CSS3 Grid/Flexbox, and Vanilla ES6+ JavaScript. Served directly by FastAPI.
* **Robust Backend Validation:** Strict Pydantic validation for amounts ($> 0$), ISO dates (`YYYY-MM-DD`), and category enums.
* **Test Automation:** Comprehensive `pytest` integration test suite with in-memory SQLite fixture isolation.

---

## 📁 Project Structure

```text
personal-expense-tracker/
├── backend/               # FastAPI application, database models, schemas, and CRUD logic
├── frontend/              # Vanilla JS frontend (index.html, CSS styles, API client, UI controller)
├── tests/                 # Automated pytest integration test suite
├── data/                  # Local SQLite database storage directory (expenses.db)
├── docs/                  # PRD, Architecture, and QA reports
├── Dockerfile             # Container definition
├── docker-compose.yml     # Multi-container orchestration config
├── requirements.txt       # Python dependency manifest
├── .env.example           # Environment variables template
├── run.sh                 # Convenience setup, test runner & startup script
└── README.md              # Project documentation
```

---

## 🛠️ Prerequisites

* **Python 3.10+** installed on your system.
* **Docker & Docker Compose** (optional, for containerized execution).

---

## 🚀 Quick Start (Local Execution)

### 1. Clone & Navigate
```bash
git clone <repository-url>
cd personal-expense-tracker
```

### 2. Run via Convenience Script
The `run.sh` script automatically installs dependencies, runs the automated test suite, and verifies everything:
```bash
chmod +x run.sh
./run.sh
```

### 3. Or Manual Setup
```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run automated tests
pytest -v

# Start the FastAPI development server
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Access the Application
* **Frontend Dashboard:** Open your browser at [http://localhost:8000](http://localhost:8000)
* **Interactive API Docs (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)
* **Alternative API Docs (ReDoc):** [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 🐳 Running with Docker

To run the application inside a container:

```bash
# Build and start using Docker Compose
docker-compose up --build
```
Access the application at `http://localhost:8000`. Persistent database storage is maintained in the local `./data` volume.

---

## 🧪 Running Tests

Execute the automated test suite using `pytest`:
```bash
pytest -v
```
All integration tests cover CRUD operations, category filtering, summary calculations, and strict input validation rules.

---

## 📄 Environment Configuration

Copy `.env.example` to `.env` to configure optional environment variables:
```bash
cp .env.example .env
```
