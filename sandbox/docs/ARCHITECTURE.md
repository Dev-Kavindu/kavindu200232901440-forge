# Technical Architecture Document: Personal Expense Tracker

This document defines the complete technical architecture, folder structure, database schema, and API contracts for the **Personal Expense Tracker** MVP, based on the provided PRD.

---

## 1. Selected Tech Stack

| Layer | Technology | Rationale |
| :--- | :--- | :--- |
| **Backend** | Python 3.10+ / FastAPI | High performance, automatic OpenAPI/Swagger documentation generation, asynchronous capability, robust type hinting via Pydantic. |
| **Database ORM & Driver** | SQLite + SQLAlchemy (Core/ORM) or SQLModel / raw SQLite via `sqlite3` | Lightweight, zero-config, embedded local storage (`expenses.db`), fully satisfying local persistence NFRs without external database servers. |
| **Testing (Backend)** | `pytest` + `httpx` / FastAPI `TestClient` | Industry standard for Python testing; fast execution for API integration and unit tests. |
| **Frontend** | Pure HTML5, CSS3, Vanilla ES6+ JavaScript | Zero build steps, no Node.js dependency, highly maintainable, lightning-fast load times. Served statically directly via FastAPI. |
| **Styling** | Vanilla CSS (CSS Grid, Flexbox, Custom Properties) | Lightweight, responsive, modern aesthetic without heavy external CSS frameworks. |

---

## 2. Directory & File Structure

The project is structured as a self-contained monorepo with clear separation between backend logic, frontend assets, database files, and automated tests.

```text
personal-expense-tracker/
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI application entrypoint & static file mounting
│   ├── database.py          # SQLite connection manager and session setup
│   ├── models.py            # SQLAlchemy database models
│   ├── schemas.py           # Pydantic data validation and serialization schemas
│   └── crud.py              # Database interaction logic (Create, Read, Delete)
├── frontend/
│   ├── index.html           # Single-page dashboard markup
│   ├── css/
│   │   └── styles.css       # Responsive styling, layout, components, and variables
│   └── js/
│       ├── api.js           # Fetch wrapper for communicating with FastAPI endpoints
│       └── app.js           # UI state management, event listeners, and DOM rendering
├── tests/
│   ├── __init__.py
│   ├── conftest.py          # Pytest fixtures (Test client, in-memory/temp SQLite DB)
│   └── test_api.py          # Automated integration tests for all API endpoints
├── data/
│   └── .gitkeep             # Directory placeholder for local SQLite storage (expenses.db)
├── requirements.txt         # Python dependencies (fastapi, uvicorn, sqlalchemy, pydantic, pytest, httpx)
├── README.md                # Project overview and run instructions
└── run.sh                   # Convenience script to start the application & run tests
```

---

## 3. Database Schema & Data Models

### Table: `expenses`
The database stores individual expense entries with strict validation constraints matching the PRD.

| Column Name | Data Type | Constraints / Attributes | Description |
| :--- | :--- | :--- | :--- |
| `id` | Integer | Primary Key, Auto-increment | Unique identifier for the expense |
| `title` | String(100) | Not Null, Max length 100 | Description/title of the expense |
| `amount` | Float / Numeric | Not Null, $> 0$ | Monetary amount (decimal up to 2 places) |
| `category` | String(50) | Not Null, Enum (`Food`, `Transport`, `Bills`, `Other`) | Category classification |
| `date` | String (ISO 8601) / Date | Not Null (defaults to current date) | Date when the expense occurred (`YYYY-MM-DD`) |

---

## 4. API & Interface Contracts

All API endpoints communicate via JSON. Base URL: `http://localhost:8000/api`

### 4.1. List Expenses
* **HTTP Method:** `GET`
* **Path:** `/api/expenses`
* **Query Parameters:**
  * `category` (optional, string): Filter expenses by category (`Food`, `Transport`, `Bills`, `Other`). If omitted or set to `All`, returns all expenses.
* **Response Status:** `200 OK`
* **Response JSON Schema:**
```json
[
  {
    "id": 1,
    "title": "Grocery Store Run",
    "amount": 45.50,
    "category": "Food",
    "date": "2025-05-15"
  },
  {
    "id": 2,
    "title": "Monthly Subscriptions",
    "amount": 15.00,
    "category": "Bills",
    "date": "2025-05-14"
  }
]
```

---

### 4.2. Create Expense
* **HTTP Method:** `POST`
* **Path:** `/api/expenses`
* **Request JSON Schema:**
```json
{
  "title": "Subway Pass",
  "amount": 30.00,
  "category": "Transport",
  "date": "2025-05-15"
}
```
* **Validation Rules:**
  * `title`: string, 1 to 100 characters, required.
  * `amount`: float/number, $> 0$, required.
  * `category`: string, must be one of `["Food", "Transport", "Bills", "Other"]`, required.
  * `date`: string (ISO date `YYYY-MM-DD`), required.
* **Response Status:** `201 Created`
* **Response JSON Schema:**
```json
{
  "id": 3,
  "title": "Subway Pass",
  "amount": 30.00,
  "category": "Transport",
  "date": "2025-05-15"
}
```

---

### 4.3. Delete Expense
* **HTTP Method:** `DELETE`
* **Path:** `/api/expenses/{id}`
* **Path Parameters:**
  * `id` (integer): The unique identifier of the expense to delete.
* **Response Status:** `200 OK` (or `204 No Content`)
* **Response JSON Schema (200 OK):**
```json
{
  "message": "Expense successfully deleted",
  "id": 3
}
```
* **Error Response (404 Not Found):**
```json
{
  "detail": "Expense not found"
}
```

---

### 4.4. Get Spending Summary
* **HTTP Method:** `GET`
* **Path:** `/api/summary`
* **Response Status:** `200 OK`
* **Response JSON Schema:**
```json
{
  "total_spend": 90.50,
  "category_breakdown": {
    "Food": 45.50,
    "Transport": 30.00,
    "Bills": 15.00,
    "Other": 0.00
  }
}
```

---

## 5. Module & Component Architecture Blueprints

### Backend Modules (`backend/`)
1. **`database.py`**: Configures SQLite engine (`sqlite:///./data/expenses.db`), sessionmaker, and base declarative class for SQLAlchemy.
2. **`models.py`**: Defines the `ExpenseModel` ORM class mapping to the `expenses` SQLite table.
3. **`schemas.py`**: Defines Pydantic models (`ExpenseCreate`, `ExpenseResponse`, `SummaryResponse`) enforcing input validation and serialization contracts.
4. **`crud.py`**: Implements pure data access functions (`get_expenses`, `create_expense`, `delete_expense`, `get_summary`) interacting with the SQLAlchemy session.
5. **`main.py`**: Initializes FastAPI app, registers CORS middleware (if needed for local development), mounts API routers, and serves the static frontend directory at root (`/`).

### Frontend Modules (`frontend/`)
1. **`index.html`**: Contains semantic layout containers:
   * Header with app title.
   * Summary Dashboard card (Total Spend & Category breakdown progress/text cards).
   * Expense Input Form (`title`, `amount`, `category`, `date`, Submit button).
   * Filter controls (`category` dropdown) and Expense List container.
2. **`js/api.js`**: Encapsulates all `fetch()` calls to `/api/expenses` and `/api/summary` with standardized error handling and JSON parsing.
3. **`js/app.js`**: Manages application state, form submission event listeners, DOM re-rendering upon state changes, confirmation prompts for deletion, and dynamic inline validation feedback.