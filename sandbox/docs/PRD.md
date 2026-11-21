# Product Requirements Document (PRD): Personal Expense Tracker

## 1. Product Overview

### 1.1 Introduction
The Personal Expense Tracker is a lightweight, single-user web application designed to help individuals monitor their day-to-day spending without friction. By providing a clean interface for logging, categorizing, and reviewing expenses, users gain immediate visibility into their financial habits.

### 1.2 Problem Statement
Many existing budgeting and expense-tracking applications are bloated with complex account linking, forced cloud accounts, and heavy setup processes. Users who simply want a fast, private, and straightforward way to record daily purchases and see category totals often find current tools over-engineered.

### 1.3 Solution
A minimalist, self-contained web application featuring a Python (FastAPI) backend, a lightweight vanilla HTML/CSS/JS frontend, and local SQLite data persistence. It allows users to instantly record, filter, review, and delete expenses with zero configuration.

### 1.4 Out of Scope (MVP Boundaries)
To ensure a tight, deliverable MVP scope, the following are explicitly excluded:
* User authentication, multi-user support, or cloud sync.
* Currency conversion or custom multi-currency handling (assumes a single default currency symbol).
* Recurring expenses or automated subscription tracking.
* Advanced data visualization libraries (e.g., complex charting libraries; simple CSS-based progress bars or text breakdowns will suffice).
* Export to CSV/PDF.

---

## 2. Target Users
* **The Pragmatic Budgeter:** Individuals who want a fast, local-first tool to keep tabs on cash flow or specific spending categories without connecting their bank accounts.
* **The Privacy-Conscious User:** Users who prefer their financial data to reside strictly on their local machine via SQLite.

---

## 3. Core MVP Features & Prioritization

| Feature ID | Feature Name | Priority | Description |
| :--- | :--- | :--- | :--- |
| **F-01** | Add Expense | P0 (Must Have) | Input form to capture title, amount, category, and date. |
| **F-02** | View & Filter Expenses | P0 (Must Have) | Chronological list view of all expenses with a category filter dropdown. |
| **F-03** | Delete Expense | P0 (Must Have) | Ability to remove an incorrectly logged expense. |
| **F-04** | Spending Summary | P1 (Should Have) | Aggregate metrics showing total spend and breakdown by category. |
| **F-05** | Local Data Persistence | P0 (Must Have) | Durable storage using a local SQLite database via FastAPI backend. |

---

## 4. User Stories & Acceptance Criteria

### Feature F-01: Add a New Expense
**User Story:**
> *As a user, I want to record a new expense by entering a title, amount, category, and date, so that I can keep an accurate log of where my money goes.*

**Acceptance Criteria:**
1. The UI provides an input form containing:
   * **Title:** Text input (Required, max 100 characters).
   * **Amount:** Numeric input, supporting decimals up to 2 places (Required, must be $> 0$).
   * **Category:** Dropdown selection with exact options: `Food`, `Transport`, `Bills`, `Other` (Required).
   * **Date:** Date picker defaulting to the current date (Required).
2. Submitting valid data sends a `POST` request to the backend, clears the form inputs upon success, and dynamically updates the expense list and summary without requiring a full page reload.
3. Submitting invalid data (e.g., missing title, negative amount, non-supported category) triggers clear inline validation error messages, and no record is saved to the database.

---

### Feature F-02: View All Expenses & Filter by Category
**User Story:**
> *As a user, I want to see a chronological list of all my recorded expenses and filter them by category, so that I can inspect specific spending habits.*

**Acceptance Criteria:**
1. Upon loading the application, a `GET` request fetches all stored expenses, displayed in a clean list or table sorted by date in descending order (newest first).
2. Each list item displays the Title, formatted Amount (e.g., `$XX.YY`), Category badge/tag, and Date.
3. A category filter dropdown is present above the list, containing options: `All Categories`, `Food`, `Transport`, `Bills`, `Other`.
4. Selecting a specific category instantly filters the displayed list to show *only* items matching that category (handled either via frontend filtering or backend query parameters). Selecting `All Categories` resets the view.
5. If no expenses exist (or none match the active filter), an empty state message is displayed (e.g., "No expenses found").

---

### Feature F-03: Delete an Expense
**User Story:**
> *As a user, I want to delete an expense from my list, so that I can correct mistakes or remove erroneous entries.*

**Acceptance Criteria:**
1. Each item in the expense list includes a clear, accessible delete action (e.g., a trash icon or "Delete" button).
2. Clicking delete triggers a lightweight confirmation prompt (e.g., browser `window.confirm` or a clean modal) to prevent accidental deletions.
3. Upon confirmation, a `DELETE` request is sent to the backend using the expense ID.
4. Upon successful deletion, the item is immediately removed from the UI list, and the summary metrics (Total Spend, Category Breakdown) update automatically.

---

### Feature F-04: Display Spending Summary
**User Story:**
> *As a user, I want to see my total spending and a breakdown by category, so that I can quickly understand my financial allocation at a glance.*

**Acceptance Criteria:**
1. A summary section is persistently visible on the dashboard interface.
2. It displays the **Total Spend** across all recorded expenses, formatted as a currency value.
3. It displays a **Category Breakdown** showing the subtotal spent for each of the four categories (`Food`, `Transport`, `Bills`, `Other`).
4. Categories with zero spending display `$0.00` or are cleanly omitted.
5. Summary calculations update dynamically whenever an expense is added or deleted.

---

### Feature F-05: Local Data Persistence (SQLite)
**User Story:**
> *As a developer/user, I want application data to persist locally in an SQLite database, so that my data is not lost when I restart the server or refresh the browser.*

**Acceptance Criteria:**
1. The FastAPI backend initializes a local SQLite database file (e.g., `expenses.db`) automatically upon first startup if it does not already exist.
2. The database schema includes a table matching the expense entity attributes: `id` (Primary Key, Auto-increment), `title` (String), `amount` (Float/Decimal), `category` (String), and `date` (Date/String).
3. All CRUD operations (Create, Read, Delete) correctly persist state changes to the SQLite file.

---

## 5. Non-Functional Requirements (NFRs)

* **Architecture & Tech Stack:** 
  * Backend: Python using FastAPI and SQLite.
  * Frontend: Pure HTML5, CSS3, and modern Vanilla JavaScript (ES6+). No node modules, npm build steps, or heavy frontend frameworks required.
* **Usability & Design:** Clean, modern, responsive layout (usable on both desktop and mobile viewports) utilizing system fonts and a readable color palette.
* **Testing:** Automated unit tests covering core business logic and API endpoints (using `pytest` and FastAPI's `TestClient`). Tests must execute successfully in a CI pipeline or local environment with a single command (`pytest`).
* **Performance:** API response times for core CRUD actions must be under 100ms locally.