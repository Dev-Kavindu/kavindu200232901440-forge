import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database import Base, get_db
from backend.main import app
from backend.models import ExpenseModel

# Use in-memory SQLite for high-speed isolated testing
SQLALCHEMY_DATABASE_URL = "sqlite:///:memory:"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db

@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)

client = TestClient(app)

def test_root_serves_frontend():
    response = client.get("/")
    assert response.status_code == 200
    assert "Personal Expense Tracker" in response.text

def test_create_expense_success():
    payload = {
        "title": "Grocery Run",
        "amount": 42.50,
        "category": "Food",
        "date": "2025-05-15"
    }
    response = client.post("/api/expenses", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert data["id"] == 1
    assert data["title"] == "Grocery Run"
    assert data["amount"] == 42.50
    assert data["category"] == "Food"
    assert data["date"] == "2025-05-15"

def test_create_expense_validation_errors():
    # Negative amount
    response = client.post("/api/expenses", json={
        "title": "Bad Amount",
        "amount": -5.00,
        "category": "Food",
        "date": "2025-05-15"
    })
    assert response.status_code == 422

    # Invalid category
    response = client.post("/api/expenses", json={
        "title": "Bad Category",
        "amount": 10.00,
        "category": "Investment",
        "date": "2025-05-15"
    })
    assert response.status_code == 422

    # Missing title
    response = client.post("/api/expenses", json={
        "amount": 10.00,
        "category": "Food",
        "date": "2025-05-15"
    })
    assert response.status_code == 422

def test_list_and_filter_expenses():
    client.post("/api/expenses", json={"title": "Burger", "amount": 15.00, "category": "Food", "date": "2025-05-10"})
    client.post("/api/expenses", json={"title": "Bus Ticket", "amount": 3.50, "category": "Transport", "date": "2025-05-11"})

    # Get all
    res = client.get("/api/expenses")
    assert res.status_code == 200
    items = res.json()
    assert len(items) == 2
    # Sorted descending by date (newest first)
    assert items[0]["title"] == "Bus Ticket"

    # Filter by Food
    res_food = client.get("/api/expenses?category=Food")
    assert res_food.status_code == 200
    food_items = res_food.json()
    assert len(food_items) == 1
    assert food_items[0]["title"] == "Burger"

def test_delete_expense():
    create_res = client.post("/api/expenses", json={"title": "Delete Me", "amount": 10.00, "category": "Other", "date": "2025-05-12"})
    exp_id = create_res.json()["id"]

    # Delete
    del_res = client.delete(f"/api/expenses/{exp_id}")
    assert del_res.status_code == 200
    assert del_res.json()["id"] == exp_id

    # Verify gone
    list_res = client.get("/api/expenses")
    assert len(list_res.json()) == 0

    # Delete non-existent
    bad_del = client.delete("/api/expenses/999")
    assert bad_del.status_code == 404

def test_summary_calculation():
    client.post("/api/expenses", json={"title": "Lunch", "amount": 20.00, "category": "Food", "date": "2025-05-01"})
    client.post("/api/expenses", json={"title": "Train", "amount": 10.00, "category": "Transport", "date": "2025-05-02"})
    client.post("/api/expenses", json={"title": "Electricity", "amount": 50.00, "category": "Bills", "date": "2025-05-03"})

    res = client.get("/api/summary")
    assert res.status_code == 200
    summary = res.json()
    assert summary["total_spend"] == 80.00
    assert summary["category_breakdown"]["Food"] == 20.00
    assert summary["category_breakdown"]["Transport"] == 10.00
    assert summary["category_breakdown"]["Bills"] == 50.00
    assert summary["category_breakdown"]["Other"] == 0.00
