import os
from fastapi import FastAPI, Depends, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from typing import List, Optional

from backend.database import engine, Base, get_db
from backend.schemas import ExpenseCreate, ExpenseResponse, SummaryResponse, DeleteResponse
from backend import crud

# Create database tables on startup
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Personal Expense Tracker API",
    description="A minimalist, self-contained personal expense tracker API",
    version="1.0.0"
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:8000").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Router endpoints
@app.get("/api/expenses", response_model=List[ExpenseResponse])
def list_expenses(
    category: Optional[str] = Query(None, description="Filter by category (Food, Transport, Bills, Other)"),
    db: Session = Depends(get_db)
):
    expenses = crud.get_expenses(db, category=category)
    return expenses

@app.post("/api/expenses", response_model=ExpenseResponse, status_code=status.HTTP_201_CREATED)
def add_expense(expense: ExpenseCreate, db: Session = Depends(get_db)):
    created = crud.create_expense(db, expense)
    return created

@app.delete("/api/expenses/{expense_id}", response_model=DeleteResponse)
def remove_expense(expense_id: int, db: Session = Depends(get_db)):
    deleted = crud.delete_expense(db, expense_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Expense not found")
    return {"message": "Expense successfully deleted", "id": expense_id}

@app.get("/api/summary", response_model=SummaryResponse)
def expense_summary(db: Session = Depends(get_db)):
    summary = crud.get_summary(db)
    return summary

# Serve frontend static files
frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../frontend"))
if os.path.exists(frontend_dir):
    app.mount("/css", StaticFiles(directory=os.path.join(frontend_dir, "css")), name="css")
    app.mount("/js", StaticFiles(directory=os.path.join(frontend_dir, "js")), name="js")

    @app.get("/")
    def serve_index():
        return FileResponse(os.path.join(frontend_dir, "index.html"))
