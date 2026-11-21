from typing import List, Optional
from sqlalchemy.orm import Session
from backend.models import ExpenseModel
from backend.schemas import ExpenseCreate

def get_expenses(db: Session, category: Optional[str] = None) -> List[ExpenseModel]:
    query = db.query(ExpenseModel)
    if category and category != "All" and category != "All Categories":
        query = query.filter(ExpenseModel.category == category)
    return query.order_by(ExpenseModel.date.desc(), ExpenseModel.id.desc()).all()

def create_expense(db: Session, expense: ExpenseCreate) -> ExpenseModel:
    db_expense = ExpenseModel(
        title=expense.title,
        amount=expense.amount,
        category=expense.category,
        date=expense.date
    )
    db.add(db_expense)
    db.commit()
    db.refresh(db_expense)
    return db_expense

def delete_expense(db: Session, expense_id: int) -> Optional[ExpenseModel]:
    db_expense = db.query(ExpenseModel).filter(ExpenseModel.id == expense_id).first()
    if not db_expense:
        return None
    db.delete(db_expense)
    db.commit()
    return db_expense

def get_summary(db: Session) -> dict:
    expenses = db.query(ExpenseModel).all()
    categories = ["Food", "Transport", "Bills", "Other"]
    breakdown = {cat: 0.0 for cat in categories}
    total_spend = 0.0

    for exp in expenses:
        total_spend += exp.amount
        if exp.category in breakdown:
            breakdown[exp.category] += exp.amount
        else:
            # Fallback if any custom category exists
            breakdown[exp.category] = breakdown.get(exp.category, 0.0) + exp.amount

    return {
        "total_spend": round(total_spend, 2),
        "category_breakdown": {k: round(v, 2) for k, v in breakdown.items()}
    }
