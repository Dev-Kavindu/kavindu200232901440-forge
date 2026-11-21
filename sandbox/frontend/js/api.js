const API_BASE = '/api';

class ApiService {
    static async getExpenses(category = 'All') {
        let url = `${API_BASE}/expenses`;
        if (category && category !== 'All' && category !== 'All Categories') {
            url += `?category=${encodeURIComponent(category)}`;
        }
        const response = await fetch(url);
        if (!response.ok) {
            throw new Error('Failed to fetch expenses');
        }
        return await response.json();
    }

    static async createExpense(expenseData) {
        const response = await fetch(`${API_BASE}/expenses`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(expenseData)
        });
        
        const data = await response.json();
        if (!response.ok) {
            let errorMsg = 'Failed to create expense';
            if (data.detail) {
                if (Array.isArray(data.detail)) {
                    errorMsg = data.detail.map(err => `${err.loc.join('.')}: ${err.msg}`).join(', ');
                } else {
                    errorMsg = data.detail;
                }
            }
            throw new Error(errorMsg);
        }
        return data;
    }

    static async deleteExpense(id) {
        const response = await fetch(`${API_BASE}/expenses/${id}`, {
            method: 'DELETE'
        });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Failed to delete expense');
        }
        return data;
    }

    static async getSummary() {
        const response = await fetch(`${API_BASE}/summary`);
        if (!response.ok) {
            throw new Error('Failed to fetch summary');
        }
        return await response.json();
    }
}
