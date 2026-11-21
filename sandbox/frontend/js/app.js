document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const expenseForm = document.getElementById('expense-form');
    const titleInput = document.getElementById('title');
    const amountInput = document.getElementById('amount');
    const categorySelect = document.getElementById('category');
    const dateInput = document.getElementById('date');

    const titleError = document.getElementById('title-error');
    const amountError = document.getElementById('amount-error');
    const categoryError = document.getElementById('category-error');
    const dateError = document.getElementById('date-error');

    const expenseTbody = document.getElementById('expense-tbody');
    const emptyState = document.getElementById('empty-state');
    const filterCategory = document.getElementById('filter-category');

    const totalSpendAmount = document.getElementById('total-spend-amount');
    const sumFood = document.getElementById('sum-food');
    const sumTransport = document.getElementById('sum-transport');
    const sumBills = document.getElementById('sum-bills');
    const sumOther = document.getElementById('sum-other');

    // Set default date to today
    const todayStr = new Date().toISOString().split('T')[0];
    dateInput.value = todayStr;

    // Initial load
    loadDashboard();

    // Event Listeners
    expenseForm.addEventListener('submit', handleAddExpense);
    filterCategory.addEventListener('change', () => {
        loadExpenses();
    });

    async function loadDashboard() {
        await Promise.all([
            loadExpenses(),
            loadSummary()
        ]);
    }

    async function loadExpenses() {
        try {
            const selectedFilter = filterCategory.value;
            const expenses = await ApiService.getExpenses(selectedFilter);
            renderExpenses(expenses);
        } catch (error) {
            console.error('Error loading expenses:', error);
        }
    }

    async function loadSummary() {
        try {
            const summary = await ApiService.getSummary();
            renderSummary(summary);
        } catch (error) {
            console.error('Error loading summary:', error);
        }
    }

    function renderSummary(summary) {
        totalSpendAmount.textContent = formatCurrency(summary.total_spend);
        const breakdown = summary.category_breakdown || {};
        sumFood.textContent = formatCurrency(breakdown['Food'] || 0);
        sumTransport.textContent = formatCurrency(breakdown['Transport'] || 0);
        sumBills.textContent = formatCurrency(breakdown['Bills'] || 0);
        sumOther.textContent = formatCurrency(breakdown['Other'] || 0);
    }

    function renderExpenses(expenses) {
        expenseTbody.innerHTML = '';
        if (!expenses || expenses.length === 0) {
            emptyState.classList.remove('hidden');
            return;
        }
        emptyState.classList.add('hidden');

        expenses.forEach(exp => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>${escapeHtml(exp.date)}</td>
                <td><strong>${escapeHtml(exp.title)}</strong></td>
                <td><span class="cat-badge ${exp.category.toLowerCase()}">${escapeHtml(exp.category)}</span></td>
                <td class="text-right">${formatCurrency(exp.amount)}</td>
                <td class="text-center">
                    <button class="delete-btn" data-id="${exp.id}" title="Delete expense">🗑️</button>
                </td>
            `;

            const deleteBtn = tr.querySelector('.delete-btn');
            deleteBtn.addEventListener('click', () => handleDelete(exp.id, exp.title));

            expenseTbody.appendChild(tr);
        });
    }

    async function handleAddExpense(e) {
        e.preventDefault();
        clearErrors();

        const title = titleInput.value.trim();
        const amount = parseFloat(amountInput.value);
        const category = categorySelect.value;
        const date = dateInput.value;

        let isValid = true;

        if (!title) {
            titleError.textContent = 'Title is required.';
            isValid = false;
        } else if (title.length > 100) {
            titleError.textContent = 'Title must be 100 characters or less.';
            isValid = false;
        }

        if (isNaN(amount) || amount <= 0) {
            amountError.textContent = 'Amount must be greater than 0.';
            isValid = false;
        }

        if (!category) {
            categoryError.textContent = 'Please select a valid category.';
            isValid = false;
        }

        if (!date) {
            dateError.textContent = 'Date is required.';
            isValid = false;
        }

        if (!isValid) return;

        try {
            await ApiService.createExpense({
                title,
                amount: parseFloat(amount.toFixed(2)),
                category,
                date
            });

            // Reset form fields (keeping today's date)
            titleInput.value = '';
            amountInput.value = '';
            categorySelect.value = '';
            dateInput.value = new Date().toISOString().split('T')[0];

            // Refresh dashboard
            await loadDashboard();
        } catch (error) {
            alert('Error adding expense: ' + error.message);
        }
    }

    async function handleDelete(id, title) {
        const confirmed = window.confirm(`Are you sure you want to delete "${title}"?`);
        if (!confirmed) return;

        try {
            await ApiService.deleteExpense(id);
            await loadDashboard();
        } catch (error) {
            alert('Error deleting expense: ' + error.message);
        }
    }

    function clearErrors() {
        titleError.textContent = '';
        amountError.textContent = '';
        categoryError.textContent = '';
        dateError.textContent = '';
    }

    function formatCurrency(amount) {
        return '$' + Number(amount).toFixed(2);
    }

    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }
});
