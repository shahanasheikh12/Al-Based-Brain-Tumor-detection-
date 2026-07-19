import { protectPage, logout } from './auth.js';
import { apiFetch } from './api.js';

// Cached Admin Profile Details
let currentUser = null;
let roleChartInstance = null;
let classChartInstance = null;

// DOM Elements
const welcomeTitle = document.getElementById('welcomeTitle');
const userEmail = document.getElementById('userEmail');
const userCreated = document.getElementById('userCreated');
const usersBody = document.getElementById('usersBody');
const alertBox = document.getElementById('alertBox');
const btnLogout = document.getElementById('btnLogout');

// Filter Inputs
const searchUser = document.getElementById('searchUser');
const filterRole = document.getElementById('filterRole');

// Stats Counters
const statUsersCount = document.getElementById('statUsersCount');
const statTotalScans = document.getElementById('statTotalScans');

// =========================================================================
// RUN INITIALIZATION
// =========================================================================
async function init() {
    currentUser = await protectPage(['admin']);
    if (!currentUser) return;

    // 1. Populate Profile Card
    welcomeTitle.textContent = `Welcome, ${currentUser.name}`;
    userEmail.textContent = currentUser.email;
    
    const regDate = new Date(currentUser.created_at);
    userCreated.textContent = regDate.toLocaleDateString(undefined, {
        year: 'numeric', month: 'long', day: 'numeric'
    });

    // 2. Fetch Initial Datasets
    await refreshDashboard();

    // 3. Setup Filter Listeners
    searchUser.addEventListener('input', debounce(refreshUsers, 300));
    filterRole.addEventListener('change', refreshUsers);
}

// =========================================================================
// REFRESH DATA & ANALYTICS
// =========================================================================
async function refreshDashboard() {
    hideAlert();
    try {
        // Run concurrent users list and analytics aggregates fetching
        const [users, analytics] = await Promise.all([
            fetchUsersList(),
            apiFetch('/admin/analytics')
        ]);
        
        renderUsers(users);
        renderAnalytics(analytics);
    } catch (err) {
        console.error('Failed to load admin dashboard datasets:', err);
        showAlert('Could not refresh administrative dashboard data.', 'error');
    }
}

// =========================================================================
// USERS SEARCH / FILTER LIST REFRESHEMENT
// =========================================================================
async function refreshUsers() {
    try {
        const users = await fetchUsersList();
        renderUsers(users);
    } catch (err) {
        console.error('Failed to filter users register:', err);
        showAlert('Could not filter users list. Please try again.', 'error');
    }
}

async function fetchUsersList() {
    const q = searchUser.value.trim();
    const role = filterRole.value;
    
    let endpoint = '/admin/users';
    const params = [];
    if (q) params.push(`q=${encodeURIComponent(q)}`);
    if (role) params.push(`role=${encodeURIComponent(role)}`);
    
    if (params.length > 0) {
        endpoint += `?${params.join('&')}`;
    }
    
    return await apiFetch(endpoint);
}

// =========================================================================
// RENDER USERS TABLE
// =========================================================================
function renderUsers(users) {
    usersBody.innerHTML = '';
    
    if (!users || users.length === 0) {
        usersBody.innerHTML = `
            <tr>
                <td colspan="5" style="text-align: center; color: var(--text-muted); padding: 30px;">
                    🔍 No registered users match your search parameters.
                </td>
            </tr>
        `;
        return;
    }

    users.forEach(user => {
        const tr = document.createElement('tr');
        
        const isMe = user.id === currentUser.id;
        const disabledAttr = isMe ? 'disabled' : '';
        const selectTooltip = isMe ? 'title="Administrators cannot demote their own credentials"' : '';
        
        const dateStr = new Date(user.created_at).toLocaleDateString(undefined, {
            year: 'numeric', month: 'short', day: 'numeric'
        });

        tr.innerHTML = `
            <td class="mono" style="font-weight: 700;">#${user.id}</td>
            <td style="font-weight: 600; color: var(--navy);">${user.name} ${isMe ? '<span style="font-size: 0.75rem; color: var(--teal); font-weight: normal;">(You)</span>' : ''}</td>
            <td class="mono">${user.email}</td>
            <td>
                <select class="filter-control role-select-dropdown" data-id="${user.id}" ${disabledAttr} ${selectTooltip} style="padding: 4px 8px; font-size: 0.8125rem; width: 120px;">
                    <option value="patient" ${user.role === 'patient' ? 'selected' : ''}>Patient</option>
                    <option value="doctor" ${user.role === 'doctor' ? 'selected' : ''}>Doctor</option>
                    <option value="admin" ${user.role === 'admin' ? 'selected' : ''}>Admin</option>
                </select>
            </td>
            <td>${dateStr}</td>
        `;
        
        // Add change event listener for inline role changes
        if (!isMe) {
            tr.querySelector('.role-select-dropdown').addEventListener('change', async (e) => {
                const newRole = e.target.value;
                await changeUserRole(user.id, newRole);
            });
        }
        
        usersBody.appendChild(tr);
    });
}

// =========================================================================
// CALL PATCH UPDATE FOR USER ROLES
// =========================================================================
async function changeUserRole(userId, role) {
    hideAlert();
    try {
        const response = await apiFetch(`/admin/users/${userId}`, {
            method: 'PATCH',
            body: JSON.stringify({ role })
        });
        
        if (response) {
            showAlert(`User ID #${userId} role successfully elevated/modified to: ${role}.`, 'success');
            await refreshDashboard();
        }
    } catch (err) {
        console.error('Failed to change user credentials:', err);
        showAlert(err.message || 'Credential modification failed. Please try again.', 'error');
        // Re-fetch users to revert dropdown state in case of failure
        await refreshUsers();
    }
}

// =========================================================================
// RENDER ADMIN CHARTS (CHART.JS)
// =========================================================================
function renderAnalytics(analytics) {
    if (!analytics) return;
    
    // Set counters
    statTotalScans.textContent = analytics.total_predictions || 0;
    
    // Calculate total users count
    const rolesMap = analytics.users_by_role || {};
    const totalUsersCount = Object.values(rolesMap).reduce((a, b) => a + b, 0);
    statUsersCount.textContent = totalUsersCount;

    // --- 1. User Registry Doughnut Chart ---
    if (roleChartInstance) roleChartInstance.destroy();
    const roleCtx = document.getElementById('roleChart').getContext('2d');
    roleChartInstance = new Chart(roleCtx, {
        type: 'doughnut',
        data: {
            labels: ['Patients', 'Doctors', 'Admins'],
            datasets: [{
                data: [rolesMap.patient || 0, rolesMap.doctor || 0, rolesMap.admin || 0],
                backgroundColor: ['#2E7D9A', '#3B82F6', '#EF4444'],
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'bottom' }
            }
        }
    });

    // --- 2. Predictions Class Distribution Bar Chart ---
    const classDistribution = analytics.class_distribution || {};
    const classes = ['notumor', 'glioma', 'meningioma', 'pituitary'];
    const classLabels = ['No Tumor', 'Glioma', 'Meningioma', 'Pituitary'];
    const classValues = classes.map(c => classDistribution[c] || 0);

    if (classChartInstance) classChartInstance.destroy();
    const classCtx = document.getElementById('classChart').getContext('2d');
    classChartInstance = new Chart(classCtx, {
        type: 'bar',
        data: {
            labels: classLabels,
            datasets: [{
                label: 'Platform Diagnostics run',
                data: classValues,
                backgroundColor: ['#10B981', '#EF4444', '#F59E0B', '#2E7D9A'],
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                y: { beginAtZero: true, ticks: { precision: 0 } }
            }
        }
    });
}

// =========================================================================
// DEBOUNCE UTILITY FOR QUICK SEARCH INPUTS
// =========================================================================
function debounce(fn, delay) {
    let timeout;
    return function (...args) {
        clearTimeout(timeout);
        timeout = setTimeout(() => fn.apply(this, args), delay);
    };
}

// =========================================================================
// ALERT HANDLING
// =========================================================================
function showAlert(message, type = 'info') {
    alertBox.textContent = message;
    alertBox.className = `alert alert-${type}`;
    alertBox.style.display = 'block';
}

function hideAlert() {
    alertBox.style.display = 'none';
}

btnLogout.addEventListener('click', logout);

// Initialize Page
init();
