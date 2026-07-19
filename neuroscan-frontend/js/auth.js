import { apiFetch } from './api.js';

/**
 * Redirects the user to the correct dashboard based on their role.
 * @param {string} role - The user's role ('patient', 'doctor', 'admin')
 */
export function redirectByRole(role) {
    if (role === 'patient') {
        window.location.href = 'patient-dashboard.html';
    } else if (role === 'doctor') {
        window.location.href = 'doctor-dashboard.html';
    } else if (role === 'admin') {
        window.location.href = 'admin-dashboard.html';
    } else {
        window.location.href = 'index.html';
    }
}

/**
 * Sends signup registration data to the backend.
 */
export async function signup(name, email, password, role, phone = null, doctorSpecialty = null) {
    const payload = {
        name,
        email,
        password,
        role,
        phone: phone || null,
        doctor_specialty: doctorSpecialty || null
    };

    return await apiFetch('/auth/register', {
        method: 'POST',
        body: JSON.stringify(payload)
    });
}

/**
 * Log in a user and store their token, then fetch user profile and redirect.
 */
export async function login(email, password) {
    const payload = { email, password };
    const data = await apiFetch('/auth/login', {
        method: 'POST',
        body: JSON.stringify(payload)
    });

    if (data && data.access_token) {
        localStorage.setItem('token', data.access_token);
        
        // Fetch the user profile to determine their role
        const profile = await apiFetch('/auth/me');
        redirectByRole(profile.role);
        return profile;
    } else {
        throw new Error('Authentication failed: missing token.');
    }
}

/**
 * Log out the user by clearing local storage and redirecting to the index page.
 */
export function logout() {
    localStorage.removeItem('token');
    window.location.href = 'index.html';
}

/**
 * Protects page access by checking authentication and verifying user roles.
 * @param {string[]} allowedRoles - List of authorized roles (e.g. ['doctor', 'admin'])
 * @returns {Promise<Object>} The verified user profile.
 */
export async function protectPage(allowedRoles = []) {
    const token = localStorage.getItem('token');
    if (!token) {
        window.location.href = 'login.html';
        return null;
    }

    try {
        const user = await apiFetch('/auth/me');
        if (allowedRoles.length > 0 && !allowedRoles.includes(user.role)) {
            // User does not have permissions for this page; send them to their dashboard
            redirectByRole(user.role);
            return null;
        }
        return user;
    } catch (error) {
        console.error('Authentication check failed:', error);
        localStorage.removeItem('token');
        window.location.href = 'login.html';
        return null;
    }
}
