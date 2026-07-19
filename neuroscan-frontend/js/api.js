import { API_BASE_URL } from './config.js';

/**
 * A fetch wrapper that automatically attaches the JWT token from localStorage to request headers.
 * @param {string} endpoint - The API endpoint path (e.g. '/auth/me') or full URL.
 * @param {Object} options - Fetch options.
 * @returns {Promise<any>} The parsed JSON response, or null if empty.
 */
export async function apiFetch(endpoint, options = {}) {
    const url = endpoint.startsWith('http') ? endpoint : `${API_BASE_URL}${endpoint}`;
    
    // Initialize headers object if not present
    options.headers = options.headers || {};
    
    // Set content type to JSON by default if body is present and not FormData
    if (options.body && !(options.body instanceof FormData) && !options.headers['Content-Type']) {
        options.headers['Content-Type'] = 'application/json';
    }
    
    // Retrieve stored JWT and inject into Authorization header
    const token = localStorage.getItem('token');
    if (token) {
        options.headers['Authorization'] = `Bearer ${token}`;
    }
    
    try {
        const response = await fetch(url, options);
        
        // Handle 401 Unauthorized globally (e.g., token expired or invalid)
        if (response.status === 401) {
            localStorage.removeItem('token');
            const path = window.location.pathname;
            // Prevent redirection loop if already on guest pages
            if (!path.endsWith('login.html') && !path.endsWith('signup.html') && !path.endsWith('index.html') && path !== '/') {
                window.location.href = 'login.html?expired=true';
                return null;
            }
        }
        
        // Handle other non-ok HTTP statuses
        if (!response.ok) {
            let errorMsg = `Request failed with status ${response.status}`;
            try {
                const errorJson = await response.json();
                errorMsg = errorJson.detail || errorJson.message || errorMsg;
            } catch (e) {
                // Not a JSON response
            }
            throw new Error(errorMsg);
        }
        
        // Return parsed JSON if content type is JSON
        const contentType = response.headers.get('content-type');
        if (contentType && contentType.includes('application/json')) {
            return await response.json();
        }
        
        return null;
    } catch (error) {
        console.error('API request error:', error);
        throw error;
    }
}

/**
 * Creates and displays a clinical feedback toast notification.
 * @param {string} message - The message content.
 * @param {string} type - Toast semantic type ('success', 'error', 'info').
 */
export function showToast(message, type = 'success') {
    let container = document.getElementById('toastContainer');
    if (!container) {
        container = document.createElement('div');
        container.id = 'toastContainer';
        container.className = 'toast-container';
        document.body.appendChild(container);
    }
    
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    
    container.appendChild(toast);
    
    // Automatically fade out and remove from DOM after 3 seconds
    setTimeout(() => {
        toast.remove();
        if (container.children.length === 0) {
            container.remove();
        }
    }, 3000);
}
