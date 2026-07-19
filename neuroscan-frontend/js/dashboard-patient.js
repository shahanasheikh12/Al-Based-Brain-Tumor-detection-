import { protectPage, logout } from './auth.js';
import { apiFetch } from './api.js';
import { API_BASE_URL } from './config.js';

const HOST_URL = API_BASE_URL.replace('/api/v1', '');

// DOM Elements
const welcomeTitle = document.getElementById('welcomeTitle');
const userEmail = document.getElementById('userEmail');
const userPhone = document.getElementById('userPhone');
const userCreated = document.getElementById('userCreated');
const scansContainer = document.getElementById('scansContainer');
const alertBox = document.getElementById('alertBox');
const btnLogout = document.getElementById('btnLogout');

// =========================================================================
// RUN INITIALIZATION & PROTECTION
// =========================================================================
async function init() {
    const user = await protectPage(['patient']);
    if (!user) return;

    // 1. Populate Profile Card
    welcomeTitle.textContent = `Welcome, ${user.name}`;
    userEmail.textContent = user.email;
    userPhone.textContent = user.phone || 'Not provided';
    
    const regDate = new Date(user.created_at);
    userCreated.textContent = regDate.toLocaleDateString(undefined, {
        year: 'numeric', month: 'long', day: 'numeric'
    });

    // 2. Fetch Patient MRI Scans History
    try {
        const scans = await apiFetch(`/predictions/patient/${user.id}`);
        renderScans(scans);
    } catch (err) {
        console.error('Failed to fetch patient scan records:', err);
        showAlert('Could not load MRI scan records. Please reload the page.', 'error');
    }
}

// =========================================================================
// RENDER MRI SCAN RECORDS
// =========================================================================
function renderScans(scans) {
    scansContainer.innerHTML = ''; // clear loading state
    
    if (!scans || scans.length === 0) {
        // Render Empty State
        scansContainer.innerHTML = `
            <div class="empty-state" style="grid-column: 1 / -1;">
                <svg class="empty-state-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10" />
                </svg>
                <h4 style="color: var(--navy); margin-bottom: 8px;">No Scan Reports Available</h4>
                <p style="margin-bottom: 20px;">You have no active MRI brain scans associated with your patient account.</p>
                <a href="upload.html" class="btn btn-primary">Analyze A New Scan</a>
            </div>
        `;
        return;
    }

    const classLabels = {
        'notumor': 'No Tumor Detected',
        'glioma': 'Glioma Tumor',
        'meningioma': 'Meningioma Tumor',
        'pituitary': 'Pituitary Tumor'
    };

    scans.forEach(scan => {
        const card = document.createElement('div');
        card.className = 'scan-card';
        
        // Thumbnails path
        const thumbUrl = `${HOST_URL}${scan.original_image_path}`;
        
        // Badge color class mapping
        const badgeClass = scan.predicted_class === 'notumor' ? 'badge-success' : 'badge-error';
        const displayClass = classLabels[scan.predicted_class] || scan.predicted_class;
        
        // Formatted scan upload date
        const scanDate = new Date(scan.created_at).toLocaleDateString(undefined, {
            year: 'numeric', month: 'short', day: 'numeric'
        });

        // Review Status Pill Mapping
        let statusClass = 'status-pending';
        let statusLabel = 'Pending Review';
        
        if (scan.doctor_review_status === 'confirmed') {
            statusClass = 'status-confirmed';
            statusLabel = 'Confirmed';
        } else if (scan.doctor_review_status === 'overridden') {
            statusClass = 'status-overridden';
            statusLabel = 'Overridden';
        }

        card.innerHTML = `
            <div class="scan-thumbnail-container">
                <img src="${thumbUrl}" alt="MRI axial scan thumbnail">
            </div>
            <div class="scan-card-body">
                <div>
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 8px;">
                        <span class="badge ${badgeClass}" style="font-size: 0.75rem; padding: 4px 10px;">${displayClass}</span>
                        <span class="status-pill ${statusClass}">${statusLabel}</span>
                    </div>
                    <h4 style="color: var(--navy); margin-top: 12px; font-size: 1rem;">MRI Axi-T2 Scan</h4>
                    <p style="font-size: 0.8125rem; color: var(--text-muted); margin-top: 4px;">Uploaded on ${scanDate}</p>
                </div>
                
                <a href="report.html?id=${scan.id}" class="btn btn-secondary" style="width: 100%; justify-content: center; font-size: 0.8125rem; padding: 8px 16px;">
                    View Diagnostic Report
                </a>
            </div>
        `;
        scansContainer.appendChild(card);
    });
}

// =========================================================================
// ALERT HANDLING
// =========================================================================
function showAlert(message, type = 'info') {
    alertBox.textContent = message;
    alertBox.className = `alert alert-${type}`;
    alertBox.style.display = 'block';
}

btnLogout.addEventListener('click', logout);

// Initialize Page
init();
