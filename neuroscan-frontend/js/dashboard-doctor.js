import { protectPage, logout } from './auth.js';
import { apiFetch } from './api.js';
import { API_BASE_URL } from './config.js';

const HOST_URL = API_BASE_URL.replace('/api/v1', '');

// Cached State
let currentUser = null;
let queueData = [];
let sortField = 'date';
let sortAsc = false;
let selectedPrediction = null;

// Chart Instances
let classChartInstance = null;
let trendChartInstance = null;

// DOM Elements
const welcomeTitle = document.getElementById('welcomeTitle');
const userEmail = document.getElementById('userEmail');
const userSpecialty = document.getElementById('userSpecialty');
const userCreated = document.getElementById('userCreated');
const queueBody = document.getElementById('queueBody');
const alertBox = document.getElementById('alertBox');
const btnLogout = document.getElementById('btnLogout');

// Stats Counters
const statPendingCount = document.getElementById('statPendingCount');
const statTotalCount = document.getElementById('statTotalCount');

// Modal Elements
const reviewModal = document.getElementById('reviewModal');
const btnModalClose = document.getElementById('btnModalClose');
const modalPatientInfo = document.getElementById('modalPatientInfo');
const modalPredictedClass = document.getElementById('modalPredictedClass');
const modalConfidenceScore = document.getElementById('modalConfidenceScore');
const modalViewerImage = document.getElementById('modalViewerImage');
const modalTabSegmentation = document.getElementById('modalTabSegmentation');
const reviewForm = document.getElementById('reviewForm');
const reviewNotes = document.getElementById('reviewNotes');
const btnReviewCancel = document.getElementById('btnReviewCancel');
const btnReviewSubmit = document.getElementById('btnReviewSubmit');

// Modal tab paths caching
let modalPaths = { original: '', segmentation: '', heatmap: '' };

// =========================================================================
// RUN INITIALIZATION
// =========================================================================
async function init() {
    currentUser = await protectPage(['doctor']);
    if (!currentUser) return;

    // 1. Populate Profile Card
    welcomeTitle.textContent = `Welcome, Dr. ${currentUser.name}`;
    userEmail.textContent = currentUser.email;
    userSpecialty.textContent = currentUser.doctor_specialty || 'Radiologist / General Practitioner';
    
    const regDate = new Date(currentUser.created_at);
    userCreated.textContent = regDate.toLocaleDateString(undefined, {
        year: 'numeric', month: 'long', day: 'numeric'
    });

    // 2. Fetch queue and analytics
    await refreshDashboard();
    
    // 3. Setup Sort Event Listeners
    document.querySelectorAll('#queueTable th[data-sort]').forEach(th => {
        th.addEventListener('click', () => {
            const field = th.getAttribute('data-sort');
            sortQueue(field);
        });
    });
}

// =========================================================================
// REFRESH DATA & ANALYTICS
// =========================================================================
async function refreshDashboard() {
    hideAlert();
    try {
        // Fetch queue and analytics concurrently
        const [queue, analytics] = await Promise.all([
            apiFetch('/doctor/queue'),
            apiFetch('/doctor/analytics')
        ]);
        
        queueData = queue || [];
        sortQueue('date', true); // render queue and sort descending
        
        renderAnalytics(analytics);
    } catch (err) {
        console.error('Failed to load doctor dashboard datasets:', err);
        showAlert('Could not refresh dashboard datasets. Please try again.', 'error');
    }
}

// =========================================================================
// SORT WORKLIST QUEUE TABLE
// =========================================================================
function sortQueue(field, forceDesc = false) {
    if (forceDesc) {
        sortField = field;
        sortAsc = false;
    } else if (sortField === field) {
        sortAsc = !sortAsc;
    } else {
        sortField = field;
        sortAsc = true;
    }
    
    queueData.sort((a, b) => {
        let valA = a[field] || '';
        let valB = b[field] || '';
        
        if (field === 'patient') {
            valA = a.patient_name.toLowerCase();
            valB = b.patient_name.toLowerCase();
        } else if (field === 'class') {
            valA = a.predicted_class.toLowerCase();
            valB = b.predicted_class.toLowerCase();
        } else if (field === 'confidence') {
            valA = a.confidence_score;
            valB = b.confidence_score;
        } else if (field === 'date') {
            valA = new Date(a.created_at);
            valB = new Date(b.created_at);
        }
        
        if (valA < valB) return sortAsc ? -1 : 1;
        if (valA > valB) return sortAsc ? 1 : -1;
        return 0;
    });
    
    // Update header icons styling
    document.querySelectorAll('#queueTable th[data-sort]').forEach(th => {
        const f = th.getAttribute('data-sort');
        if (f === sortField) {
            th.textContent = th.textContent.split(' ')[0] + (sortAsc ? ' ⬆' : ' ⬇');
        } else {
            th.textContent = th.textContent.split(' ')[0] + ' ⇅';
        }
    });

    renderQueue(queueData);
}

// =========================================================================
// RENDER QUEUE
// =========================================================================
function renderQueue(queue) {
    queueBody.innerHTML = '';
    statPendingCount.textContent = queue.length;
    
    if (queue.length === 0) {
        queueBody.innerHTML = `
            <tr>
                <td colspan="5" style="text-align: center; color: var(--text-muted); padding: 40px;">
                    🎉 Congratulations! Your pending diagnostic worklist queue is completely clear.
                </td>
            </tr>
        `;
        return;
    }

    const classLabels = {
        'notumor': 'No Tumor Detected',
        'glioma': 'Glioma',
        'meningioma': 'Meningioma',
        'pituitary': 'Pituitary'
    };

    queue.forEach(item => {
        const tr = document.createElement('tr');
        
        const badgeClass = item.predicted_class === 'notumor' ? 'badge-success' : 'badge-error';
        const displayClass = classLabels[item.predicted_class] || item.predicted_class;
        const confidencePct = (item.confidence_score * 100).toFixed(1);
        const dateStr = new Date(item.created_at).toLocaleDateString(undefined, {
            year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'
        });

        tr.innerHTML = `
            <td style="font-weight: 600; color: var(--navy);">${item.patient_name} <span class="mono" style="font-size: 0.75rem; color: var(--text-muted); font-weight: normal;">(ID: ${item.patient_id})</span></td>
            <td><span class="badge ${badgeClass}" style="font-size: 0.75rem; padding: 4px 10px;">${displayClass}</span></td>
            <td class="mono" style="font-weight: 700;">${confidencePct}%</td>
            <td>${dateStr}</td>
            <td>
                <button class="btn btn-primary btn-review" data-id="${item.id}" style="font-size: 0.75rem; padding: 6px 12px;">
                    Review Scan
                </button>
            </td>
        `;
        
        // Add click event for review modal trigger
        tr.querySelector('.btn-review').addEventListener('click', () => openReviewModal(item));
        queueBody.appendChild(tr);
    });
}

// =========================================================================
// RENDER ANALYTICS CHARTS (CHART.JS)
// =========================================================================
function renderAnalytics(analytics) {
    if (!analytics) return;
    
    // Aggregate overall scans counts
    const distribution = analytics.class_distribution || {};
    const totalPredictionsCount = Object.values(distribution).reduce((a, b) => a + b, 0);
    statTotalCount.textContent = totalPredictionsCount;
    
    // --- 1. Class Distribution Bar Chart ---
    const classLabelsMap = {
        'notumor': 'No Tumor',
        'glioma': 'Glioma',
        'meningioma': 'Meningioma',
        'pituitary': 'Pituitary'
    };
    const classes = ['notumor', 'glioma', 'meningioma', 'pituitary'];
    const classLabels = classes.map(c => classLabelsMap[c]);
    const classValues = classes.map(c => distribution[c] || 0);

    if (classChartInstance) classChartInstance.destroy();
    const classCtx = document.getElementById('classChart').getContext('2d');
    classChartInstance = new Chart(classCtx, {
        type: 'bar',
        data: {
            labels: classLabels,
            datasets: [{
                label: 'Prediction Counts',
                data: classValues,
                backgroundColor: ['#10B981', '#EF4444', '#F59E0B', '#2E7D9A'],
                borderRadius: 6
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

    // --- 2. Chronological Timeline Line Chart ---
    const trend = analytics.trend || [];
    const trendDates = trend.map(t => t.date);
    const trendCounts = trend.map(t => t.count);

    if (trendChartInstance) trendChartInstance.destroy();
    const trendCtx = document.getElementById('trendChart').getContext('2d');
    trendChartInstance = new Chart(trendCtx, {
        type: 'line',
        data: {
            labels: trendDates,
            datasets: [{
                label: 'Scans Analyzed',
                data: trendCounts,
                borderColor: '#2E7D9A',
                backgroundColor: 'rgba(46, 125, 154, 0.1)',
                fill: true,
                tension: 0.3,
                borderWidth: 2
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
// OPEN REVIEW MODAL
// =========================================================================
function openReviewModal(prediction) {
    selectedPrediction = prediction;
    
    // Clear previous form states
    reviewNotes.value = '';
    document.querySelector('input[name="reviewStatus"][value="confirmed"]').checked = true;
    
    // Map paths
    modalPaths.original = `${HOST_URL}${prediction.original_image_path}`;
    modalPaths.heatmap = `${HOST_URL}${prediction.heatmap_path}`;
    modalPaths.segmentation = prediction.mask_overlay_path ? `${HOST_URL}${prediction.mask_overlay_path}` : '';
    
    // Reset view layer to Original Scan
    modalViewerImage.src = modalPaths.original;
    document.querySelectorAll('#modalTabGroup .tab-btn').forEach(btn => {
        if (btn.getAttribute('data-tab') === 'original') {
            btn.classList.add('active');
        } else {
            btn.classList.remove('active');
        }
    });

    // Toggle segmentation tab availability
    if (!prediction.mask_overlay_path) {
        modalTabSegmentation.classList.add('disabled');
        modalTabSegmentation.disabled = true;
    } else {
        modalTabSegmentation.classList.remove('disabled');
        modalTabSegmentation.disabled = false;
    }

    // Set textual properties
    modalPatientInfo.textContent = `Patient: ${prediction.patient_name} (ID: ${prediction.patient_id}) | Uploaded Date: ${new Date(prediction.created_at).toLocaleDateString()}`;
    
    const classLabels = {
        'notumor': 'No Tumor Detected',
        'glioma': 'Glioma Tumor',
        'meningioma': 'Meningioma Tumor',
        'pituitary': 'Pituitary Tumor'
    };
    modalPredictedClass.textContent = classLabels[prediction.predicted_class] || prediction.predicted_class;
    modalPredictedClass.className = 'badge';
    if (prediction.predicted_class === 'notumor') {
        modalPredictedClass.classList.add('badge-success');
    } else {
        modalPredictedClass.classList.add('badge-error');
    }
    
    modalConfidenceScore.textContent = `${(prediction.confidence_score * 100).toFixed(1)}% Confidence`;

    // Reveal Modal
    reviewModal.style.display = 'flex';
}

// =========================================================================
// CLOSE REVIEW MODAL
// =========================================================================
function closeReviewModal() {
    reviewModal.style.display = 'none';
    selectedPrediction = null;
}

btnModalClose.addEventListener('click', closeReviewModal);
btnReviewCancel.addEventListener('click', closeReviewModal);

// =========================================================================
// TAB SELECT SWITCH EVENTS (MODAL VIEWER)
// =========================================================================
document.querySelectorAll('#modalTabGroup .tab-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
        const tab = e.target.getAttribute('data-tab');
        
        // Remove active class from other buttons
        document.querySelectorAll('#modalTabGroup .tab-btn').forEach(b => b.classList.remove('active'));
        e.target.classList.add('active');
        
        // Switch image source in the diagnostic frame viewer
        if (tab === 'original') {
            modalViewerImage.src = modalPaths.original;
        } else if (tab === 'segmentation') {
            if (modalPaths.segmentation) {
                modalViewerImage.src = modalPaths.segmentation;
            }
        } else if (tab === 'heatmap') {
            modalViewerImage.src = modalPaths.heatmap;
        }
    });
});

// =========================================================================
// SUBMIT RADIOLOGIST REVIEW ASSESSMENT OVERRIDES
// =========================================================================
btnReviewSubmit.addEventListener('click', async (e) => {
    e.preventDefault();
    if (!selectedPrediction) return;

    const status = document.querySelector('input[name="reviewStatus"]:checked').value;
    const notes = reviewNotes.value.trim();

    if (!notes) {
        alert('Please provide clinical assessment notes explaining your diagnostic verdict.');
        reviewNotes.focus();
        return;
    }

    try {
        // Send review submission
        const payload = new FormData();
        payload.append('status_update', status);
        payload.append('notes', notes);
        
        const response = await apiFetch(`/predictions/${selectedPrediction.id}/review`, {
            method: 'PATCH',
            body: payload
        });
        
        if (response) {
            closeReviewModal();
            showAlert('Diagnostic review assessment committed successfully.', 'success');
            await refreshDashboard();
        }
    } catch (err) {
        console.error('Failed to submit prediction review:', err);
        alert(err.message || 'Verification submission failed. Please try again.');
    }
});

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
