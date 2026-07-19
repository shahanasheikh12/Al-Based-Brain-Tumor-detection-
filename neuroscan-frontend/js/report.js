import { apiFetch, showToast } from './api.js';
import { API_BASE_URL } from './config.js';

const HOST_URL = API_BASE_URL.replace('/api/v1', '');

// DOM Elements
const loadingPanel = document.getElementById('loadingPanel');
const reportCard = document.getElementById('reportCard');
const alertBox = document.getElementById('alertBox');

const metaPredictionId = document.getElementById('metaPredictionId');
const metaPatientId = document.getElementById('metaPatientId');
const metaCreated = document.getElementById('metaCreated');

const predictedBadge = document.getElementById('predictedBadge');
const confidenceProgress = document.getElementById('confidenceProgress');
const confidenceText = document.getElementById('confidenceText');
const btnTabSegmentation = document.getElementById('btnTabSegmentation');
const viewerImage = document.getElementById('viewerImage');

const reviewStatusBadge = document.getElementById('reviewStatusBadge');
const reviewNotesText = document.getElementById('reviewNotesText');

// Image Paths Caching
let reportPaths = { original: '', segmentation: '', heatmap: '' };
let currentUser = null;

// =========================================================================
// RUN INITIALIZATION
// =========================================================================
async function init() {
    // Extract 'id' query parameter from URL
    const urlParams = new URLSearchParams(window.location.search);
    const predictionId = urlParams.get('id');

    if (!predictionId) {
        showError('Missing prediction identifier in the report URL query parameters.');
        return;
    }

    try {
        // Fetch user and prediction concurrently
        const [user, prediction] = await Promise.all([
            apiFetch('/auth/me').catch(err => {
                console.error('Failed to load user info:', err);
                return null;
            }),
            apiFetch(`/predictions/${predictionId}`)
        ]);
        
        currentUser = user;
        if (prediction) {
            renderReport(prediction);
        }
    } catch (err) {
        console.error('Failed to load scan report details:', err);
        showError(err.message || 'Could not retrieve diagnostic scan report records.');
    }
}

// =========================================================================
// RENDER REPORT VALUES
// =========================================================================
function renderReport(prediction) {
    // 1. Populate Case Metadata
    metaPredictionId.textContent = `#${prediction.id}`;
    metaPatientId.textContent = `Patient Reference (ID: ${prediction.patient_id})`;
    
    const regDate = new Date(prediction.created_at);
    metaCreated.textContent = regDate.toLocaleDateString(undefined, {
        year: 'numeric', month: 'long', day: 'numeric', hour: '2-digit', minute: '2-digit'
    });

    // 2. Map Image Paths
    reportPaths.original = `${HOST_URL}${prediction.original_image_path}`;
    reportPaths.heatmap = `${HOST_URL}${prediction.heatmap_path}`;
    reportPaths.segmentation = prediction.mask_overlay_path ? `${HOST_URL}${prediction.mask_overlay_path}` : '';

    // Set Default Viewer layer
    viewerImage.src = reportPaths.original;

    // 3. Predicted Class Label Mapping
    const classLabels = {
        'notumor': 'No Tumor Detected',
        'glioma': 'Glioma Tumor Detected',
        'meningioma': 'Meningioma Tumor Detected',
        'pituitary': 'Pituitary Tumor Detected'
    };

    const predClass = prediction.predicted_class;
    predictedBadge.textContent = classLabels[predClass] || predClass;
    predictedBadge.className = 'badge';
    if (predClass === 'notumor') {
        predictedBadge.classList.add('badge-success');
    } else {
        predictedBadge.classList.add('badge-error');
    }

    // 4. Progress Confidence Gauges
    const confidencePct = (prediction.confidence_score * 100).toFixed(1);
    confidenceText.textContent = `${confidencePct}%`;
    confidenceProgress.style.width = `${confidencePct}%`;
    if (predClass === 'notumor') {
        confidenceProgress.style.backgroundColor = 'var(--success)';
    } else {
        confidenceProgress.style.backgroundColor = 'var(--error)';
    }

    // 5. Manage Tumor Segmentation Tab
    if (!prediction.mask_overlay_path) {
        btnTabSegmentation.classList.add('disabled');
        btnTabSegmentation.disabled = true;
    } else {
        btnTabSegmentation.classList.remove('disabled');
        btnTabSegmentation.disabled = false;
    }

    // 6. Clinician Verdict Reviews status
    const status = prediction.doctor_review_status;
    reviewStatusBadge.className = 'status-pill'; // Reset classes
    
    if (status === 'pending') {
        reviewStatusBadge.classList.add('status-pending');
        reviewStatusBadge.textContent = 'Pending Radiologist Review';
        reviewNotesText.textContent = 'No clinical review notes have been submitted for this case file yet.';
    } else if (status === 'confirmed') {
        reviewStatusBadge.classList.add('status-confirmed');
        reviewStatusBadge.textContent = 'Verdict: Confirmed by Neuroradiologist';
        reviewNotesText.textContent = prediction.doctor_notes || 'Confirmed without additional comments.';
    } else if (status === 'overridden') {
        reviewStatusBadge.classList.add('status-overridden');
        reviewStatusBadge.textContent = 'Verdict: Overridden by Neuroradiologist';
        reviewNotesText.textContent = prediction.doctor_notes || 'Overridden. Note text is missing.';
    }

    // 7. Manage PDF Generation & Download Actions
    const btnGenerateReport = document.getElementById('btnGenerateReport');
    const btnDownloadReport = document.getElementById('btnDownloadReport');

    // Reset visibility
    btnGenerateReport.style.display = 'none';
    btnDownloadReport.style.display = 'none';

    if (prediction.pdf_path) {
        // Report already exists: show download link
        btnDownloadReport.href = `${HOST_URL}${prediction.pdf_path}`;
        btnDownloadReport.style.display = 'inline-flex';
    } else {
        // Report does not exist yet: check role permissions
        if (currentUser && (currentUser.role === 'doctor' || currentUser.role === 'admin')) {
            btnGenerateReport.style.display = 'inline-flex';
            
            // Wire generate button event
            btnGenerateReport.onclick = async () => {
                btnGenerateReport.disabled = true;
                btnGenerateReport.textContent = 'Generating PDF...';
                try {
                    const report = await apiFetch(`/reports/${prediction.id}/generate`, {
                        method: 'POST'
                    });
                    if (report && report.pdf_path) {
                        btnGenerateReport.style.display = 'none';
                        btnDownloadReport.href = `${HOST_URL}${report.pdf_path}`;
                        btnDownloadReport.style.display = 'inline-flex';
                        showToast('Report generated successfully.', 'success');
                    }
                } catch (err) {
                    console.error('PDF generation failed:', err);
                    alert(err.message || 'Failed to generate clinical PDF report.');
                } finally {
                    btnGenerateReport.disabled = false;
                    btnGenerateReport.textContent = 'Generate PDF';
                }
            };
        } else {
            // Patient view and no report generated yet: display status message
            const warningMsg = document.createElement('span');
            warningMsg.style.fontSize = '0.8125rem';
            warningMsg.style.color = 'var(--text-muted)';
            warningMsg.style.fontStyle = 'italic';
            warningMsg.style.alignSelf = 'center';
            warningMsg.id = 'reportPendingText';
            warningMsg.textContent = 'Clinical PDF report not generated yet by hospital staff.';
            
            // Remove previous if exists
            const prev = document.getElementById('reportPendingText');
            if (prev) prev.remove();
            
            btnGenerateReport.parentNode.appendChild(warningMsg);
        }
    }

    // Hide Loader & Display Card
    loadingPanel.style.display = 'none';
    reportCard.style.display = 'block';
}

// =========================================================================
// TAB SELECT SWITCH EVENTS (REPORT VIEWER)
// =========================================================================
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
        const tab = e.target.getAttribute('data-tab');
        
        // Remove active class from other buttons
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        e.target.classList.add('active');
        
        // Switch image source in the diagnostic frame viewer
        if (tab === 'original') {
            viewerImage.src = reportPaths.original;
        } else if (tab === 'segmentation') {
            if (reportPaths.segmentation) {
                viewerImage.src = reportPaths.segmentation;
            }
        } else if (tab === 'heatmap') {
            viewerImage.src = reportPaths.heatmap;
        }
    });
});

// =========================================================================
// ERROR STATE RENDERING
// =========================================================================
function showError(message) {
    loadingPanel.style.display = 'none';
    alertBox.textContent = message;
    alertBox.className = 'alert alert-error';
    alertBox.style.display = 'block';
}

// Kickoff
init();
