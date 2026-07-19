import { apiFetch } from './api.js';
import { API_BASE_URL } from './config.js';

// Extract the parent domain host (e.g., http://localhost:8000) from the API URL
const HOST_URL = API_BASE_URL.replace('/api/v1', '');

// Cached user details
let currentUser = null;
let selectedFile = null;
let currentPredictionId = null;

// DOM Elements
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const previewContainer = document.getElementById('previewContainer');
const imagePreview = document.getElementById('imagePreview');
const dicomPlaceholder = document.getElementById('dicomPlaceholder');
const fileName = document.getElementById('fileName');
const btnAnalyze = document.getElementById('btnAnalyze');
const loadingPanel = document.getElementById('loadingPanel');
const alertBox = document.getElementById('alertBox');
const resultsCard = document.getElementById('resultsCard');

const predictedBadge = document.getElementById('predictedBadge');
const confidenceProgress = document.getElementById('confidenceProgress');
const confidenceText = document.getElementById('confidenceText');
const warningBanner = document.getElementById('warningBanner');
const btnTabSegmentation = document.getElementById('btnTabSegmentation');
const viewerImage = document.getElementById('viewerImage');
const btnGenerateReport = document.getElementById('btnGenerateReport');

// Cache mapping prediction paths
let activePaths = {
    original: '',
    segmentation: '',
    heatmap: ''
};

// =========================================================================
// INITIALIZE
// =========================================================================
async function init() {
    try {
        currentUser = await apiFetch('/auth/me');
        // Adjust the Generate PDF button label based on user role
        if (btnGenerateReport && currentUser && currentUser.role === 'patient') {
            btnGenerateReport.textContent = 'View Report';
        }
    } catch (err) {
        console.error('Failed to load uploader user profile:', err);
    }
}

// =========================================================================
// DRAG AND DROP EVENTS
// =========================================================================
dropzone.addEventListener('click', () => fileInput.click());

dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
});

['dragleave', 'dragend'].forEach(event => {
    dropzone.addEventListener(event, () => {
        dropzone.classList.remove('dragover');
    });
});

dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    
    if (e.dataTransfer.files.length > 0) {
        handleFileSelection(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelection(e.target.files[0]);
    }
});

// =========================================================================
// FILE SELECTION HANDLING
// =========================================================================
function handleFileSelection(file) {
    selectedFile = file;
    fileName.textContent = file.name;
    
    // Reset views
    hideAlert();
    resultsCard.style.display = 'none';
    
    const ext = file.name.split('.').pop().toLowerCase();
    
    if (ext === 'dcm') {
        // Show DICOM graphic placeholder
        imagePreview.style.display = 'none';
        dicomPlaceholder.style.display = 'flex';
    } else if (['png', 'jpg', 'jpeg'].includes(ext)) {
        // Draw standard image file preview
        dicomPlaceholder.style.display = 'none';
        
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            imagePreview.style.display = 'block';
        };
        reader.readAsDataURL(file);
    } else {
        showAlert('Unsupported file format. Please upload PNG, JPG, JPEG, or DICOM files.', 'error');
        previewContainer.style.display = 'none';
        selectedFile = null;
        return;
    }
    
    previewContainer.style.display = 'block';
    // Scroll preview into view smoothly
    previewContainer.scrollIntoView({ behavior: 'smooth' });
}

// =========================================================================
// API UPLOAD ACTIONS
// =========================================================================
btnAnalyze.addEventListener('click', async () => {
    if (!selectedFile) return;
    
    hideAlert();
    resultsCard.style.display = 'none';
    
    // Assemble Multipart FormData payload
    const formData = new FormData();
    formData.append('file', selectedFile);
    
    let targetPatientId = null;
    if (currentUser && currentUser.role === 'doctor') {
        const patientInput = document.getElementById('patientSelect');
        const val = patientInput.value.trim();
        if (!val) {
            showAlert('Please specify the target Patient ID for this diagnosis record.', 'error');
            patientInput.focus();
            return;
        }
        targetPatientId = parseInt(val, 10);
        if (isNaN(targetPatientId)) {
            showAlert('Patient ID must be a numeric value.', 'error');
            return;
        }
    } else if (currentUser) {
        targetPatientId = currentUser.id;
    } else {
        showAlert('User session not found. Please log in again.', 'error');
        return;
    }
    
    formData.append('patient_id', targetPatientId);
    
    // Enable loading view and disable dropzone interaction
    loadingPanel.style.display = 'block';
    btnAnalyze.disabled = true;
    dropzone.style.pointerEvents = 'none';
    loadingPanel.scrollIntoView({ behavior: 'smooth' });
    
    try {
        const prediction = await apiFetch('/predictions/upload', {
            method: 'POST',
            body: formData
        });
        
        if (prediction) {
            renderResults(prediction);
        }
    } catch (err) {
        showAlert(err.message || 'Scan analysis failed. Please try again.', 'error');
        // Scroll back to alerts
        alertBox.scrollIntoView({ behavior: 'smooth' });
    } finally {
        loadingPanel.style.display = 'none';
        btnAnalyze.disabled = false;
        dropzone.style.pointerEvents = 'auto';
    }
});

// =========================================================================
// RESULTS RENDERING LAYOUTS
// =========================================================================
function renderResults(prediction) {
    // 0. Cache prediction ID for report generation
    currentPredictionId = prediction.id;
    
    // 1. Map paths
    activePaths.original = `${HOST_URL}${prediction.original_image_path}`;
    activePaths.heatmap = `${HOST_URL}${prediction.heatmap_path}`;
    activePaths.segmentation = prediction.mask_overlay_path ? `${HOST_URL}${prediction.mask_overlay_path}` : '';
    
    // Set default view layer to Original Scan
    viewerImage.src = activePaths.original;
    
    // Reset active tab states to 'original'
    document.querySelectorAll('.tab-btn').forEach(btn => {
        if (btn.getAttribute('data-tab') === 'original') {
            btn.classList.add('active');
        } else {
            btn.classList.remove('active');
        }
    });
    
    // 2. Class Labels Mapping
    const classLabels = {
        'notumor': 'No Tumor Detected',
        'glioma': 'Glioma Tumor Detected',
        'meningioma': 'Meningioma Tumor Detected',
        'pituitary': 'Pituitary Tumor Detected'
    };
    
    const predClass = prediction.predicted_class;
    predictedBadge.textContent = classLabels[predClass] || predClass;
    
    // Update badge styling
    predictedBadge.className = 'badge';  // clear previous classes
    if (predClass === 'notumor') {
        predictedBadge.classList.add('badge-success');
    } else {
        predictedBadge.classList.add('badge-error');
    }
    
    // 3. Update Confidence Progress bar
    const confidencePct = (prediction.confidence_score * 100).toFixed(1);
    confidenceText.textContent = `${confidencePct}%`;
    confidenceProgress.style.width = `${confidencePct}%`;
    
    // Update confidence bar colors based on tumor risk
    if (predClass === 'notumor') {
        confidenceProgress.style.backgroundColor = 'var(--success)';
    } else {
        confidenceProgress.style.backgroundColor = 'var(--error)';
    }
    
    // 4. Uncertainty Warning Banner Check
    if (prediction.confidence_score < 0.6) {
        warningBanner.style.display = 'flex';
    } else {
        warningBanner.style.display = 'none';
    }
    
    // 5. Manage Tumor Segmentation Tab Availability
    if (!prediction.mask_overlay_path) {
        btnTabSegmentation.classList.add('disabled');
        btnTabSegmentation.disabled = true;
    } else {
        btnTabSegmentation.classList.remove('disabled');
        btnTabSegmentation.disabled = false;
    }
    
    // Reveal Results card
    resultsCard.style.display = 'block';
    resultsCard.scrollIntoView({ behavior: 'smooth' });
}

// =========================================================================
// TAB SELECT SWITCH EVENTS
// =========================================================================
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
        const tab = e.target.getAttribute('data-tab');
        
        // Remove active class from other buttons
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        e.target.classList.add('active');
        
        // Switch image source in the diagnostic frame viewer
        if (tab === 'original') {
            viewerImage.src = activePaths.original;
        } else if (tab === 'segmentation') {
            if (activePaths.segmentation) {
                viewerImage.src = activePaths.segmentation;
            }
        } else if (tab === 'heatmap') {
            viewerImage.src = activePaths.heatmap;
        }
    });
});

// =========================================================================
// GENERATE PDF CLINICAL REPORT (ACTION PLACEHOLDER)
// =========================================================================
btnGenerateReport.addEventListener('click', async () => {
    if (!currentPredictionId) return;

    // Patients cannot call the PDF generate endpoint (requires doctor/admin role).
    // Redirect them straight to the report view page where they can track status.
    if (!currentUser || currentUser.role === 'patient') {
        window.location.href = `report.html?id=${currentPredictionId}`;
        return;
    }

    // Doctors and admins: generate the clinical PDF then navigate to it.
    btnGenerateReport.disabled = true;
    btnGenerateReport.textContent = 'Generating PDF...';
    try {
        const report = await apiFetch(`/reports/${currentPredictionId}/generate`, {
            method: 'POST'
        });
        if (report) {
            window.location.href = `report.html?id=${currentPredictionId}`;
        }
    } catch (err) {
        console.error('Failed to generate report from upload view:', err);
        showAlert(err.message || 'Failed to generate PDF clinical report.', 'error');
        alertBox.scrollIntoView({ behavior: 'smooth' });
    } finally {
        btnGenerateReport.disabled = false;
        btnGenerateReport.textContent = 'Generate PDF Report';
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

// Kick off user initialization
init();
