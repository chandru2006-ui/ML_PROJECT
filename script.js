// Lottie animation loader for plant/crop ML theme
document.addEventListener('DOMContentLoaded', () => {
    lottie.loadAnimation({
        container: document.getElementById('lottie-ml-anim'),
        renderer: 'svg',
        loop: true,
        autoplay: true,
        path: 'https://assets1.lottiefiles.com/packages/lf20_7pbfy1gb.json'
    });
    loadMetadata();
});

function pulseElementById(id) {
    const el = document.getElementById(id);
    if (el) {
        el.classList.add('glow');
        setTimeout(() => el.classList.remove('glow'), 2000);
    }
}

function loadMetadata() {
    fetch('/api/get-metadata')
        .then(response => response.json())
        .then(data => {
            populateSelect('cropSoilType', data.soil_types);
            populateSelect('yieldCrop', data.crop_types);
            populateSelect('yieldSeason', data.seasons);
            populateSelect('yieldState', data.states);
            populateSelect('completeSeason', data.seasons);
            populateSelect('completeState', data.states);
        })
        .catch(error => {
            alert('Error loading dropdown options, please refresh.');
        });
}

function populateSelect(id, options) {
    const select = document.getElementById(id);
    select.innerHTML = '';
    const defaultOption = document.createElement('option');
    defaultOption.value = '';
    defaultOption.textContent = 'Select...';
    select.appendChild(defaultOption);

    options.forEach(option => {
        const opt = document.createElement('option');
        opt.value = option;
        opt.textContent = option;
        select.appendChild(opt);
    });
}

function showTab(tabName) {
    document.querySelectorAll('.tab-content').forEach(tab => tab.classList.remove('active'));
    document.querySelectorAll('.tab').forEach(tab => tab.classList.remove('active'));
    document.getElementById(tabName + '-tab').classList.add('active');
    event.target.classList.add('active');
}

function previewImage(input, previewId) {
    if (input.files && input.files[0]) {
        const reader = new FileReader();
        reader.onload = function(e) {
            document.getElementById(previewId).src = e.target.result;
            document.getElementById(previewId).style.display = 'block';
        };
        reader.readAsDataURL(input.files[0]);
    }
}

function showLoading(id) {
    document.getElementById(id).classList.add('show');
}
function hideLoading(id) {
    document.getElementById(id).classList.remove('show');
}
function showError(id, message) {
    const errorDiv = document.getElementById(id);
    errorDiv.textContent = message;
    errorDiv.classList.add('show');
    setTimeout(() => errorDiv.classList.remove('show'), 5000);
}

function detectSoil() {
    const fileInput = document.getElementById('soilImage');
    if (!fileInput.files[0]) {
        showError('soilError', 'Please upload a soil image!');
        return;
    }
    const formData = new FormData();
    formData.append('image', fileInput.files[0]);
    showLoading('soilLoading');
    document.getElementById('soilResults').classList.remove('show');
    fetch('/api/soil-predict', {method: 'POST', body: formData})
    .then(response => response.json())
    .then(data => {
        hideLoading('soilLoading');
        if (data.success) {
            document.getElementById('soilType').textContent = data.soil_type;
            pulseElementById('soilType');
            document.getElementById('soilConfidence').textContent = (data.confidence * 100).toFixed(2) + '%';
            document.getElementById('soilConfidenceBar').style.width = (data.confidence * 100) + '%';
            document.getElementById('soilConfidenceBar').textContent = (data.confidence * 100).toFixed(1) + '%';
            document.getElementById('soilN').textContent = data.nutrients.N;
            document.getElementById('soilP').textContent = data.nutrients.P;
            document.getElementById('soilK').textContent = data.nutrients.K;
            document.getElementById('soilPh').textContent = data.nutrients.ph;
            // Top-3
            let top3Html = '';
            if (data.top3) {
                data.top3.forEach((item, i) => {
                    top3Html += `<div class="prediction-item"><span>${i+1}. ${item.soil}</span><span class="badge">${(item.confidence*100).toFixed(1)}%</span></div>`;
                });
            }
            document.getElementById('soilTop3').innerHTML = top3Html;
            document.getElementById('soilResults').classList.add('show');
        } else {
            showError('soilError', data.error);
        }
    })
    .catch(error => {
        hideLoading('soilLoading');
        showError('soilError', 'Error: ' + error);
    });
}

function recommendCrop() {
    const soil = document.getElementById('cropSoilType').value;
    const temp = document.getElementById('cropTemp').value;
    const humidity = document.getElementById('cropHumidity').value;
    const rainfall = document.getElementById('cropRainfall').value;
    if (!soil || !temp || !humidity || !rainfall) {
        showError('cropError', 'Please fill all fields!');
        return;
    }
    showLoading('cropLoading');
    document.getElementById('cropResults').classList.remove('show');
    fetch('/api/crop-recommend', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            soil_type: soil,
            temperature: parseFloat(temp),
            humidity: parseFloat(humidity),
            rainfall: parseFloat(rainfall)
        })
    }).then(response => response.json())
    .then(data => {
        hideLoading('cropLoading');
        if (data.success) {
            document.getElementById('cropName').textContent = data.recommended_crop;
            pulseElementById('cropName');
            document.getElementById('cropConfidence').textContent = (data.confidence * 100).toFixed(2) + '%';
            document.getElementById('cropConfidenceBar').style.width = (data.confidence * 100) + '%';
            document.getElementById('cropConfidenceBar').textContent = (data.confidence * 100).toFixed(1) + '%';
            let top5Html = '';
            if (data.top5) {
                data.top5.forEach((item, i) => {
                    top5Html += `<div class="prediction-item"><span>${i+1}. ${item.crop}</span><span class="badge">${(item.confidence*100).toFixed(1)}%</span></div>`;
                });
                document.getElementById('cropTop5').innerHTML = top5Html;
            }
            document.getElementById('cropResults').classList.add('show');
        } else {
            showError('cropError', data.error);
        }
    }).catch(error => {
        hideLoading('cropLoading');
        showError('cropError', 'Error: ' + error);
    });
}

function predictYield() {
    const crop = document.getElementById('yieldCrop').value;
    const year = document.getElementById('yieldYear').value;
    const season = document.getElementById('yieldSeason').value;
    const state = document.getElementById('yieldState').value;
    const area = document.getElementById('yieldArea').value;
    const production = document.getElementById('yieldProduction').value;
    const rainfall = document.getElementById('yieldRainfall').value;
    const fertilizer = document.getElementById('yieldFertilizer').value;
    const pesticide = document.getElementById('yieldPesticide').value;
    if (!crop || !season || !state || !area || !production || !rainfall || !fertilizer || !pesticide) {
        showError('yieldError', 'Please fill all fields!');
        return;
    }
    showLoading('yieldLoading');
    document.getElementById('yieldResults').classList.remove('show');
    fetch('/api/yield-predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            crop_name: crop,
            year: parseInt(year),
            season: season,
            state: state,
            area: parseFloat(area),
            production: parseFloat(production),
            annual_rainfall: parseFloat(rainfall),
            fertilizer: parseFloat(fertilizer),
            pesticide: parseFloat(pesticide)
        })
    }).then(response => response.json())
    .then(data => {
        hideLoading('yieldLoading');
        if (data.success) {
            document.getElementById('yieldValue').textContent = data.predicted_yield + ' tons/ha';
            pulseElementById('yieldValue');
            document.getElementById('yieldTotal').textContent = data.total_production + ' tons';
            document.getElementById('yieldResults').classList.add('show');
        } else {
            showError('yieldError', data.error);
        }
    }).catch(error => {
        hideLoading('yieldLoading');
        showError('yieldError', 'Error: ' + error);
    });
}

function runCompletePipeline() {
    const fileInput = document.getElementById('completeImage');
    if (!fileInput.files[0]) {
        showError('completeError', 'Please upload an image!');
        return;
    }
    const formData = new FormData();
    formData.append('image', fileInput.files[0]);
    formData.append('temperature', document.getElementById('completeTemp').value);
    formData.append('humidity', document.getElementById('completeHumidity').value);
    formData.append('rainfall', document.getElementById('completeRainfall').value);
    formData.append('year', document.getElementById('completeYear').value);
    formData.append('season', document.getElementById('completeSeason').value);
    formData.append('state', document.getElementById('completeState').value);
    formData.append('area', document.getElementById('completeArea').value);
    formData.append('production', document.getElementById('completeProduction').value);
    formData.append('annual_rainfall_yield', document.getElementById('completeRainfallYield').value);
    formData.append('fertilizer', document.getElementById('completeFertilizer').value);
    formData.append('pesticide', document.getElementById('completePesticide').value);
    showLoading('completeLoading');
    document.getElementById('completeResults').classList.remove('show');
    fetch('/api/complete-prediction', {method: 'POST', body: formData})
    .then(response => response.json())
    .then(data => {
        hideLoading('completeLoading');
        if (data.success) {
            document.getElementById('completeSoilType').textContent = data.soil.type;
            pulseElementById('completeSoilType');
            document.getElementById('completeSoilConf').textContent = (data.soil.confidence * 100).toFixed(2) + '%';
            document.getElementById('completeCropName').textContent = data.crop.name;
            pulseElementById('completeCropName');
            document.getElementById('completeCropConf').textContent = (data.crop.confidence * 100).toFixed(2) + '%';
            document.getElementById('completeYieldValue').textContent = data.yield.predicted_yield + ' tons/ha';
            pulseElementById('completeYieldValue');
            document.getElementById('completeYieldTotal').textContent = data.yield.total_production + ' tons';
            document.getElementById('completeResults').classList.add('show');
        } else {
            showError('completeError', data.error);
        }
    }).catch(error => {
        hideLoading('completeLoading');
        showError('completeError', 'Error: ' + error);
    });
}
