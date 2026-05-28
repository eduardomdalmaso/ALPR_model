document.addEventListener("DOMContentLoaded", () => {
    // --- Elements ---
    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("file-input");
    const resultsViewer = document.getElementById("results-viewer");
    
    const originalPreview = document.getElementById("original-preview");
    const resultPreview = document.getElementById("result-preview");
    
    const predictionLoader = document.getElementById("prediction-loader");
    const btnReset = document.getElementById("btn-reset");
    const platesContainer = document.getElementById("plates-container");
    
    const trainingStatus = document.getElementById("training-status");
    const statusText = trainingStatus.querySelector(".badge-text");
    
    // --- Chart Instance ---
    let metricsChart = null;

    // --- Fetch Metrics on Load ---
    async function loadMetrics() {
        try {
            const response = await fetch("/api/metrics");
            const data = await response.json();
            
            // Status Badge UI
            trainingStatus.className = `status-badge ${data.status}`;
            if (data.status === "training") {
                statusText.textContent = `Treinando: ${data.percent_complete}% (${data.epochs_run}/${data.total_epochs} Épocas)`;
                trainingStatus.style.borderColor = "rgba(245, 158, 11, 0.35)";
            } else if (data.status === "trained") {
                statusText.textContent = "Modelo Treinado (Pronto)";
                trainingStatus.style.borderColor = "var(--panel-border)";
            } else {
                statusText.textContent = "Modelo Base / Demonstração";
                trainingStatus.style.borderColor = "var(--panel-border)";
            }
            
            // Mini Cards Metrics
            document.getElementById("metric-map50").textContent = data.metrics.mAP50.toFixed(4);
            document.getElementById("metric-precision").textContent = data.metrics.precision.toFixed(4);
            document.getElementById("metric-recall").textContent = data.metrics.recall.toFixed(4);
            document.getElementById("metric-epochs").textContent = data.metrics.epochs;
            
            // Render Chart.js
            renderChart(data.history);
        } catch (error) {
            console.error("Erro ao carregar métricas:", error);
            statusText.textContent = "Falha de Conexão";
        }
    }

    // --- Render Evolution Chart ---
    function renderChart(history) {
        const ctx = document.getElementById("metricsChart").getContext("2d");
        
        if (metricsChart) {
            metricsChart.destroy();
        }
        
        metricsChart = new Chart(ctx, {
            type: "line",
            data: {
                labels: history.epochs.map(e => `Época ${e}`),
                datasets: [
                    {
                        label: "mAP50",
                        data: history.map50,
                        borderColor: "#3b82f6",
                        backgroundColor: "rgba(59, 130, 246, 0.1)",
                        borderWidth: 2,
                        tension: 0.3,
                        fill: true,
                        yAxisID: "y"
                    },
                    {
                        label: "Perda Treino (Train Loss)",
                        data: history.train_loss,
                        borderColor: "#8b5cf6",
                        borderDash: [5, 5],
                        borderWidth: 2,
                        tension: 0.3,
                        fill: false,
                        yAxisID: "y1"
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        type: "linear",
                        display: true,
                        position: "left",
                        title: { display: true, text: "mAP50", color: "#9aa5ce" },
                        grid: { color: "rgba(255, 255, 255, 0.05)" },
                        ticks: { color: "#9aa5ce" }
                    },
                    y1: {
                        type: "linear",
                        display: true,
                        position: "right",
                        title: { display: true, text: "Perda (Loss)", color: "#9aa5ce" },
                        grid: { drawOnChartArea: false },
                        ticks: { color: "#9aa5ce" }
                    },
                    x: {
                        grid: { color: "rgba(255, 255, 255, 0.05)" },
                        ticks: { color: "#9aa5ce" }
                    }
                },
                plugins: {
                    legend: {
                        labels: { color: "#f1f3f9", font: { family: "Inter" } }
                    }
                }
            }
        });
    }

    // --- Drag and Drop File Handlers ---
    dropZone.addEventListener("click", () => fileInput.click());
    
    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });
    
    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("dragover");
    });
    
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            handleFileSelect(e.dataTransfer.files[0]);
        }
    });
    
    fileInput.addEventListener("change", () => {
        if (fileInput.files.length > 0) {
            handleFileSelect(fileInput.files[0]);
        }
    });

    // --- Upload & Prediction Request ---
    function handleFileSelect(file) {
        if (!file.type.startsWith("image/")) {
            alert("Por favor, selecione apenas arquivos de imagem!");
            return;
        }

        // Exibe preview da original localmente
        const reader = new FileReader();
        reader.onload = (e) => {
            originalPreview.src = e.target.result;
        };
        reader.readAsDataURL(file);
        
        // Altera visual para modo de exibição de resultado
        dropZone.classList.add("hidden");
        resultsViewer.classList.remove("hidden");
        predictionLoader.classList.remove("hidden");
        resultPreview.src = "";
        platesContainer.innerHTML = "";
        
        // Upload para API
        const formData = new FormData();
        formData.append("image", file);
        
        fetch("/api/predict", {
            method: "POST",
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            predictionLoader.classList.add("hidden");
            if (data.error) {
                alert(data.error);
                resetPlayground();
            } else {
                // Seta imagem processada
                resultPreview.src = data.result_image_url;
                
                // Renderiza placas encontradas
                if (data.detections.length === 0) {
                    platesContainer.innerHTML = `
                        <div class="plate-card" style="justify-content: center; color: var(--text-secondary);">
                            Nenhuma placa legível detectada na imagem.
                        </div>
                    `;
                } else {
                    data.detections.forEach(det => {
                        const card = document.createElement("div");
                        card.className = "plate-card";
                        card.innerHTML = `
                            <div class="plate-meta">
                                <div class="plate-crop-frame">
                                    <img src="${det.crop_url || '#'}" alt="Crop Placa">
                                </div>
                                <div class="plate-read-box">
                                    <span class="plate-read-label">Corte Cru (YOLO)</span>
                                    <span class="plate-text-val" style="font-size: 20px;">${det.clean_text || '---'}</span>
                                </div>
                                ${det.synthetic_url ? `
                                <div class="plate-crop-frame" style="width: 130px; height: 40px; background: #fff; margin-left: 16px; border: 1px solid rgba(255,255,255,0.85); box-shadow: 0 4px 10px rgba(0,0,0,0.3);">
                                    <img src="${det.synthetic_url}" alt="Desenho Placa" style="max-width: 100%; max-height: 100%; object-fit: contain;">
                                </div>
                                ` : ''}
                            </div>
                            <div class="plate-confidence-badge">
                                Conf. OCR: ${(det.ocr_conf * 100).toFixed(0)}%
                            </div>
                        `;
                        platesContainer.appendChild(card);
                    });
                }
            }
        })
        .catch(err => {
            console.error("Erro na predição:", err);
            predictionLoader.classList.add("hidden");
            alert("Erro de comunicação com o servidor de inteligência artificial.");
            resetPlayground();
        });
    }

    // --- Reset View ---
    function resetPlayground() {
        dropZone.classList.remove("hidden");
        resultsViewer.classList.add("hidden");
        fileInput.value = "";
    }
    
    btnReset.addEventListener("click", resetPlayground);

    // --- Fetch Hardware Metrics ---
    async function loadHardwareMetrics() {
        try {
            const response = await fetch("/api/hardware");
            const data = await response.json();
            
            // GPU Name
            document.getElementById("hw-gpu-name").textContent = `Monitor de Hardware (${data.gpu_name})`;
            
            // GPU Util
            document.getElementById("hw-gpu-val").textContent = `${data.gpu_util}%`;
            document.getElementById("hw-gpu-fill").style.width = `${data.gpu_util}%`;
            
            // VRAM Util
            const vramUsedGB = (data.vram_used / 1024).toFixed(2);
            const vramTotalGB = (data.vram_total / 1024).toFixed(0);
            const vramPct = (data.vram_used / data.vram_total) * 100;
            document.getElementById("hw-vram-val").textContent = `${vramUsedGB} / ${vramTotalGB} GB`;
            document.getElementById("hw-vram-fill").style.width = `${vramPct}%`;
            
            // Sub metrics (Temp, CPU, RAM)
            document.getElementById("hw-temp-val").textContent = `${data.gpu_temp}°C`;
            document.getElementById("hw-cpu-val").textContent = `${data.cpu_util.toFixed(0)}%`;
            
            const ramUsedGB = (data.ram_used / 1024).toFixed(1);
            const ramTotalGB = (data.ram_total / 1024).toFixed(0);
            document.getElementById("hw-ram-val").textContent = `${ramUsedGB} / ${ramTotalGB} GB`;
        } catch (error) {
            console.error("Erro ao carregar dados de hardware:", error);
        }
    }

    // --- Run Initialization ---
    loadMetrics();
    loadHardwareMetrics();
    
    // Poll hardware stats every 2 seconds
    setInterval(loadHardwareMetrics, 2000);
    
    // Poll metrics every 15 seconds to see training progress
    setInterval(loadMetrics, 15000);
});

