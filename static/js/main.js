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

    // --- Elements for Video Streaming ---
    const videoDropZone = document.getElementById("video-drop-zone");
    const videoFileInput = document.getElementById("video-file-input");
    const videoViewer = document.getElementById("video-viewer");
    const videoStreamView = document.getElementById("video-stream-view");
    const videoLoader = document.getElementById("video-loader");
    const videoLoaderText = document.getElementById("video-loader-text");
    const btnVideoReset = document.getElementById("btn-video-reset");

    // --- Drag and Drop Video Handlers ---
    videoDropZone.addEventListener("click", () => videoFileInput.click());
    
    videoDropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        videoDropZone.classList.add("dragover");
    });
    
    videoDropZone.addEventListener("dragleave", () => {
        videoDropZone.classList.remove("dragover");
    });
    
    videoDropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        videoDropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            handleVideoSelect(e.dataTransfer.files[0]);
        }
    });
    
    videoFileInput.addEventListener("change", () => {
        if (videoFileInput.files.length > 0) {
            handleVideoSelect(videoFileInput.files[0]);
        }
    });

    // --- Upload and Start Video Stream ---
    let videoDetectionsInterval = null;
    const videoPlatesContainer = document.getElementById("video-plates-container");

    async function pollVideoDetections() {
        try {
            const res = await fetch("/api/video_detections");
            if (!res.ok) return;
            const detections = await res.json();
            
            if (detections.length === 0) {
                videoPlatesContainer.innerHTML = `
                    <div class="plate-card" style="justify-content: center; color: var(--text-secondary);">
                        Processando fluxo... Aguardando a primeira detecção de veículo.
                    </div>
                `;
                return;
            }
            
            // Limpa e renderiza as placas encontradas
            videoPlatesContainer.innerHTML = "";
            detections.forEach(det => {
                const card = document.createElement("div");
                card.className = "plate-card";
                card.innerHTML = `
                    <div class="plate-meta">
                        <div class="plate-crop-frame">
                            <img src="${det.crop_url || '#'}" alt="Crop Placa">
                        </div>
                        <div class="plate-read-box">
                            <span class="plate-read-label">Rastreamento (YOLO) - ID #${det.track_id}</span>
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
                videoPlatesContainer.appendChild(card);
            });
        } catch (err) {
            console.error("Erro ao obter detecções do vídeo:", err);
        }
    }

    function handleVideoSelect(file) {
        // Show viewer, hide dropzone, show loader
        videoDropZone.classList.add("hidden");
        videoViewer.classList.remove("hidden");
        videoLoader.classList.remove("hidden");
        videoLoaderText.textContent = "Carregando vídeo no servidor de alta performance...";
        videoStreamView.src = "";

        const formData = new FormData();
        formData.append("video", file);

        if (videoDetectionsInterval) {
            clearInterval(videoDetectionsInterval);
            videoDetectionsInterval = null;
        }

        fetch("/api/video_upload", {
            method: "POST",
            body: formData
        })
        .then(async res => {
            const isJson = res.headers.get('content-type')?.includes('application/json');
            const data = isJson ? await res.json() : null;
            if (!res.ok) {
                throw new Error(data?.error || `Erro no processamento (${res.status})`);
            }
            return data;
        })
        .then(data => {
            videoLoaderText.textContent = "Conectando ao stream M-JPEG processado pela GPU...";
            
            // Pequeno delay para garantir sincronia
            setTimeout(() => {
                videoLoader.classList.add("hidden");
                videoStreamView.src = `/api/video_feed?video=${encodeURIComponent(data.video_filename)}&t=${Date.now()}`;
                
                // Inicia monitoramento de detecções
                videoDetectionsInterval = setInterval(pollVideoDetections, 1000);
            }, 1200);
        })
        .catch(err => {
            console.error("Erro no upload do vídeo:", err);
            alert(`Falha no processamento: ${err.message}`);
            resetVideoPlayground();
        });
    }

    function resetVideoPlayground() {
        if (videoDetectionsInterval) {
            clearInterval(videoDetectionsInterval);
            videoDetectionsInterval = null;
        }
        
        videoStreamView.removeAttribute("src"); // Stop the HTTP stream request
        videoDropZone.classList.remove("hidden");
        videoViewer.classList.add("hidden");
        videoFileInput.value = "";
        
        videoPlatesContainer.innerHTML = `
            <div class="plate-card" style="justify-content: center; color: var(--text-secondary);">
                Processando fluxo... Aguardando a primeira detecção de veículo.
            </div>
        `;
    }

    btnVideoReset.addEventListener("click", resetVideoPlayground);

    // ==========================================================================
    // 🎛️ NAVEGAÇÃO DE ABAS MULTIMODAL
    // ==========================================================================
    const tabButtons = document.querySelectorAll(".tab-btn");
    const tabPanes = document.querySelectorAll(".tab-content-pane");

    tabButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            const targetTab = btn.getAttribute("data-tab");
            
            // Remove active classes
            tabButtons.forEach(b => {
                b.classList.remove("active");
                b.style.background = "none";
                b.style.color = "var(--text-secondary)";
            });
            tabPanes.forEach(pane => pane.classList.add("hidden"));
            
            // Set active class
            btn.classList.add("active");
            btn.style.background = "var(--accent-blue)";
            btn.style.color = "#fff";
            
            const targetPane = document.getElementById(targetTab);
            if (targetPane) {
                targetPane.classList.remove("hidden");
            }
            
            // Caso troque de aba, desativa câmeras ou streams rodando para economizar banda/GPU
            if (targetTab !== "tab-video") {
                resetVideoPlayground();
            }
            if (targetTab !== "tab-webrtc") {
                stopWebRTCCamera();
            }
        });
    });

    // ==========================================================================
    // 🎙️ NOTAS DE ÁUDIO (.MP3) HANDLERS
    // ==========================================================================
    const audioDropZone = document.getElementById("audio-drop-zone");
    const audioFileInput = document.getElementById("audio-file-input");
    const audioViewer = document.getElementById("audio-viewer");
    const audioTranscriptionText = document.getElementById("audio-transcription-text");
    const audioPlateVal = document.getElementById("audio-plate-val");
    const audioPlateSynth = document.getElementById("audio-plate-synth");
    const audioConfVal = document.getElementById("audio-conf-val");
    const btnAudioReset = document.getElementById("btn-audio-reset");

    audioDropZone.addEventListener("click", () => audioFileInput.click());

    audioDropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        audioDropZone.classList.add("dragover");
    });

    audioDropZone.addEventListener("dragleave", () => {
        audioDropZone.classList.remove("dragover");
    });

    audioDropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        audioDropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            handleAudioSelect(e.dataTransfer.files[0]);
        }
    });

    audioFileInput.addEventListener("change", () => {
        if (audioFileInput.files.length > 0) {
            handleAudioSelect(audioFileInput.files[0]);
        }
    });

    function handleAudioSelect(file) {
        if (!file.type.startsWith("audio/") && !file.name.endsWith(".mp3") && !file.name.endsWith(".wav")) {
            alert("Por favor, selecione apenas arquivos de áudio (.mp3 ou .wav)!");
            return;
        }

        // Troca dropzone pelo visualizador com loader
        audioDropZone.classList.add("hidden");
        audioViewer.classList.remove("hidden");
        audioTranscriptionText.textContent = "Processando arquivo acústico neural (STT)...";
        audioPlateVal.textContent = "---";
        audioPlateSynth.src = "";
        audioConfVal.textContent = "0%";

        const formData = new FormData();
        formData.append("audio", file);

        fetch("/api/audio_predict", {
            method: "POST",
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                alert(data.error);
                resetAudioPlayground();
            } else {
                audioTranscriptionText.textContent = `"${data.transcription}"`;
                audioPlateVal.textContent = data.detected_text;
                audioPlateSynth.src = data.synthetic_url;
                audioConfVal.textContent = `${(data.ocr_conf * 100).toFixed(0)}%`;
            }
        })
        .catch(err => {
            console.error("Erro no áudio:", err);
            alert("Erro de comunicação com o decodificador de áudio.");
            resetAudioPlayground();
        });
    }

    function resetAudioPlayground() {
        audioDropZone.classList.remove("hidden");
        audioViewer.classList.add("hidden");
        audioFileInput.value = "";
    }

    btnAudioReset.addEventListener("click", resetAudioPlayground);

    // ==========================================================================
    // 📡 PIPELINE WEBRTC REAL-TIME STREAM (WEBCAM INGESTION)
    // ==========================================================================
    const webrtcControlBox = document.getElementById("webrtc-control-box");
    const webrtcViewer = document.getElementById("webrtc-viewer");
    const webrtcVideo = document.getElementById("webrtc-video");
    const webrtcCanvas = document.getElementById("webrtc-canvas");
    const webrtcLoader = document.getElementById("webrtc-loader");
    const webrtcPlatesContainer = document.getElementById("webrtc-plates-container");
    const btnStartWebrtc = document.getElementById("btn-start-webrtc");
    const btnStopWebrtc = document.getElementById("btn-stop-webrtc");

    let webrtcStream = null;
    let webrtcProcessingInterval = null;
    const canvasContext = webrtcCanvas.getContext("2d");

    async function startWebRTCCamera() {
        webrtcControlBox.classList.add("hidden");
        webrtcViewer.classList.remove("hidden");
        webrtcLoader.classList.remove("hidden");
        webrtcPlatesContainer.innerHTML = `
            <div class="plate-card" style="justify-content: center; color: var(--text-secondary);">
                Aguardando detecção de placas no frame ativo...
            </div>
        `;

        try {
            webrtcStream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480, facingMode: "environment" },
                audio: false
            });
            webrtcVideo.srcObject = webrtcStream;
            webrtcVideo.play();

            // Sincroniza dimensões do canvas ao carregar metadata
            webrtcVideo.onloadedmetadata = () => {
                webrtcCanvas.width = webrtcVideo.videoWidth;
                webrtcCanvas.height = webrtcVideo.videoHeight;
                webrtcLoader.classList.add("hidden");
                
                // Inicia loop de captura e processamento a cada 350ms (ótimo balanceamento latência/performance)
                webrtcProcessingInterval = setInterval(processWebRTCFrame, 350);
            };
        } catch (err) {
            console.error("Erro ao acessar câmera:", err);
            alert("Não foi possível acessar a câmera/webcam. Verifique as permissões do navegador!");
            stopWebRTCCamera();
        }
    }

    function processWebRTCFrame() {
        if (!webrtcStream || webrtcVideo.paused || webrtcVideo.ended) return;

        // Desenha frame atual no canvas temporário
        canvasContext.drawImage(webrtcVideo, 0, 0, webrtcCanvas.width, webrtcCanvas.height);
        
        // Exporta frame como base64
        const frameData = webrtcCanvas.toDataURL("image/jpeg", 0.7);

        fetch("/api/predict_frame", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image: frameData })
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                // Desenha frame anotado de volta ao canvas
                const img = new Image();
                img.onload = () => {
                    canvasContext.drawImage(img, 0, 0, webrtcCanvas.width, webrtcCanvas.height);
                };
                img.src = data.result_image_b64;

                // Renderiza as placas encontradas
                if (data.detections && data.detections.length > 0) {
                    webrtcPlatesContainer.innerHTML = "";
                    data.detections.forEach(det => {
                        const card = document.createElement("div");
                        card.className = "plate-card";
                        card.innerHTML = `
                            <div class="plate-meta">
                                <div class="plate-crop-frame">
                                    <img src="${det.crop_url || '#'}" alt="Crop Placa">
                                </div>
                                <div class="plate-read-box">
                                    <span class="plate-read-label">Ingestão WebRTC</span>
                                    <span class="plate-text-val" style="font-size: 20px;">${det.clean_text || '---'}</span>
                                </div>
                            </div>
                            <div class="plate-confidence-badge">
                                Conf. OCR: ${(det.ocr_conf * 100).toFixed(0)}%
                            </div>
                        `;
                        webrtcPlatesContainer.appendChild(card);
                    });
                }
            }
        })
        .catch(err => console.error("Erro no processamento do frame WebRTC:", err));
    }

    function stopWebRTCCamera() {
        if (webrtcProcessingInterval) {
            clearInterval(webrtcProcessingInterval);
            webrtcProcessingInterval = null;
        }

        if (webrtcStream) {
            webrtcStream.getTracks().forEach(track => track.stop());
            webrtcStream = null;
        }

        webrtcVideo.srcObject = null;
        webrtcControlBox.classList.remove("hidden");
        webrtcViewer.classList.add("hidden");
        
        webrtcPlatesContainer.innerHTML = `
            <div class="plate-card" style="justify-content: center; color: var(--text-secondary);">
                Aguardando detecção de placas no frame ativo...
            </div>
        `;
    }

    btnStartWebrtc.addEventListener("click", startWebRTCCamera);
    btnStopWebrtc.addEventListener("click", stopWebRTCCamera);

    // --- Cérebro ALPR: Auditoria & Active Learning ---
    const auditGrid = document.getElementById("audit-grid");
    const auditFilter = document.getElementById("audit-filter");

    async function loadAuditHistory() {
        if (!auditGrid || !auditFilter) return;
        try {
            const res = await fetch("/api/history");
            if (!res.ok) return;
            const history = await res.json();
            
            const selectedFilter = auditFilter.value;
            const filtered = history.filter(item => {
                if (selectedFilter === "all") return true;
                return item.status === selectedFilter;
            });
            
            if (filtered.length === 0) {
                auditGrid.innerHTML = `
                    <div style="grid-column: 1/-1; text-align: center; color: var(--text-secondary); padding: 40px;">
                        Nenhuma leitura correspondente encontrada para auditoria.
                    </div>
                `;
                return;
            }
            
            auditGrid.innerHTML = "";
            filtered.forEach(item => {
                const card = document.createElement("div");
                card.className = "plate-card";
                card.style.background = "rgba(255, 255, 255, 0.02)";
                card.style.border = "1px solid rgba(255, 255, 255, 0.04)";
                card.style.display = "flex";
                card.style.flexDirection = "column";
                card.style.gap = "14px";
                card.style.padding = "16px";
                card.style.borderRadius = "16px";
                
                let actionHtml = "";
                if (item.status === "pending") {
                    actionHtml = `
                        <div class="audit-actions" id="actions-${item.id}" style="display: flex; gap: 8px; width: 100%;">
                            <button class="btn" style="flex: 1.2; padding: 8px 12px; background: rgba(16, 185, 129, 0.15); color: var(--accent-emerald); border: 1px solid rgba(16, 185, 129, 0.2); font-size: 13px; font-weight:600;" onclick="window.submitAudit(${item.id}, 'approved')">✓ Certa</button>
                            <button class="btn" style="flex: 1.2; padding: 8px 12px; background: rgba(139, 92, 246, 0.15); color: var(--accent-purple); border: 1px solid rgba(139, 92, 246, 0.2); font-size: 13px; font-weight:600;" onclick="window.showCorrectionInput(${item.id})">✏ Errada</button>
                            <button class="btn" style="flex: 1; padding: 8px 12px; background: rgba(244, 63, 94, 0.15); color: var(--accent-rose); border: 1px solid rgba(244, 63, 94, 0.2); font-size: 13px; font-weight:600;" onclick="window.submitAudit(${item.id}, 'unidentifiable')">❌ Ignorar</button>
                        </div>
                        <div class="correction-box hidden" id="correction-${item.id}" style="display: flex; gap: 8px; width: 100%;">
                            <input type="text" id="input-${item.id}" placeholder="Digitar placa" style="flex: 1; background: rgba(0,0,0,0.3); color: #fff; border: 1px solid rgba(255,255,255,0.1); padding: 6px 12px; border-radius: 10px; font-family: var(--font-body); font-size: 13px; text-transform: uppercase; outline:none;" value="${item.detected_text}">
                            <button class="btn" style="padding: 6px 12px; background: var(--accent-purple); color: #fff; font-size: 13px;" onclick="window.submitAuditCorrection(${item.id})">Salvar</button>
                        </div>
                    `;
                } else if (item.status === "approved") {
                    actionHtml = `
                        <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.15); color: var(--accent-emerald); padding: 8px 12px; border-radius: 10px; font-size: 13px; font-weight: 600; text-align: center; width: 100%;">
                            ✓ Confirmado e Aprovado
                        </div>
                    `;
                } else if (item.status === "corrected") {
                    actionHtml = `
                        <div style="background: rgba(139, 92, 246, 0.08); border: 1px solid rgba(139, 92, 246, 0.15); color: var(--accent-purple); padding: 8px 12px; border-radius: 10px; font-size: 13px; font-weight: 600; text-align: center; width: 100%;">
                            ✏ Corrigido: ${item.corrected_text}
                        </div>
                    `;
                } else if (item.status === "unidentifiable") {
                    actionHtml = `
                        <div style="background: rgba(244, 63, 94, 0.08); border: 1px solid rgba(244, 63, 94, 0.15); color: var(--accent-rose); padding: 8px 12px; border-radius: 10px; font-size: 13px; font-weight: 600; text-align: center; width: 100%;">
                            ❌ Não Identificável (Ignorado)
                        </div>
                    `;
                }
                
                card.innerHTML = `
                    <div style="display: flex; justify-content: space-between; align-items: center; width: 100%;">
                        <span style="font-size: 11px; color: var(--text-secondary); text-transform: uppercase; font-weight: 600; letter-spacing: 0.5px;">Ref: ${item.source_type === 'image' ? '📸 FOTO' : '📹 CCTV'}</span>
                        <span style="font-size: 11px; color: var(--text-secondary);">${new Date(item.timestamp).toLocaleTimeString()}</span>
                    </div>
                    
                    <div style="display: flex; gap: 14px; align-items: center; width: 100%;">
                        <div class="plate-crop-frame" style="width: 100px; height: 35px; border-radius: 8px; overflow: hidden; background: rgba(0,0,0,0.2); border: 1px solid rgba(255,255,255,0.05);">
                            <img src="${item.crop_path || '#'}" alt="Crop Placa" style="width: 100%; height: 100%; object-fit: contain;">
                        </div>
                        <div style="display: flex; flex-direction: column; gap: 2px;">
                            <span style="font-size: 11px; color: var(--text-secondary); line-height: 1.1;">Texto Lido</span>
                            <span style="font-family: var(--font-heading); font-size: 18px; font-weight: 700; color: #fff; line-height: 1.1;">${item.detected_text}</span>
                        </div>
                        <div style="margin-left: auto; display: flex; flex-direction: column; align-items: flex-end; gap: 2px;">
                            <span style="font-size: 11px; color: var(--text-secondary); line-height: 1.1;">Confiança</span>
                            <span style="font-size: 12px; font-weight: 600; color: var(--accent-emerald); line-height: 1.1;">${(item.ocr_conf * 100).toFixed(0)}%</span>
                        </div>
                    </div>
                    
                    ${actionHtml}
                `;
                auditGrid.appendChild(card);
            });
        } catch (err) {
            console.error("Erro ao carregar histórico de auditoria:", err);
        }
    }

    // Funções globais mapeadas no window para os handlers dos botões dinâmicos
    window.submitAudit = function(id, status) {
        fetch("/api/history/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id, status })
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                loadAuditHistory();
            } else {
                alert(data.error);
            }
        })
        .catch(err => console.error(err));
    };

    window.showCorrectionInput = function(id) {
        document.getElementById(`actions-${id}`).classList.add("hidden");
        document.getElementById(`correction-${id}`).classList.remove("hidden");
        document.getElementById(`input-${id}`).focus();
    };

    window.submitAuditCorrection = function(id) {
        const text = document.getElementById(`input-${id}`).value.trim().toUpperCase();
        if (text.length < 6 || text.length > 8) {
            alert("Por favor, digite uma placa válida (entre 6 e 8 caracteres)!");
            return;
        }
        
        fetch("/api/history/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id, status: "corrected", corrected_text: text })
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                loadAuditHistory();
            } else {
                alert(data.error);
            }
        })
        .catch(err => console.error(err));
    };

    // Listeners
    if (auditFilter) {
        auditFilter.addEventListener("change", loadAuditHistory);
    }

    // --- Run Initialization ---
    loadMetrics();
    loadHardwareMetrics();
    
    if (auditGrid && auditFilter) {
        loadAuditHistory();
    }
    
    // Poll hardware stats every 2 seconds
    setInterval(loadHardwareMetrics, 2000);
    
    // Poll metrics every 15 seconds to see training progress
    setInterval(loadMetrics, 15000);
    
    // Atualiza histórico a cada 5 segundos para refletir novas detecções do vídeo/imagem
    if (auditGrid && auditFilter) {
        setInterval(loadAuditHistory, 5000);
    }
});

