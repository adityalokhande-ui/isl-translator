/**
 * SignSpeak v2 — Advanced Application
 * Features: Particle system, Practice mode, Auto-speak, Stats, Word prediction, Fullscreen
 */

const App = (() => {
    // ─── State ───────────────────────────────────────────────────
    let hands = null;
    let classifier = null;
    let wordPredictor = null;
    let videoEl, canvasEl, ctx, particleCanvas, particleCtx;
    let isRunning = false;
    let currentText = '';
    let currentWordBuffer = '';
    let lastStableLetter = null;
    let lastLetterTime = 0;
    const LETTER_COOLDOWN_MS = 1100;
    let history = [];
    let autoSpeak = false;
    let isFullscreen = false;
    let currentMode = 'recognize'; // recognize | practice | stats
    let fpsFrames = 0;
    let fpsLastTime = performance.now();
    let currentFps = 0;

    // Practice mode
    let practiceLetters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');
    let practiceIndex = 0;
    let practiceResults = {};
    let practiceActive = false;

    // Particles
    let particles = [];

    // Stats
    let sessionStart = Date.now();
    let lettersPerMinute = [];
    let lpmWindow = [];

    // Sound
    let audioCtx = null;

    // ─── DOM ─────────────────────────────────────────────────────
    const $ = (sel) => document.querySelector(sel);
    const $$ = (sel) => document.querySelectorAll(sel);

    // ─── Init ────────────────────────────────────────────────────
    async function init() {
        videoEl = $('#webcam');
        canvasEl = $('#overlay');
        ctx = canvasEl.getContext('2d');
        particleCanvas = $('#particle-canvas');
        particleCtx = particleCanvas.getContext('2d');
        classifier = new GestureClassifier();
        wordPredictor = new WordPredictor();

        resizeParticleCanvas();
        window.addEventListener('resize', resizeParticleCanvas);

        setupUI();
        await initMediaPipe();
        updateLetterGuide();
        updateStats();
        renderParticles();

        // Init audio context on first click
        document.addEventListener('click', () => {
            if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        }, { once: true });
    }

    function resizeParticleCanvas() {
        particleCanvas.width = window.innerWidth;
        particleCanvas.height = window.innerHeight;
    }

    // ─── MediaPipe ───────────────────────────────────────────────
    async function initMediaPipe() {
        hands = new Hands({
            locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
        });
        hands.setOptions({
            maxNumHands: 1,
            modelComplexity: 1,
            minDetectionConfidence: 0.7,
            minTrackingConfidence: 0.6,
        });
        hands.onResults(onResults);
    }

    // ─── Camera ──────────────────────────────────────────────────
    async function startCamera() {
        if (isRunning) return;
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480, facingMode: 'user' },
            });
            videoEl.srcObject = stream;
            await videoEl.play();
            canvasEl.width = videoEl.videoWidth || 640;
            canvasEl.height = videoEl.videoHeight || 480;
            isRunning = true;
            $('#video-placeholder').style.display = 'none';
            $('#startBtn').textContent = '⏸ Pause';
            $('#startBtn').classList.add('active');
            $('#status-dot').classList.add('active');
            $('#status-text').textContent = 'Detecting...';
            sessionStart = Date.now();
            detectFrame();
        } catch (err) {
            showToast('Camera access denied. Please allow camera permissions.', 'error');
        }
    }

    function stopCamera() {
        isRunning = false;
        if (videoEl.srcObject) {
            videoEl.srcObject.getTracks().forEach((t) => t.stop());
            videoEl.srcObject = null;
        }
        $('#video-placeholder').style.display = 'flex';
        $('#startBtn').textContent = '▶ Start Camera';
        $('#startBtn').classList.remove('active');
        $('#status-dot').classList.remove('active');
        $('#status-text').textContent = 'Paused';
        ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    }

    function toggleCamera() {
        isRunning ? stopCamera() : startCamera();
    }

    // ─── Detection Loop ──────────────────────────────────────────
    async function detectFrame() {
        if (!isRunning) return;

        // FPS counter
        fpsFrames++;
        const now = performance.now();
        if (now - fpsLastTime >= 1000) {
            currentFps = fpsFrames;
            fpsFrames = 0;
            fpsLastTime = now;
            $('#fps-counter').textContent = `${currentFps} FPS`;
        }

        if (videoEl.readyState >= 2) {
            await hands.send({ image: videoEl });
        }
        requestAnimationFrame(detectFrame);
    }

    // ─── Results Handler ─────────────────────────────────────────
    function onResults(results) {
        ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

        // maxNumHands is 1 for ASL; in ISL mode it is 2 so every detected hand is drawn and cropped.
        const detectedHands = results.multiHandLandmarks || [];
        if (detectedHands.length > 0) {
            detectedHands.forEach(drawHand);
            const landmarks = detectedHands[0];
            const result = classifier.classify(landmarks);
            updateDetectionUI(result);

            if (result.letter && result.stable) {
                if (currentMode === 'practice') {
                    handlePracticeLetter(result.letter);
                } else {
                    handleRecognizedLetter(result.letter, result.confidence);
                }
            }
        } else {
            clearDetectionUI();
        }
    }

    function clearDetectionUI() {
        $('#detected-letter').textContent = '—';
        $('#detected-letter').className = 'detected-letter';
        $('#confidence-fill').style.width = '0%';
        $('#confidence-value').textContent = '0%';
        $('#alt-candidates').innerHTML = '';
        updateFingerStates(null);
    }

    // ─── Draw Hand ───────────────────────────────────────────────
    function drawHand(landmarks) {
        const w = canvasEl.width;
        const h = canvasEl.height;

        const connections = [
            [0, 1], [1, 2], [2, 3], [3, 4],
            [0, 5], [5, 6], [6, 7], [7, 8],
            [0, 9], [9, 10], [10, 11], [11, 12],
            [0, 13], [13, 14], [14, 15], [15, 16],
            [0, 17], [17, 18], [18, 19], [19, 20],
            [5, 9], [9, 13], [13, 17],
        ];

        // Draw glow behind hand
        const cx = landmarks.reduce((s, l) => s + l.x, 0) / landmarks.length * w;
        const cy = landmarks.reduce((s, l) => s + l.y, 0) / landmarks.length * h;
        const glow = ctx.createRadialGradient(cx, cy, 10, cx, cy, 120);
        glow.addColorStop(0, 'rgba(0, 245, 212, 0.08)');
        glow.addColorStop(1, 'rgba(0, 245, 212, 0)');
        ctx.fillStyle = glow;
        ctx.fillRect(0, 0, w, h);

        // Skeleton
        ctx.lineWidth = 3;
        for (const [i, j] of connections) {
            const a = landmarks[i], b = landmarks[j];
            const grad = ctx.createLinearGradient(a.x * w, a.y * h, b.x * w, b.y * h);
            grad.addColorStop(0, 'rgba(0, 245, 212, 0.8)');
            grad.addColorStop(1, 'rgba(123, 97, 255, 0.8)');
            ctx.strokeStyle = grad;
            ctx.beginPath();
            ctx.moveTo(a.x * w, a.y * h);
            ctx.lineTo(b.x * w, b.y * h);
            ctx.stroke();
        }

        // Landmarks with depth-based sizing
        for (let i = 0; i < landmarks.length; i++) {
            const lm = landmarks[i];
            const x = lm.x * w, y = lm.y * h;
            const depth = Math.max(0.5, 1 - (lm.z || 0) * 3);
            const isTip = [4, 8, 12, 16, 20].includes(i);
            const baseR = isTip ? 6 : 4;
            const r = baseR * depth;

            // Outer glow
            ctx.beginPath();
            ctx.arc(x, y, r + 5, 0, Math.PI * 2);
            ctx.fillStyle = isTip ? 'rgba(255, 107, 157, 0.15)' : 'rgba(0, 245, 212, 0.1)';
            ctx.fill();

            // Dot
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fillStyle = isTip ? '#ff6b9d' : '#00f5d4';
            ctx.fill();
            ctx.lineWidth = 1.5;
            ctx.strokeStyle = 'rgba(255,255,255,0.5)';
            ctx.stroke();
        }
    }

    // ─── Detection UI ────────────────────────────────────────────
    function updateDetectionUI(result) {
        const letterEl = $('#detected-letter');
        const confFill = $('#confidence-fill');
        const confValue = $('#confidence-value');

        if (result.pendingLetter || result.letter) {
            const display = result.letter || result.pendingLetter;
            letterEl.textContent = display === ' ' ? '␣' : display === 'DELETE' ? '⌫' : display;
            letterEl.className = `detected-letter ${result.stable ? 'stable pulse' : 'pending'}`;

            const pct = Math.round(result.confidence * 100);
            confFill.style.width = `${pct}%`;
            confValue.textContent = `${pct}%`;

            if (result.confidence > 0.7) {
                confFill.style.background = 'linear-gradient(90deg, #00f5d4, #00e676)';
            } else if (result.confidence > 0.5) {
                confFill.style.background = 'linear-gradient(90deg, #ffd93d, #ff9f1c)';
            } else {
                confFill.style.background = 'linear-gradient(90deg, #ff6b6b, #ee5a24)';
            }

            // Alt candidates
            const altEl = $('#alt-candidates');
            if (result.allCandidates && result.allCandidates.length > 1) {
                altEl.innerHTML = result.allCandidates.slice(1, 3)
                    .map(c => `<span class="alt-candidate">${c.letter === ' ' ? '␣' : c.letter} ${Math.round(c.confidence * 100)}%</span>`)
                    .join('');
            } else {
                altEl.innerHTML = '';
            }

            // Fullscreen overlay
            if (isFullscreen) {
                $('#fs-letter').textContent = display === ' ' ? '␣' : display === 'DELETE' ? '⌫' : display;
                $('#fs-text').textContent = currentText || '...';
            }
        } else {
            letterEl.textContent = '—';
            letterEl.className = 'detected-letter';
            confFill.style.width = '0%';
            confValue.textContent = '0%';
            $('#alt-candidates').innerHTML = '';
        }

        updateFingerStates(result.fingerStates);
    }

    function updateFingerStates(states) {
        const container = $('#finger-states');
        if (!states) {
            container.innerHTML = '<span class="finger-label">No hand detected</span>';
            return;
        }
        const fingers = ['thumb', 'index', 'middle', 'ring', 'pinky'];
        const icons = ['👍', '☝️', '✌️', '💍', '🤙'];
        container.innerHTML = fingers
            .map((f, i) => `<span class="finger-chip ${states[f] ? 'extended' : 'curled'}">${icons[i]} ${f}</span>`)
            .join('');
    }

    // ─── Handle Recognized Letter ────────────────────────────────
    function handleRecognizedLetter(letter, confidence) {
        const now = Date.now();
        if (letter === lastStableLetter && now - lastLetterTime < LETTER_COOLDOWN_MS) return;
        lastStableLetter = letter;
        lastLetterTime = now;

        // Track LPM
        lpmWindow.push(now);
        lpmWindow = lpmWindow.filter(t => now - t < 60000);

        if (letter === 'DELETE') {
            currentText = currentText.slice(0, -1);
            currentWordBuffer = currentWordBuffer.slice(0, -1);
        } else if (letter === ' ') {
            currentText += ' ';
            // Auto-speak word
            if (autoSpeak && currentWordBuffer.trim()) {
                speakText(currentWordBuffer);
            }
            currentWordBuffer = '';
        } else {
            currentText += letter;
            currentWordBuffer += letter;
        }

        updateTextDisplay();
        updatePredictions();
        addToHistory(letter, confidence);
        updateStats();

        // Effects
        spawnParticles(letter);
        playSound(letter);

        // Flash
        const td = $('#text-display');
        td.classList.add('flash');
        setTimeout(() => td.classList.remove('flash'), 300);
    }

    function updateTextDisplay() {
        const display = $('#text-display');
        if (currentText) {
            display.innerHTML = escapeHtml(currentText) + '<span class="text-cursor"></span>';
            display.classList.remove('placeholder');
        } else {
            display.innerHTML = 'Start signing to see text here...<span class="text-cursor"></span>';
            display.classList.add('placeholder');
        }
    }

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    // ─── Word Prediction ─────────────────────────────────────────
    function updatePredictions() {
        const bar = $('#prediction-bar');
        if (!currentWordBuffer || currentWordBuffer.length < 1) {
            bar.innerHTML = '<span class="prediction-label">💡 Word suggestions appear here</span>';
            return;
        }
        const predictions = wordPredictor.predict(currentWordBuffer);
        if (predictions.length === 0) {
            bar.innerHTML = '<span class="prediction-label">No suggestions</span>';
            return;
        }
        bar.innerHTML = '<span class="prediction-label">💡</span>' +
            predictions.map(w =>
                `<span class="prediction-pill" data-word="${w}">${w}</span>`
            ).join('');

        // Click handlers
        bar.querySelectorAll('.prediction-pill').forEach(pill => {
            pill.addEventListener('click', () => {
                const word = pill.dataset.word;
                // Replace current buffer with full word
                currentText = currentText.slice(0, currentText.length - currentWordBuffer.length) + word + ' ';
                currentWordBuffer = '';
                updateTextDisplay();
                updatePredictions();
                showToast(`Inserted: ${word}`, 'success');
                if (autoSpeak) speakText(word);
            });
        });
    }

    // ─── History ─────────────────────────────────────────────────
    function addToHistory(letter, confidence) {
        history.unshift({
            letter: letter === ' ' ? 'SPACE' : letter,
            time: new Date().toLocaleTimeString(),
            confidence: Math.round((confidence || 0) * 100),
        });
        if (history.length > 50) history.pop();
        renderHistory();
    }

    function renderHistory() {
        const container = $('#history-list');
        if (history.length === 0) {
            container.innerHTML = '<p class="history-empty">Recognized letters will appear here...</p>';
            return;
        }
        container.innerHTML = history
            .map(h => `<div class="history-item">
        <span class="history-letter">${h.letter}</span>
        <span class="history-conf">${h.confidence}%</span>
        <span class="history-time">${h.time}</span>
      </div>`)
            .join('');
    }

    // ─── Text-to-Speech ──────────────────────────────────────────
    function speak() {
        if (!currentText.trim()) {
            showToast('Nothing to speak! Sign some letters first.', 'warning');
            return;
        }
        speakText(currentText);
    }

    function speakText(text) {
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(text);
        const voices = window.speechSynthesis.getVoices();
        const voiceSelect = $('#voice-select');
        if (voiceSelect.value) {
            utterance.voice = voices.find(v => v.name === voiceSelect.value);
        }
        utterance.rate = parseFloat($('#speed-slider').value);
        utterance.pitch = 1;
        utterance.onstart = () => {
            $('#speakBtn').classList.add('speaking');
            $('#speakBtn').innerHTML = '🔊 Speaking...';
        };
        utterance.onend = () => {
            $('#speakBtn').classList.remove('speaking');
            $('#speakBtn').innerHTML = '🔊 Speak';
        };
        window.speechSynthesis.speak(utterance);
    }

    function loadVoices() {
        const voiceSelect = $('#voice-select');
        const voices = window.speechSynthesis.getVoices();
        voiceSelect.innerHTML = voices
            .filter(v => v.lang.startsWith('en'))
            .map(v => `<option value="${v.name}">${v.name} (${v.lang})</option>`)
            .join('');
    }

    // ─── Particle System ─────────────────────────────────────────
    function spawnParticles(letter) {
        const colors = ['#00f5d4', '#7b61ff', '#ff6b9d', '#ffd93d', '#00e676'];
        const x = window.innerWidth * 0.7;
        const y = window.innerHeight * 0.2;

        for (let i = 0; i < 25; i++) {
            particles.push({
                x: x + (Math.random() - 0.5) * 60,
                y: y + (Math.random() - 0.5) * 60,
                vx: (Math.random() - 0.5) * 8,
                vy: (Math.random() - 0.5) * 8 - 3,
                r: Math.random() * 4 + 2,
                color: colors[Math.floor(Math.random() * colors.length)],
                life: 1,
                decay: 0.01 + Math.random() * 0.02,
                letter: i === 0 ? letter : null,
            });
        }
    }

    function renderParticles() {
        particleCtx.clearRect(0, 0, particleCanvas.width, particleCanvas.height);

        for (let i = particles.length - 1; i >= 0; i--) {
            const p = particles[i];
            p.x += p.vx;
            p.y += p.vy;
            p.vy += 0.15; // gravity
            p.life -= p.decay;

            if (p.life <= 0) {
                particles.splice(i, 1);
                continue;
            }

            particleCtx.globalAlpha = p.life;

            if (p.letter) {
                particleCtx.font = `bold 24px 'JetBrains Mono', monospace`;
                particleCtx.fillStyle = '#00f5d4';
                particleCtx.textAlign = 'center';
                particleCtx.fillText(p.letter, p.x, p.y);
            } else {
                particleCtx.beginPath();
                particleCtx.arc(p.x, p.y, p.r * p.life, 0, Math.PI * 2);
                particleCtx.fillStyle = p.color;
                particleCtx.fill();
            }
        }

        particleCtx.globalAlpha = 1;
        requestAnimationFrame(renderParticles);
    }

    // ─── Sound Effects ───────────────────────────────────────────
    function playSound(letter) {
        if (!audioCtx) return;
        try {
            const osc = audioCtx.createOscillator();
            const gain = audioCtx.createGain();
            osc.connect(gain);
            gain.connect(audioCtx.destination);

            // Map letter to frequency for variety
            const baseFreq = 440;
            const charCode = letter.charCodeAt(0) - 65;
            const freq = baseFreq + charCode * 20;

            osc.type = 'sine';
            osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
            gain.gain.setValueAtTime(0.06, audioCtx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.2);

            osc.start();
            osc.stop(audioCtx.currentTime + 0.2);
        } catch (e) { /* Ignore audio errors */ }
    }

    // ─── Practice Mode ───────────────────────────────────────────
    function initPractice() {
        practiceIndex = 0;
        practiceResults = {};
        practiceActive = true;
        updatePracticeUI();
    }

    function handlePracticeLetter(letter) {
        const now = Date.now();
        if (letter === lastStableLetter && now - lastLetterTime < LETTER_COOLDOWN_MS) return;
        lastStableLetter = letter;
        lastLetterTime = now;

        const target = practiceLetters[practiceIndex];
        const correct = letter === target;

        practiceResults[target] = correct;
        spawnParticles(letter);
        playSound(letter);

        const feedback = $('#practice-feedback');
        feedback.textContent = correct ? '✅' : '❌';
        feedback.style.color = correct ? 'var(--accent-green)' : 'var(--accent-red)';

        $('#practice-result-text').textContent = correct
            ? `Correct! You signed "${target}"`
            : `You signed "${letter}" — target was "${target}"`;

        setTimeout(() => {
            practiceIndex++;
            if (practiceIndex >= practiceLetters.length) {
                finishPractice();
            } else {
                updatePracticeUI();
            }
        }, 1200);
    }

    function updatePracticeUI() {
        const target = practiceLetters[practiceIndex];
        $('#practice-letter').textContent = target;
        $('#practice-instruction').textContent = `Sign the letter "${target}" — (${practiceIndex + 1}/${practiceLetters.length})`;
        $('#practice-feedback').textContent = '👀';
        $('#practice-result-text').textContent = 'Show the gesture...';

        // Progress dots
        const dotsEl = $('#practice-progress');
        dotsEl.innerHTML = practiceLetters
            .map((l, i) => {
                let cls = 'practice-dot';
                if (i < practiceIndex) cls += practiceResults[l] ? ' correct' : '';
                if (i === practiceIndex) cls += ' current';
                else cls += ' waiting';
                return `<span class="${cls}">${l}</span>`;
            }).join('');
    }

    function finishPractice() {
        practiceActive = false;
        const correct = Object.values(practiceResults).filter(Boolean).length;
        const total = practiceLetters.length;
        const pct = Math.round(correct / total * 100);
        $('#practice-letter').textContent = '🎉';
        $('#practice-instruction').textContent = `Practice complete! Score: ${correct}/${total} (${pct}%)`;
        $('#practice-feedback').textContent = pct >= 70 ? '🏆' : '💪';
        $('#practice-result-text').textContent = pct >= 70
            ? 'Great job! You can sign well.'
            : 'Keep practicing! You\'ll get better.';
        showToast(`Practice score: ${correct}/${total} (${pct}%)`, pct >= 70 ? 'success' : 'info');
    }

    function skipPracticeLetter() {
        const target = practiceLetters[practiceIndex];
        practiceResults[target] = false;
        practiceIndex++;
        if (practiceIndex >= practiceLetters.length) {
            finishPractice();
        } else {
            updatePracticeUI();
        }
    }

    // ─── Statistics ──────────────────────────────────────────────
    function updateStats() {
        const stats = classifier.getStats();
        const elapsed = Math.max(1, (Date.now() - sessionStart) / 60000);

        $('#stat-total').textContent = stats.total;
        $('#stat-lpm').textContent = lpmWindow.length;
        $('#stat-session').textContent = `${Math.floor(elapsed)}m`;
        $('#stat-accuracy').textContent = history.length > 0
            ? `${Math.round(history.reduce((s, h) => s + h.confidence, 0) / history.length)}%`
            : '—';

        // Heatmap
        const heatEl = $('#letter-heatmap');
        heatEl.innerHTML = '';
        for (let i = 65; i <= 90; i++) {
            const letter = String.fromCharCode(i);
            const count = stats.perLetter[letter]?.recognized || 0;
            let cls = 'heatmap-cell';
            if (count > 5) cls += ' hot';
            else if (count > 0) cls += ' warm';
            const cell = document.createElement('span');
            cell.className = cls;
            cell.textContent = letter;
            cell.title = `${letter}: ${count} times`;
            heatEl.appendChild(cell);
        }
    }

    // ─── Letter Guide ────────────────────────────────────────────
    function updateLetterGuide() {
        const guide = $('#letter-guide');
        const letters = [
            { l: 'A', desc: 'Fist, thumb to side' },
            { l: 'B', desc: 'Flat hand, fingers together' },
            { l: 'C', desc: 'Curved hand (cup shape)' },
            { l: 'D', desc: 'Index up, others touch thumb' },
            { l: 'E', desc: 'All fingers curled down' },
            { l: 'F', desc: 'Thumb + index touch, others up' },
            { l: 'G', desc: 'Index pointing sideways' },
            { l: 'H', desc: 'Index + middle sideways' },
            { l: 'I', desc: 'Pinky up only' },
            { l: 'J', desc: 'Pinky up + draw J motion down' },
            { l: 'K', desc: 'Index + middle spread, thumb on mid' },
            { l: 'L', desc: 'L-shape (index + thumb)' },
            { l: 'M', desc: 'Three fingers over thumb (fist)' },
            { l: 'N', desc: 'Two fingers over thumb (fist)' },
            { l: 'O', desc: 'Fingertips touching thumb (circle)' },
            { l: 'P', desc: 'Like K but pointing down' },
            { l: 'Q', desc: 'Index + thumb pointing down' },
            { l: 'R', desc: 'Index + middle crossed' },
            { l: 'S', desc: 'Fist with thumb over fingers' },
            { l: 'T', desc: 'Thumb between index & middle' },
            { l: 'U', desc: 'Index + middle up, together' },
            { l: 'V', desc: 'Peace sign (spread apart)' },
            { l: 'W', desc: '3 fingers up (index/mid/ring)' },
            { l: 'X', desc: 'Index finger hooked/bent' },
            { l: 'Y', desc: 'Thumb + pinky out (shaka)' },
            { l: 'Z', desc: 'Index up + draw Z motion' },
            { l: '␣', desc: 'Open hand fully spread = Space' },
            { l: '⌫', desc: 'Thumbs down pointing = Delete' },
        ];
        guide.innerHTML = letters
            .map(item => `<div class="guide-item"><span class="guide-letter">${item.l}</span><span class="guide-desc">${item.desc}</span></div>`)
            .join('');
    }

    // ─── Fullscreen ──────────────────────────────────────────────
    function toggleFullscreen() {
        isFullscreen = !isFullscreen;
        document.body.classList.toggle('fullscreen-active', isFullscreen);
        if (isFullscreen) {
            document.documentElement.requestFullscreen?.().catch(() => { });
        } else {
            document.exitFullscreen?.().catch(() => { });
        }
    }

    // ─── Copy / Export ───────────────────────────────────────────
    function copyText() {
        if (!currentText.trim()) {
            showToast('Nothing to copy!', 'warning');
            return;
        }
        navigator.clipboard.writeText(currentText).then(() => {
            showToast('Copied to clipboard!', 'success');
        });
    }

    function exportText() {
        if (!currentText.trim()) {
            showToast('Nothing to export!', 'warning');
            return;
        }
        const blob = new Blob([currentText], { type: 'text/plain' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `signspeak-${new Date().toISOString().slice(0, 10)}.txt`;
        a.click();
        URL.revokeObjectURL(url);
        showToast('Exported as text file', 'success');
    }

    // ─── Mode Switching ──────────────────────────────────────────
    function switchMode(mode) {
        currentMode = mode;
        $$('.mode-btn').forEach(b => b.classList.remove('active'));
        $(`[data-mode="${mode}"]`).classList.add('active');
        $$('.view').forEach(v => v.classList.remove('active'));
        $(`#view-${mode}`).classList.add('active');

        if (mode === 'practice') {
            initPractice();
        }
        if (mode === 'stats') {
            updateStats();
        }
    }

    // ─── UI Setup ────────────────────────────────────────────────
    function setupUI() {
        // Camera
        $('#startBtn').addEventListener('click', toggleCamera);

        // TTS
        $('#speakBtn').addEventListener('click', speak);
        $('#clearBtn').addEventListener('click', () => {
            currentText = '';
            currentWordBuffer = '';
            updateTextDisplay();
            updatePredictions();
            showToast('Text cleared', 'success');
        });
        $('#stopSpeakBtn').addEventListener('click', () => {
            window.speechSynthesis.cancel();
            $('#speakBtn').classList.remove('speaking');
            $('#speakBtn').innerHTML = '🔊 Speak';
        });

        // Speed slider
        $('#speed-slider').addEventListener('input', (e) => {
            $('#speed-value').textContent = `${e.target.value}x`;
        });

        // Voices
        if (window.speechSynthesis.onvoiceschanged !== undefined) {
            window.speechSynthesis.onvoiceschanged = loadVoices;
        }
        loadVoices();

        // Auto-speak toggle
        $('#auto-speak-toggle').addEventListener('change', (e) => {
            autoSpeak = e.target.checked;
            showToast(autoSpeak ? 'Auto-speak ON — words spoken on Space' : 'Auto-speak OFF', 'info');
        });

        // Mode buttons
        $$('.mode-btn').forEach(btn => {
            btn.addEventListener('click', () => switchMode(btn.dataset.mode));
        });

        // Tab switching
        $$('.tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                $$('.tab-btn').forEach(b => b.classList.remove('active'));
                $$('.tab-panel').forEach(p => p.classList.remove('active'));
                btn.classList.add('active');
                $(`#${btn.dataset.tab}`).classList.add('active');
            });
        });

        // Fullscreen
        $('#fullscreenBtn')?.addEventListener('click', toggleFullscreen);

        // Copy / Export
        $('#copyBtn')?.addEventListener('click', copyText);
        $('#exportBtn')?.addEventListener('click', exportText);

        // Practice controls
        $('#skipBtn')?.addEventListener('click', skipPracticeLetter);
        $('#restartBtn')?.addEventListener('click', initPractice);

        updateTextDisplay();
        updatePredictions();
        renderHistory();
    }

    // ─── Toast ───────────────────────────────────────────────────
    function showToast(msg, type = 'info') {
        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        toast.textContent = msg;
        document.body.appendChild(toast);
        requestAnimationFrame(() => toast.classList.add('show'));
        setTimeout(() => {
            toast.classList.remove('show');
            setTimeout(() => toast.remove(), 300);
        }, 2500);
    }

    return { init };
})();

document.addEventListener('DOMContentLoaded', App.init);
