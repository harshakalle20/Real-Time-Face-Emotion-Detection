const video = document.getElementById('webcam');
const canvas = document.getElementById('canvas');
const startBtn = document.getElementById('start-btn');
const stopBtn = document.getElementById('stop-btn');
const statusLabel = document.getElementById('live-status');
const emotionLabel = document.getElementById('emotion-label');
const probBars = document.getElementById('prob-bars');
const EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"];
const EMOTION_EMOJIS = {
    Angry: "😠",
    Disgust: "🤢",
    Fear: "😨",
    Happy: "😊",
    Sad: "😢",
    Surprise: "😮",
    Neutral: "😐",
    Uncertain: "🤔"
};
const FRAME_INTERVAL_MS = 150;
let stream = null, analysisTimer = null, sessionId = 0, currentCanvasBlob = null;
const csrfToken = document.querySelector('meta[name="csrf-token"]').content;

function initBars() {
    probBars.innerHTML = '';
    EMOTIONS.forEach(e => {
        probBars.innerHTML += `<div class="bar-row"><div class="bar-label">${EMOTION_EMOJIS[e]} ${e}</div><div class="bar-track"><div class="bar-fill" id="bar-${e}"></div></div></div>`;
    });
}

function stopFeed({ completed = false, preserveResult = false } = {}) {
    sessionId++;
    if (analysisTimer !== null) {
        clearTimeout(analysisTimer);
        analysisTimer = null;
    }
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    video.srcObject = null;
    if (!completed) currentCanvasBlob = null;

    statusLabel.textContent = completed ? "Analysis complete" : "Camera Offline";
    statusLabel.className = completed ? "status complete" : "status waiting";
    if (!completed) {
        document.getElementById('fps-display').textContent = "Analysis: stopped";
    }
    if (!preserveResult) emotionLabel.textContent = "Waiting...";
    startBtn.disabled = false;
    stopBtn.disabled = true;
}

function scheduleNextFrame(activeSession) {
    if (!stream || activeSession !== sessionId || analysisTimer !== null) return;
    analysisTimer = window.setTimeout(() => {
        analysisTimer = null;
        sendFrame(activeSession);
    }, FRAME_INTERVAL_MS);
}

async function sendFrame(activeSession) {
    if (!stream || activeSession !== sessionId) return;
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
        scheduleNextFrame(activeSession);
        return;
    }

    const startedAt = performance.now();
    try {
        canvas.width = 224;
        canvas.height = 224;
        canvas.getContext('2d').drawImage(video, 0, 0, 224, 224);
        const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg'));
        if (!blob) throw new Error("Could not capture a camera frame.");
        if (!stream || activeSession !== sessionId) return;

        currentCanvasBlob = blob;
        const formData = new FormData();
        formData.append('frame', blob, 'frame.jpg');
        const response = await fetch('/predict_frame', {
            method: 'POST',
            headers: { 'X-CSRF-Token': csrfToken },
            body: formData
        });
        const data = await response.json();
        if (!stream || activeSession !== sessionId) return;
        document.getElementById('fps-display').textContent =
            `Analysis: ${Math.round(performance.now() - startedAt)} ms`;

        if (!response.ok) {
            emotionLabel.textContent = data.error || "Prediction unavailable";
            stopFeed({ preserveResult: true });
            return;
        }

        if (!data.emotion) {
            emotionLabel.textContent = "Looking for a face...";
            document.getElementById('low-conf-warning').style.display = 'none';
            EMOTIONS.forEach(emotion => {
                document.getElementById(`bar-${emotion}`).style.width = "0%";
            });
            return;
        }

        if (
            !Array.isArray(data.probabilities)
            || data.probabilities.length !== EMOTIONS.length
            || !data.probabilities.every(Number.isFinite)
        ) {
            throw new Error("Prediction returned invalid emotion probabilities.");
        }

        const highestIndex = data.probabilities.indexOf(
            Math.max(...data.probabilities)
        );
        const highestEmotion = EMOTIONS[highestIndex];
        const highestProbability = data.probabilities[highestIndex];
        const confidenceText = `${(highestProbability * 100).toFixed(1)}%`;

        if (data.emotion === "Uncertain") {
            emotionLabel.textContent =
                `${EMOTION_EMOJIS.Uncertain} Low confidence - highest: ` +
                `${EMOTION_EMOJIS[highestEmotion]} ${highestEmotion} (${confidenceText})`;
            document.getElementById('low-conf-warning').style.display = 'block';
        } else {
            emotionLabel.textContent =
                `${EMOTION_EMOJIS[highestEmotion]} ${highestEmotion} (${confidenceText})`;
            document.getElementById('low-conf-warning').style.display = 'none';
        }

        EMOTIONS.forEach((emotion, index) => {
            const probability = data.probabilities[index];
            document.getElementById(`bar-${emotion}`).style.width =
                `${(probability * 100).toFixed(1)}%`;
        });
        stopFeed({ completed: true, preserveResult: true });
    } catch (error) {
        if (activeSession === sessionId) {
            console.error(error);
            emotionLabel.textContent = "Analysis unavailable";
            stopFeed({ preserveResult: true });
        }
    } finally {
        scheduleNextFrame(activeSession);
    }
}

async function sendFeedback(correctLabel) {
    if (!currentCanvasBlob) return alert("Start camera first.");
    const formData = new FormData();
    formData.append('image', currentCanvasBlob, 'feedback.jpg');
    formData.append('label', correctLabel);
    const res = await fetch('/save_feedback', {
        method: 'POST',
        headers: { 'X-CSRF-Token': csrfToken },
        body: formData
    });
    if (res.ok) alert(`Saved as ${correctLabel}!`);
}

startBtn.addEventListener('click', async () => {
    startBtn.disabled = true;
    statusLabel.textContent = "Requesting camera...";
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = stream;
        await video.play();
    } catch (error) {
        if (stream) stream.getTracks().forEach(track => track.stop());
        stream = null;
        video.srcObject = null;
        console.error(error);
        statusLabel.textContent = "Camera unavailable";
        statusLabel.className = "status waiting";
        emotionLabel.textContent = error.name === "NotAllowedError"
            ? "Allow camera access to start."
            : "Could not start the camera.";
        startBtn.disabled = false;
        return;
    }

    sessionId++;
    currentCanvasBlob = null;
    statusLabel.textContent = "Camera Active";
    statusLabel.className = "status active";
    document.getElementById('fps-display').textContent = "Analysis: waiting";
    emotionLabel.textContent = "Waiting for a face...";
    document.getElementById('low-conf-warning').style.display = 'none';
    stopBtn.disabled = false;
    initBars();
    sendFrame(sessionId);
});

stopBtn.addEventListener('click', () => {
    stopFeed();
});