const MODEL_URL = "./model/model.json";
const CLASS_LABELS = ["Mask", "No Mask", "Mask Incorrect"];

const modelStatus = document.getElementById("modelStatus");
const modelFilesInput = document.getElementById("modelFiles");
const loadModelFilesBtn = document.getElementById("loadModelFiles");
const imageUpload = document.getElementById("imageUpload");
const webcam = document.getElementById("webcam");
const uploadedImage = document.getElementById("uploadedImage");
const overlay = document.getElementById("overlay");
const startWebcamBtn = document.getElementById("startWebcam");
const stopWebcamBtn = document.getElementById("stopWebcam");
const predictionText = document.getElementById("predictionText");
const confidenceText = document.getElementById("confidenceText");
const resultList = document.getElementById("resultList");

const ctx = overlay.getContext("2d");

let maskModel;
let faceModel;
let webcamStream;
let webcamLoopId;

function statusMessage(message, ok = true) {
	modelStatus.textContent = message;
	modelStatus.classList.toggle("is-error", !ok);
}

function softmax(values) {
	const maxVal = Math.max(...values);
	const exps = values.map((x) => Math.exp(x - maxVal));
	const sum = exps.reduce((a, b) => a + b, 0);
	return exps.map((x) => x / sum);
}

function colorForLabel(label) {
	if (label === "Mask") return "#2a9d8f";
	if (label === "No Mask") return "#e76f51";
	return "#f4a261";
}

function setCanvasSize(width, height) {
	overlay.width = width;
	overlay.height = height;
}

function clearOverlay() {
	ctx.clearRect(0, 0, overlay.width, overlay.height);
}

function toFaceTensor(source, box) {
	const [x1, y1] = box.topLeft;
	const [x2, y2] = box.bottomRight;
	const width = Math.max(1, Math.floor(x2 - x1));
	const height = Math.max(1, Math.floor(y2 - y1));

	return tf.tidy(() => {
		const sourceTensor = tf.browser.fromPixels(source);
		const faceTensor = sourceTensor.slice(
			[Math.max(0, Math.floor(y1)), Math.max(0, Math.floor(x1)), 0],
			[height, width, 3]
		);
		const resized = tf.image.resizeBilinear(faceTensor, [224, 224]);
		return resized.toFloat().div(255).expandDims(0);
	});
}

async function predictFace(source, box) {
	const inputTensor = toFaceTensor(source, box);
	const prediction = maskModel.predict(inputTensor);
	const raw = await prediction.data();
	tf.dispose([inputTensor, prediction]);

	let probs;
	if (raw.length === 1) {
		const pNoMask = 1 / (1 + Math.exp(-raw[0]));
		probs = [1 - pNoMask, pNoMask];
	} else {
		probs = softmax(Array.from(raw));
	}

	const maxProb = Math.max(...probs);
	const classIndex = probs.findIndex((p) => p === maxProb);
	const label = CLASS_LABELS[classIndex] || `Class ${classIndex}`;

	return {
		label,
		confidence: (maxProb * 100).toFixed(1),
		color: colorForLabel(label),
	};
}

function drawDetection(box, result) {
	const [x1, y1] = box.topLeft;
	const [x2, y2] = box.bottomRight;
	const width = x2 - x1;
	const height = y2 - y1;
	const tag = `${result.label} (${result.confidence}%)`;

	ctx.strokeStyle = result.color;
	ctx.lineWidth = 3;
	ctx.strokeRect(x1, y1, width, height);

	ctx.font = "bold 13px Manrope";
	const tagWidth = Math.ceil(ctx.measureText(tag).width) + 16;
	const tagY = y1 > 26 ? y1 - 26 : y1 + 4;

	ctx.fillStyle = result.color;
	ctx.fillRect(x1, tagY, tagWidth, 22);
	ctx.fillStyle = "#ffffff";
	ctx.fillText(tag, x1 + 8, tagY + 15);
}

function renderResults(results) {
	resultList.innerHTML = "";

	if (!results.length) {
		predictionText.textContent = "No face detected";
		predictionText.style.color = "#151515";
		confidenceText.textContent = "Confidence: -";
		return;
	}

	const top = results[0];
	predictionText.textContent = top.label;
	predictionText.style.color = top.color;
	confidenceText.textContent = `Confidence: ${top.confidence}%`;

	results.forEach((entry, index) => {
		const li = document.createElement("li");
		li.textContent = `Face ${index + 1}: ${entry.label} (${entry.confidence}%)`;
		li.style.color = entry.color;
		resultList.appendChild(li);
	});
}

async function runDetection(sourceElement) {
	if (!maskModel || !faceModel) return;

	const predictions = await faceModel.estimateFaces(sourceElement, false);
	clearOverlay();

	const results = [];
	for (const face of predictions) {
		const result = await predictFace(sourceElement, face);
		results.push(result);
		drawDetection(face, result);
	}

	renderResults(results);
}

async function tryLoadMaskModelFromUrl() {
	try {
		maskModel = await tf.loadGraphModel(MODEL_URL);
		return true;
	} catch (_graphError) {
		try {
			maskModel = await tf.loadLayersModel(MODEL_URL);
			return true;
		} catch (_layersError) {
			return false;
		}
	}
}

async function loadMaskModelFromSelectedFiles() {
	const files = Array.from(modelFilesInput.files || []);
	if (!files.length) {
		statusMessage("Choose model.json and .bin files first.", false);
		return;
	}

	const modelJsonFile = files.find((file) => file.name.endsWith(".json"));
	if (!modelJsonFile) {
		statusMessage("No model.json selected. Pick TensorFlow.js model files.", false);
		return;
	}

	statusMessage("Loading model from selected files...");

	try {
		maskModel = await tf.loadGraphModel(tf.io.browserFiles(files));
		statusMessage("Model loaded from selected files. Ready for detection.");
		return;
	} catch (_graphError) {
		try {
			maskModel = await tf.loadLayersModel(tf.io.browserFiles(files));
			statusMessage("Model loaded from selected files. Ready for detection.");
			return;
		} catch (finalError) {
			console.error(finalError);
			statusMessage(
				"Could not load selected model files. Ensure json and bin are from one conversion.",
				false
			);
		}
	}
}

async function startWebcam() {
	if (!maskModel || !faceModel) {
		statusMessage("Load a mask model first, then start webcam.", false);
		return;
	}
	if (webcamStream) return;

	uploadedImage.style.display = "none";
	webcam.style.display = "block";

	try {
		webcamStream = await navigator.mediaDevices.getUserMedia({
			video: { facingMode: "user" },
			audio: false,
		});
	} catch (error) {
		console.error(error);
		statusMessage("Webcam access denied or unavailable.", false);
		return;
	}

	webcam.srcObject = webcamStream;
	await webcam.play();
	setCanvasSize(webcam.videoWidth, webcam.videoHeight);

	const detectFrame = async () => {
		if (!webcamStream) return;
		await runDetection(webcam);
		webcamLoopId = requestAnimationFrame(detectFrame);
	};

	detectFrame();
}

function stopWebcam() {
	if (webcamLoopId) cancelAnimationFrame(webcamLoopId);
	webcamLoopId = null;

	if (webcamStream) {
		webcamStream.getTracks().forEach((track) => track.stop());
		webcamStream = null;
	}

	webcam.style.display = "none";
	clearOverlay();
}

async function handleImageUpload(event) {
	if (!maskModel || !faceModel) {
		statusMessage("Load a mask model first, then upload image.", false);
		return;
	}

	const file = event.target.files && event.target.files[0];
	if (!file) return;

	stopWebcam();
	const fileUrl = URL.createObjectURL(file);

	uploadedImage.onload = async () => {
		setCanvasSize(uploadedImage.naturalWidth, uploadedImage.naturalHeight);
		await runDetection(uploadedImage);
		URL.revokeObjectURL(fileUrl);
	};

	uploadedImage.src = fileUrl;
	uploadedImage.style.display = "block";
}

async function init() {
	try {
		statusMessage("Loading face detector...");
		faceModel = await blazeface.load();

		statusMessage("Loading mask model from ./model/model.json ...");
		const loadedFromFolder = await tryLoadMaskModelFromUrl();

		if (loadedFromFolder) {
			statusMessage("Models loaded. Ready for image upload or webcam detection.");
		} else {
			statusMessage(
				"No model found in /model. Use Choose Model Files to load model.json and .bin.",
				false
			);
		}
	} catch (error) {
		console.error(error);
		statusMessage("Face detector failed to load. Check internet and refresh.", false);
	}
}

loadModelFilesBtn.addEventListener("click", loadMaskModelFromSelectedFiles);
startWebcamBtn.addEventListener("click", startWebcam);
stopWebcamBtn.addEventListener("click", stopWebcam);
imageUpload.addEventListener("change", handleImageUpload);
window.addEventListener("beforeunload", stopWebcam);

init();
