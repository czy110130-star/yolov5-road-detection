from pathlib import Path
import io
import time

import cv2
import torch
from PIL import Image
from flask import Flask, Response, request, render_template_string

app = Flask(__name__)

# 修改为你的 YOLOv5 源码目录
YOLOV5_DIR = Path(__file__).resolve().parent

# 修改为你训练得到的 best.pt 实际位置
WEIGHTS = (
    YOLOV5_DIR
    / "runs"
    / "train"
    / "road_yolov5s2"
    / "weights"
    / "best.pt"
)

if not WEIGHTS.exists():
    raise FileNotFoundError(f"找不到模型文件：{WEIGHTS}")

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print("正在加载模型，设备：", device)

model = torch.hub.load(
    str(YOLOV5_DIR),
    "custom",
    path=str(WEIGHTS),
    source="local",
)

model.to(device)
model.conf = 0.25
model.iou = 0.45
model.imgsz = 640

HTML = r"""
<!doctype html>
<html lang="zh-CN">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
    <meta name="theme-color" content="#f2f4f5">
    <title>路巡 AI · 道路目标检测</title>
    <style>
        :root {
            --ground: #f2f4f5;
            --surface: #ffffff;
            --raised: #eef0f1;
            --border: #e2e5e7;
            --control: #c7ccd0;
            --text: #111315;
            --muted: #60676d;
            --primary: #17191a;
            --accent: #b5471a;
            --positive: #247b50;
            --negative: #b42318;
            --radius-panel: 8px;
            --radius-control: 6px;
            --gap: 12px;
            --pad: 24px;
            --control-height: 44px;
            --font: "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
        }

        * { box-sizing: border-box; }

        html {
            min-height: 100%;
            background: var(--ground);
        }

        body {
            min-height: 100vh;
            min-height: 100dvh;
            margin: 0;
            color: var(--text);
            background: var(--ground);
            font-family: var(--font);
            font-size: 14px;
            line-height: 1.5;
            letter-spacing: 0;
            -webkit-font-smoothing: antialiased;
        }

        button, input { font: inherit; }
        button { -webkit-tap-highlight-color: transparent; }

        .app-shell {
            width: min(1180px, 100%);
            min-height: 100vh;
            min-height: 100dvh;
            margin: 0 auto;
            padding: 28px var(--pad) 36px;
        }

        .topbar {
            min-height: 44px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            margin-bottom: 24px;
        }

        .brand {
            display: flex;
            align-items: center;
            gap: 10px;
            min-width: 0;
        }

        .brand-mark {
            width: 28px;
            height: 28px;
            display: grid;
            place-items: center;
            flex: none;
            color: var(--surface);
            background: var(--primary);
            border-radius: 6px;
        }

        .brand-mark svg {
            width: 17px;
            height: 17px;
            stroke-width: 1.8;
        }

        .brand-name {
            font-size: 15px;
            font-weight: 600;
            white-space: nowrap;
        }

        .scope {
            color: var(--muted);
            font-size: 13px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }

        .service-state {
            min-height: 28px;
            display: inline-flex;
            align-items: center;
            gap: 8px;
            flex: none;
            padding: 4px 9px;
            color: var(--muted);
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 999px;
            font-size: 12px;
        }

        .service-state::before {
            content: "";
            width: 7px;
            height: 7px;
            background: var(--positive);
            border-radius: 50%;
        }

        .title-row {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 20px;
            margin-bottom: 20px;
        }

        h1, h2, p { margin: 0; }

        h1 {
            font-size: 24px;
            line-height: 1.2;
            font-weight: 600;
        }

        .title-copy {
            margin-top: 6px;
            color: var(--muted);
            font-size: 14px;
        }

        .model-meta {
            display: flex;
            gap: 18px;
            flex: none;
            color: var(--muted);
            font-size: 12px;
            font-variant-numeric: tabular-nums;
        }

        .workspace {
            display: grid;
            grid-template-columns: minmax(0, 1fr) minmax(320px, 0.78fr);
            align-items: stretch;
            gap: var(--gap);
        }

        .workspace > .panel {
            display: flex;
            flex-direction: column;
        }

        .panel {
            min-width: 0;
            overflow: hidden;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-panel);
        }

        .panel-header {
            min-height: 50px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            padding: 0 16px;
            border-bottom: 1px solid var(--border);
        }

        .panel-title {
            display: flex;
            align-items: center;
            gap: 8px;
            min-width: 0;
        }

        .panel-title svg {
            width: 16px;
            height: 16px;
            flex: none;
            color: var(--muted);
            stroke-width: 1.8;
        }

        h2 {
            font-size: 15px;
            font-weight: 600;
        }

        .status {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            color: var(--muted);
            font-size: 12px;
            white-space: nowrap;
        }

        .status-dot {
            width: 7px;
            height: 7px;
            flex: none;
            background: var(--control);
            border-radius: 50%;
        }

        .status[data-state="ready"] .status-dot,
        .status[data-state="done"] .status-dot { background: var(--positive); }
        .status[data-state="working"] .status-dot { background: var(--accent); }
        .status[data-state="error"] .status-dot { background: var(--negative); }

        .media-stage {
            position: relative;
            width: 100%;
            aspect-ratio: 4 / 3;
            overflow: hidden;
            background: #181b1d;
        }

        video, .source-preview, .result-image {
            width: 100%;
            height: 100%;
            display: block;
            object-fit: contain;
        }

        .source-preview, .result-image {
            position: absolute;
            inset: 0;
        }

        .is-hidden { display: none !important; }

        .empty-state {
            position: absolute;
            inset: 0;
            display: grid;
            align-content: center;
            justify-items: center;
            gap: 10px;
            padding: 28px;
            color: #c6cbcf;
            text-align: center;
        }

        .empty-state svg {
            width: 28px;
            height: 28px;
            stroke-width: 1.5;
        }

        .empty-state strong {
            color: #f5f6f7;
            font-size: 15px;
            font-weight: 500;
        }

        .empty-state span {
            max-width: 300px;
            color: #a8afb4;
            font-size: 13px;
        }

        .stage-badge {
            position: absolute;
            top: 12px;
            left: 12px;
            display: none;
            align-items: center;
            gap: 7px;
            min-height: 26px;
            padding: 4px 9px;
            color: #fff;
            background: rgba(17, 19, 21, 0.88);
            border-radius: 4px;
            font-size: 12px;
        }

        .stage-badge.is-visible { display: inline-flex; }

        .stage-badge::before {
            content: "";
            width: 7px;
            height: 7px;
            background: #e56b36;
            border-radius: 50%;
        }

        .scan-line {
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: #e56b36;
            opacity: 0;
            transform: translateY(0);
            pointer-events: none;
        }

        .media-stage.is-working .scan-line {
            opacity: 1;
            animation: scan 1.4s ease-in-out infinite;
        }

        @keyframes scan {
            0% { transform: translateY(0); }
            50% { transform: translateY(55vh); }
            100% { transform: translateY(0); }
        }

        .controls {
            display: grid;
            grid-template-columns: auto auto minmax(0, 1fr);
            align-items: center;
            gap: 8px;
            padding: 12px;
        }

        .button {
            min-height: var(--control-height);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            padding: 0 14px;
            border: 1px solid transparent;
            border-radius: var(--radius-control);
            cursor: pointer;
            font-weight: 600;
            transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease,
                transform 100ms ease;
        }

        .button svg {
            width: 17px;
            height: 17px;
            flex: none;
            stroke-width: 1.8;
        }

        .button:active:not(:disabled) { transform: translateY(1px); }

        .button:focus-visible, .file-button:focus-within {
            outline: 3px solid rgba(181, 71, 26, 0.22);
            outline-offset: 2px;
        }

        .button-secondary, .file-button {
            color: var(--text);
            background: var(--surface);
            border-color: var(--control);
        }

        .button-secondary:hover, .file-button:hover { background: var(--raised); }

        .button-primary {
            justify-self: end;
            min-width: 148px;
            color: #fff;
            background: var(--primary);
        }

        .button-primary:hover:not(:disabled) { background: #303335; }

        .button:disabled {
            color: #5f6569;
            background: #e7e9ea;
            cursor: not-allowed;
        }

        .file-button {
            position: relative;
            overflow: hidden;
        }

        .file-button input {
            position: absolute;
            width: 1px;
            height: 1px;
            opacity: 0;
            pointer-events: none;
        }

        .result-stage {
            position: relative;
            width: 100%;
            flex: 1;
            aspect-ratio: 4 / 3;
            overflow: hidden;
            background: #f4f5f5;
        }

        .result-stage .empty-state { color: var(--muted); }
        .result-stage .empty-state strong { color: var(--text); }
        .result-stage .empty-state span { color: var(--muted); }

        .result-summary {
            display: grid;
            grid-template-columns: 1fr 1fr;
            border-top: 1px solid var(--border);
        }

        .metric {
            min-height: 70px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            gap: 3px;
            padding: 12px 16px;
        }

        .metric + .metric { border-left: 1px solid var(--border); }

        .metric-label {
            color: var(--muted);
            font-size: 12px;
        }

        .metric-value {
            color: var(--text);
            font-size: 20px;
            line-height: 1.2;
            font-weight: 500;
            font-variant-numeric: tabular-nums;
        }

        .notice {
            min-height: 44px;
            display: flex;
            align-items: center;
            gap: 8px;
            margin-top: 12px;
            padding: 10px 12px;
            color: var(--muted);
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-control);
            font-size: 13px;
        }

        .notice svg {
            width: 16px;
            height: 16px;
            flex: none;
            stroke-width: 1.8;
        }

        .notice[data-state="error"] {
            color: var(--negative);
            border-color: #efc9c4;
            background: #fff8f7;
        }

        .notice[data-state="working"] {
            color: var(--accent);
            border-color: #edc8b5;
            background: #fffaf7;
        }

        .notice[data-state="done"] {
            color: var(--positive);
            border-color: #bcdcc9;
            background: #f6fbf8;
        }

        canvas { display: none; }

        @media (max-width: 860px) {
            .app-shell { padding: 18px 20px 28px; }
            .workspace { grid-template-columns: 1fr; }
            .workspace > .panel { display: block; }
            .model-meta { display: none; }
        }

        @media (max-width: 520px) {
            :root { --pad: 16px; }

            .app-shell {
                padding: max(14px, env(safe-area-inset-top)) 16px
                    max(24px, env(safe-area-inset-bottom));
            }

            .topbar {
                min-height: 40px;
                margin-bottom: 20px;
            }

            .scope, .service-state span { display: none; }

            .service-state {
                width: 28px;
                justify-content: center;
                padding: 0;
                border: 0;
                background: transparent;
            }

            .title-row {
                align-items: flex-start;
                margin-bottom: 16px;
            }

            h1 { font-size: 22px; }
            .title-copy { max-width: 290px; font-size: 13px; }
            .panel-header { min-height: 48px; padding: 0 14px; }

            .media-stage, .result-stage { aspect-ratio: 4 / 3; }

            video, .source-preview { object-fit: cover; }

            .controls {
                grid-template-columns: 1fr 1fr;
                padding: 10px;
            }

            .button {
                width: 100%;
                min-height: 46px;
                padding: 0 10px;
            }

            .button-primary {
                grid-column: 1 / -1;
                grid-row: 1;
                justify-self: stretch;
                min-width: 0;
            }

            .button-secondary, .file-button { grid-row: 2; }

            .metric { min-height: 66px; padding: 11px 14px; }
            .notice { margin-top: 10px; }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                scroll-behavior: auto !important;
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
            }
        }
    </style>
</head>
<body>
    <main class="app-shell">
        <header class="topbar">
            <div class="brand">
                <span class="brand-mark" aria-hidden="true">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor">
                        <path d="M8 3h8l3 18H5L8 3Z"></path>
                        <path d="M12 6v3M12 12v3M12 18v1"></path>
                    </svg>
                </span>
                <span class="brand-name">路巡 AI</span>
                <span class="scope">道路巡检工作台</span>
            </div>
            <span class="service-state" title="检测服务正常">
                <span>服务在线</span>
            </span>
        </header>

        <section class="title-row">
            <div>
                <h1>道路目标检测</h1>
                <p class="title-copy">拍摄道路画面，识别并标注巡检目标。</p>
            </div>
            <div class="model-meta" aria-label="模型信息">
                <span>YOLOv5</span>
                <span>输入 640 px</span>
                <span>{{ device_label }}</span>
            </div>
        </section>

        <section class="workspace" aria-label="检测工作区">
            <article class="panel">
                <header class="panel-header">
                    <div class="panel-title">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" aria-hidden="true">
                            <path d="M14.5 4 16 7h3a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2h3l1.5-3h5Z"></path>
                            <circle cx="12" cy="13" r="3.5"></circle>
                        </svg>
                        <h2>巡检画面</h2>
                    </div>
                    <span id="captureStatus" class="status" data-state="idle">
                        <span class="status-dot"></span>
                        <span id="captureStatusText">等待画面</span>
                    </span>
                </header>

                <div id="sourceStage" class="media-stage">
                    <video id="video" autoplay playsinline muted></video>
                    <img id="sourcePreview" class="source-preview is-hidden" alt="待检测道路画面">
                    <div id="sourceEmpty" class="empty-state">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" aria-hidden="true">
                            <path d="M14.5 4 16 7h3a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2h3l1.5-3h5Z"></path>
                            <circle cx="12" cy="13" r="3.5"></circle>
                        </svg>
                        <strong>还没有巡检画面</strong>
                        <span>开启相机，或直接拍照并选择已有图片。</span>
                    </div>
                    <span id="liveBadge" class="stage-badge">实时画面</span>
                    <span class="scan-line" aria-hidden="true"></span>
                </div>

                <div class="controls">
                    <button id="cameraButton" class="button button-secondary" type="button" onclick="startCamera()">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" aria-hidden="true">
                            <path d="M14.5 4 16 7h3a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2h3l1.5-3h5Z"></path>
                            <circle cx="12" cy="13" r="3.5"></circle>
                        </svg>
                        <span>开启相机</span>
                    </button>

                    <label class="button file-button">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" aria-hidden="true">
                            <path d="M4 17.5 8.5 13l3 3 2-2 6.5 6"></path>
                            <path d="M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Z"></path>
                            <circle cx="15.5" cy="8.5" r="1.5"></circle>
                        </svg>
                        <span>拍照 / 选择</span>
                        <input id="imageInput" type="file" accept="image/*" capture="environment">
                    </label>

                    <button id="detectButton" class="button button-primary" type="button" onclick="detect()" disabled>
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" aria-hidden="true">
                            <path d="M8 3H5a2 2 0 0 0-2 2v3M16 3h3a2 2 0 0 1 2 2v3M8 21H5a2 2 0 0 1-2-2v-3M16 21h3a2 2 0 0 0 2-2v-3"></path>
                            <path d="M8 12h8"></path>
                        </svg>
                        <span id="detectButtonText">检测当前画面</span>
                    </button>
                </div>
                <canvas id="canvas"></canvas>
            </article>

            <article class="panel">
                <header class="panel-header">
                    <div class="panel-title">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" aria-hidden="true">
                            <path d="M4 19V5a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2Z"></path>
                            <path d="M8 8h8M8 12h5M8 16h7"></path>
                        </svg>
                        <h2>检测结果</h2>
                    </div>
                    <span id="resultStatus" class="status" data-state="idle">
                        <span class="status-dot"></span>
                        <span id="resultStatusText">尚未检测</span>
                    </span>
                </header>

                <div id="resultStage" class="result-stage">
                    <img id="resultImage" class="result-image is-hidden" alt="道路目标检测结果">
                    <div id="resultEmpty" class="empty-state">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" aria-hidden="true">
                            <path d="M4 19V5a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2Z"></path>
                            <path d="m8 15 2.5-2.5L13 15l3-4 2 3"></path>
                        </svg>
                        <strong>检测结果会显示在这里</strong>
                        <span>选择画面后，点击“检测当前画面”。</span>
                    </div>
                </div>

                <div class="result-summary" aria-label="检测摘要">
                    <div class="metric">
                        <span class="metric-label">识别目标</span>
                        <span id="detectionCount" class="metric-value">—</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">推理耗时</span>
                        <span id="inferenceTime" class="metric-value">—</span>
                    </div>
                </div>
            </article>
        </section>

        <div id="notice" class="notice" data-state="idle" role="status" aria-live="polite">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" aria-hidden="true">
                <circle cx="12" cy="12" r="9"></circle>
                <path d="M12 11v5M12 8h.01"></path>
            </svg>
            <span id="noticeText">等待操作。HTTPS 环境可直接调用摄像头，其他环境可拍照上传。</span>
        </div>
    </main>

<script>
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const imageInput = document.getElementById("imageInput");
const sourcePreview = document.getElementById("sourcePreview");
const sourceEmpty = document.getElementById("sourceEmpty");
const liveBadge = document.getElementById("liveBadge");
const sourceStage = document.getElementById("sourceStage");
const cameraButton = document.getElementById("cameraButton");
const detectButton = document.getElementById("detectButton");
const detectButtonText = document.getElementById("detectButtonText");
const resultImage = document.getElementById("resultImage");
const resultEmpty = document.getElementById("resultEmpty");
const resultStage = document.getElementById("resultStage");
const detectionCount = document.getElementById("detectionCount");
const inferenceTime = document.getElementById("inferenceTime");

let stream = null;
let selectedFile = null;
let sourceUrl = null;
let resultUrl = null;
let isDetecting = false;

function setStatus(group, state, text) {
    const root = document.getElementById(group + "Status");
    const label = document.getElementById(group + "StatusText");
    root.dataset.state = state;
    label.textContent = text;
}

function setNotice(state, text) {
    document.getElementById("notice").dataset.state = state;
    document.getElementById("noticeText").textContent = text;
}

function setSourceReady(ready) {
    detectButton.disabled = !ready || isDetecting;
}

function stopCamera() {
    if (stream) {
        stream.getTracks().forEach((track) => track.stop());
        stream = null;
    }
    video.srcObject = null;
    liveBadge.classList.remove("is-visible");
}

function showCamera() {
    sourcePreview.classList.add("is-hidden");
    video.classList.remove("is-hidden");
    sourceEmpty.classList.add("is-hidden");
    liveBadge.classList.add("is-visible");
}

function showSelectedImage(file) {
    stopCamera();
    selectedFile = file;

    if (sourceUrl) {
        URL.revokeObjectURL(sourceUrl);
    }

    sourceUrl = URL.createObjectURL(file);
    sourcePreview.src = sourceUrl;
    sourcePreview.classList.remove("is-hidden");
    video.classList.add("is-hidden");
    sourceEmpty.classList.add("is-hidden");
    setStatus("capture", "ready", "图片已就绪");
    setNotice("idle", "画面已载入，可以开始检测。");
    setSourceReady(true);
}

async function startCamera() {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
        setStatus("capture", "error", "需要 HTTPS");
        setNotice("error", "当前浏览器不允许在普通 HTTP 页面调用摄像头，请使用 HTTPS 外网地址，或点击“拍照 / 选择”。");
        imageInput.click();
        return;
    }

    cameraButton.disabled = true;
    setStatus("capture", "working", "正在连接");
    setNotice("working", "正在请求摄像头权限。");

    try {
        stopCamera();
        selectedFile = null;
        stream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: { ideal: "environment" },
                width: { ideal: 1280 },
                height: { ideal: 960 }
            },
            audio: false
        });

        video.srcObject = stream;
        await video.play();
        showCamera();
        setStatus("capture", "ready", "相机已开启");
        setNotice("idle", "相机已连接。对准道路目标后开始检测。");
        setSourceReady(true);
    } catch (error) {
        setStatus("capture", "error", "相机不可用");
        setNotice("error", "无法打开摄像头，请检查浏览器权限，或改用“拍照 / 选择”。");
        setSourceReady(false);
    } finally {
        cameraButton.disabled = false;
    }
}

function frameFromCamera() {
    return new Promise((resolve, reject) => {
        if (!stream || video.readyState < 2 || !video.videoWidth) {
            reject(new Error("相机画面尚未准备好"));
            return;
        }

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const context = canvas.getContext("2d");
        context.drawImage(video, 0, 0, canvas.width, canvas.height);

        canvas.toBlob((blob) => {
            if (blob) {
                resolve(blob);
            } else {
                reject(new Error("无法读取当前画面"));
            }
        }, "image/jpeg", 0.88);
    });
}

async function detect() {
    if (isDetecting) {
        return;
    }

    if (!selectedFile && !stream) {
        setNotice("error", "请先开启相机，或拍照选择一张图片。");
        return;
    }

    isDetecting = true;
    setSourceReady(false);
    detectButtonText.textContent = "正在检测";
    sourceStage.classList.add("is-working");
    resultStage.setAttribute("aria-busy", "true");
    setStatus("result", "working", "分析中");
    setNotice("working", "模型正在分析当前画面，请稍候。");

    try {
        const imageBlob = selectedFile || await frameFromCamera();
        const formData = new FormData();
        formData.append("image", imageBlob, selectedFile?.name || "camera.jpg");

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            throw new Error(await response.text());
        }

        const resultBlob = await response.blob();

        if (resultUrl) {
            URL.revokeObjectURL(resultUrl);
        }

        resultUrl = URL.createObjectURL(resultBlob);
        resultImage.src = resultUrl;
        resultImage.classList.remove("is-hidden");
        resultEmpty.classList.add("is-hidden");

        const count = response.headers.get("X-Detection-Count");
        const milliseconds = response.headers.get("X-Inference-Ms");
        detectionCount.textContent = count === null ? "—" : count + " 个";
        inferenceTime.textContent = milliseconds === null ? "—" : milliseconds + " ms";

        setStatus("result", "done", "检测完成");
        setNotice("done", count === "0" ? "检测完成，当前画面未发现已训练类别。" : "检测完成，结果已标注在右侧画面中。");
    } catch (error) {
        setStatus("result", "error", "检测失败");
        setNotice("error", "检测失败：" + (error.message || "请稍后重试"));
    } finally {
        isDetecting = false;
        detectButtonText.textContent = "检测当前画面";
        sourceStage.classList.remove("is-working");
        resultStage.removeAttribute("aria-busy");
        setSourceReady(Boolean(selectedFile || stream));
    }
}

imageInput.addEventListener("change", () => {
    const file = imageInput.files?.[0];
    if (file) {
        showSelectedImage(file);
    }
});

window.addEventListener("beforeunload", () => {
    stopCamera();
    if (sourceUrl) {
        URL.revokeObjectURL(sourceUrl);
    }
    if (resultUrl) {
        URL.revokeObjectURL(resultUrl);
    }
});

if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    setStatus("capture", "idle", "上传模式");
    cameraButton.title = "当前地址不是 HTTPS，请使用拍照上传";
}
</script>
</body>
</html>
"""


@app.get("/")
def index():
    device_label = "GPU 推理" if device.startswith("cuda") else "CPU 推理"
    return render_template_string(HTML, device_label=device_label)


@app.post("/predict")
def predict():
    uploaded = request.files.get("image")

    if uploaded is None:
        return "没有收到图片", 400

    try:
        image = Image.open(io.BytesIO(uploaded.read())).convert("RGB")

        started_at = time.perf_counter()
        results = model(image, size=640)
        elapsed_ms = round((time.perf_counter() - started_at) * 1000)
        detection_count = len(results.xyxy[0])

        rendered = results.render()[0]
        rendered_bgr = cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
        success, encoded = cv2.imencode(".jpg", rendered_bgr)

        if not success:
            return "图片编码失败", 500

        response = Response(encoded.tobytes(), mimetype="image/jpeg")
        response.headers["X-Detection-Count"] = str(detection_count)
        response.headers["X-Inference-Ms"] = str(elapsed_ms)
        response.headers["Cache-Control"] = "no-store"
        return response

    except Exception as error:
        return f"推理失败：{error}", 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True
    )

