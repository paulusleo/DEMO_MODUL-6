"""
DASHBOARD MODUL 6 — Deployment 3 model Modul 5 (+ 1 model ekstra) dengan Streamlit
Jalankan dari folder proyek:   python -m pdm run dashboard     (atau: streamlit run src/app.py)
"""
import base64
import gc
import html
import math
import os
import re
import random
import hashlib
import sys
import threading
from datetime import datetime
from pathlib import Path

# Hemat memori virtual/commit Windows agar model BERT, Keras, dan TabNet tetap stabil di RAM terbatas
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont

import predictors as P


def _patch_streamlit_keras_cleanup():
    """Hindari keras.backend.clear_session() antar-rerun karena tidak thread-safe di Keras 3."""
    try:
        from streamlit.runtime.scriptrunner import script_runner as _sr
        if getattr(_sr._clean_problem_modules, "_keras_safe_patched", False):
            return

        def _safe_clean_problem_modules() -> None:
            if "matplotlib.pyplot" in sys.modules:
                try:
                    sys.modules["matplotlib.pyplot"].close("all")
                except Exception:
                    pass

        _safe_clean_problem_modules._keras_safe_patched = True
        _sr._clean_problem_modules = _safe_clean_problem_modules
    except Exception:
        pass


_patch_streamlit_keras_cleanup()

# ============================================================
# KONSTANTA IDENTITAS, LABEL & PALET WARNA
# ============================================================
STUDENT_NAME = "Paulus Leo Martin"
STUDENT_NIM = "NIM 202310370311189"
STUDENT_INSTITUTION = "Universitas Muhammadiyah Malang"
STUDENT_PROGRAM = "Semester 7 · Praktikum Modul 6 (Deployment ML)"
STUDENT_EMAIL = "paulusleomartin@gmail.com"
STUDENT_GITHUB = "https://github.com/paulusleo/DEMO_MODUL-6"

COLORS = {
    "paper": "#3b82f6",
    "rock": "#2dd4bf",
    "scissors": "#f59e0b",
    "negative": "#f43f5e",
    "neutral": "#94a3b8",
    "positive": "#22c55e",
    ">50K": "#22c55e",
    "<=50K": "#94a3b8",
}

RPS = {
    "rock": "Batu",
    "paper": "Kertas",
    "scissors": "Gunting",
}

SENTIMEN = {
    "negative": "Negatif",
    "neutral": "Netral",
    "positive": "Positif",
}

SVG_ICONS = {
    "citra": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>',
    "teks": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "tabular": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/><path d="M3 9h18M9 21V9"/></svg>',
    "digit": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>',
    "ext": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>',
}

# ============================================================
# KONFIGURASI HALAMAN & TEMA OBSIDIAN BLACK
# ============================================================
st.set_page_config(
    page_title="ML Dashboard",
    page_icon=":material/analytics:",
    layout="wide",
)

IS_DARK = True


def get_theme_tokens(is_dark: bool) -> dict:
    if is_dark:
        return {
            "bg": "#080a0f",
            "sidebar_bg": "rgba(13, 16, 23, 0.90)",
            "surface": "rgba(15, 19, 28, 0.94)",
            "surface_solid": "#11151e",
            "surface_2": "rgba(25, 31, 44, 0.78)",
            "nav_active_bg": "rgba(45, 212, 191, 0.11)",
            "border": "rgba(255, 255, 255, 0.085)",
            "border_soft": "rgba(255, 255, 255, 0.055)",
            "border_strong": "rgba(45, 212, 191, 0.34)",
            "text": "#f3f4f6",
            "text_2": "#cbd5e1",
            "text_3": "#8b98ab",
            "brand_bg": "linear-gradient(135deg, #10b981 0%, #0f766e 55%, #1d4ed8 100%)",
            "brand_fg": "#ffffff",
            "accent_pine": "#2dd4bf",
            "accent_pine_btn": "#0f766e",
            "accent_pine_hover": "#115e59",
            "accent_pine_soft": "rgba(45, 212, 191, 0.12)",
            "accent_pine_border": "rgba(45, 212, 191, 0.28)",
            "accent_blue": "#60a5fa",
            "accent_blue_soft": "rgba(96, 165, 250, 0.13)",
            "accent_blue_border": "rgba(96, 165, 250, 0.32)",
            "accent_green": "#22c55e",
            "accent_green_soft": "rgba(34, 197, 94, 0.14)",
            "accent_crimson": "#fb7185",
            "accent_crimson_soft": "rgba(244, 63, 94, 0.16)",
            "accent_slate": "#94a3b8",
            "btn_dark_bg": "linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%)",
            "btn_dark_hover": "linear-gradient(135deg, #3b82f6 0%, #2563eb 100%)",
            "btn_dark_fg": "#ffffff",
            "track_bg": "rgba(255, 255, 255, 0.08)",
            "input_bg": "rgba(11, 14, 20, 0.90)",
            "grid_color": "rgba(255, 255, 255, 0.07)",
            "plot_font": "#94a3b8",
            "hover_bg": "#151a24",
            "shadow": "0 4px 20px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06)",
            "shadow_hover": "0 12px 32px rgba(0, 0, 0, 0.60), 0 0 0 1px rgba(45, 212, 191, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.10)",
            "cm_zero_bg": "rgba(255, 255, 255, 0.04)",
            "cm_zero_fg": "#94a3b8",
            "cm_low_bg": "rgba(59, 130, 246, 0.24)",
            "cm_low_fg": "#e2e8f0",
            "cm_high_bg": "linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%)",
            "cm_high_fg": "#ffffff",
        }
    return {
        "bg": "#f6f7f9",
        "sidebar_bg": "rgba(255, 255, 255, 0.94)",
        "surface": "rgba(255, 255, 255, 0.96)",
        "surface_solid": "#ffffff",
        "surface_2": "#f8f9fb",
        "nav_active_bg": "#eff2f6",
        "border": "#e5e7eb",
        "border_soft": "#eef0f3",
        "border_strong": "#cbd5e1",
        "text": "#111827",
        "text_2": "#4b5563",
        "text_3": "#6b7280",
        "brand_bg": "#111827",
        "brand_fg": "#ffffff",
        "accent_pine": "#1d5b4f",
        "accent_pine_btn": "#1d5b4f",
        "accent_pine_hover": "#15463d",
        "accent_pine_soft": "#e8f3ef",
        "accent_pine_border": "#cde3db",
        "accent_blue": "#2563eb",
        "accent_blue_soft": "#eff6ff",
        "accent_blue_border": "#bfdbfe",
        "accent_green": "#16a34a",
        "accent_green_soft": "#ecfdf3",
        "accent_crimson": "#d92d57",
        "accent_crimson_soft": "#fef1f4",
        "accent_slate": "#94a3b8",
        "btn_dark_bg": "#111827",
        "btn_dark_hover": "#1f2937",
        "btn_dark_fg": "#ffffff",
        "track_bg": "#eceff3",
        "input_bg": "#ffffff",
        "grid_color": "#eef0f3",
        "plot_font": "#6b7280",
        "hover_bg": "#ffffff",
        "shadow": "0 1px 2px rgba(16, 24, 40, 0.04), 0 4px 12px rgba(16, 24, 40, 0.03)",
        "shadow_hover": "0 8px 24px rgba(16, 24, 40, 0.08), 0 2px 6px rgba(16, 24, 40, 0.04)",
        "cm_zero_bg": "#f3f6fa",
        "cm_zero_fg": "#111827",
        "cm_low_bg": "#dce7fe",
        "cm_low_fg": "#111827",
        "cm_high_bg": "#3b76f6",
        "cm_high_fg": "#ffffff",
    }


T = get_theme_tokens(IS_DARK)


def _build_page_assembly_css(page_idx: int) -> str:
    """Animasi masuk halaman & pindah tab super responsif dan instan tanpa delay panjang."""
    return """
@keyframes vidEnter {
    from { opacity: 0; transform: translate3d(0, 8px, 0); }
    to   { opacity: 1; transform: none; }
}
@keyframes vidChartDraw {
    from { clip-path: inset(0 100% 0 0); opacity: 0.45; }
    to   { clip-path: inset(0 0 0 0); opacity: 1; }
}
.pg-head-wrap { animation: vidEnter 140ms cubic-bezier(0.22, 1, 0.36, 1) 0ms both !important; }
.b-kpi-card.d1, .perf-kpi.d1 { animation: vidEnter 150ms cubic-bezier(0.22, 1, 0.36, 1) 0ms both !important; }
.b-kpi-card.d2, .perf-kpi.d2 { animation: vidEnter 150ms cubic-bezier(0.22, 1, 0.36, 1) 18ms both !important; }
.b-kpi-card.d3, .perf-kpi.d3 { animation: vidEnter 150ms cubic-bezier(0.22, 1, 0.36, 1) 36ms both !important; }
.b-kpi-card.d4, .perf-kpi.d4 { animation: vidEnter 150ms cubic-bezier(0.22, 1, 0.36, 1) 54ms both !important; }
.st-key-card_beranda_epoch, .st-key-card_citra_input, .st-key-card_teks_input, .st-key-card_tab_diri, .st-key-card_digit_up {
    animation: vidEnter 160ms cubic-bezier(0.22, 1, 0.36, 1) 0ms both !important;
}
.st-key-card_beranda_flow, .st-key-card_citra_empty, .st-key-card_teks_empty, .st-key-card_tab_kerja, .st-key-card_digit_orig, .st-key-card_digit_orig_empty {
    animation: vidEnter 160ms cubic-bezier(0.22, 1, 0.36, 1) 20ms both !important;
}
.st-key-card_teks_quick_csv, .st-key-card_tab_uang, .st-key-card_digit_28, .st-key-card_digit_28_empty {
    animation: vidEnter 160ms cubic-bezier(0.22, 1, 0.36, 1) 35ms both !important;
}
.st-key-card_digit_res_empty, .ed-card.d3 {
    animation: vidEnter 160ms cubic-bezier(0.22, 1, 0.36, 1) 45ms both !important;
}
[data-testid="stPlotlyChart"] {
    animation: vidChartDraw 340ms cubic-bezier(0.22, 1, 0.36, 1) 0ms both !important;
}
"""


@st.cache_data(show_spinner=False)
def _build_cached_full_css(is_dark: bool) -> str:
    t = get_theme_tokens(is_dark)
    brand_bg = t["brand_bg"]
    page_bg = t["bg"]
    sidebar_bg = t["sidebar_bg"]
    page_assembly_css = _build_page_assembly_css(0)

    # Latar hitam berefek obsidian FULL 100% LAYAR dengan animasi bergerak halus (edge-to-edge)
    if is_dark:
        ambient_css = """
.stApp {
    background-color: #080a0f !important;
}
@keyframes obsidianAuroraA {
    0%   { transform: translate3d(-5%, -4%, 0) scale(1.02) rotate(0deg); opacity: 0.9; }
    35%  { transform: translate3d(6%, 5%, 0) scale(1.12) rotate(5deg); opacity: 1; }
    70%  { transform: translate3d(-2%, 7%, 0) scale(1.06) rotate(-4deg); opacity: 0.94; }
    100% { transform: translate3d(-5%, -4%, 0) scale(1.02) rotate(0deg); opacity: 0.9; }
}
@keyframes obsidianAuroraB {
    0%   { transform: translate3d(5%, 4%, 0) scale(1.03) rotate(0deg); opacity: 0.86; }
    40%  { transform: translate3d(-7%, -5%, 0) scale(1.14) rotate(-6deg); opacity: 1; }
    75%  { transform: translate3d(3%, -3%, 0) scale(1.08) rotate(3deg); opacity: 0.92; }
    100% { transform: translate3d(5%, 4%, 0) scale(1.03) rotate(0deg); opacity: 0.86; }
}
@keyframes bgGridDrift {
    0%   { transform: translate3d(0, 0, 0); }
    100% { transform: translate3d(32px, 32px, 0); }
}
@keyframes bgOrbFloat1 {
    0%   { transform: translate3d(0, 0, 0) scale(1); }
    33%  { transform: translate3d(18vw, 10vh, 0) scale(1.14); }
    66%  { transform: translate3d(6vw, 22vh, 0) scale(0.95); }
    100% { transform: translate3d(0, 0, 0) scale(1); }
}
@keyframes bgOrbFloat2 {
    0%   { transform: translate3d(0, 0, 0) scale(1); }
    35%  { transform: translate3d(-18vw, -12vh, 0) scale(1.16); }
    70%  { transform: translate3d(-6vw, -22vh, 0) scale(0.94); }
    100% { transform: translate3d(0, 0, 0) scale(1); }
}
@keyframes bgOrbFloat3 {
    0%   { transform: translate3d(0, 0, 0) scale(1); }
    50%  { transform: translate3d(-16vw, 14vh, 0) scale(1.14); }
    100% { transform: translate3d(0, 0, 0) scale(1); }
}
@keyframes bgOrbFloat4 {
    0%   { transform: translate3d(0, 0, 0) scale(1); }
    50%  { transform: translate3d(16vw, -14vh, 0) scale(1.12); }
    100% { transform: translate3d(0, 0, 0) scale(1); }
}
@keyframes bgRingSpinA {
    0%   { transform: perspective(900px) rotateX(66deg) rotateY(-14deg) rotateZ(0deg); }
    100% { transform: perspective(900px) rotateX(66deg) rotateY(-14deg) rotateZ(360deg); }
}
@keyframes bgRingSpinB {
    0%   { transform: perspective(900px) rotateX(70deg) rotateY(16deg) rotateZ(360deg); }
    100% { transform: perspective(900px) rotateX(70deg) rotateY(16deg) rotateZ(0deg); }
}
@keyframes bgBeamSweep {
    0%   { transform: translate3d(-35vw, -8vh, 0) rotate(-18deg); opacity: 0; }
    18%  { opacity: 0.65; }
    50%  { opacity: 0.45; }
    82%  { opacity: 0.65; }
    100% { transform: translate3d(125vw, 10vh, 0) rotate(-18deg); opacity: 0; }
}
@keyframes bgParticleRise {
    0%   { transform: translate3d(0, 106vh, 0) scale(0.75); opacity: 0; }
    10%  { opacity: 0.78; }
    88%  { opacity: 0.62; }
    100% { transform: translate3d(28px, -10vh, 0) scale(1.15); opacity: 0; }
}
.stApp::before {
    content: "";
    position: fixed;
    top: -18vh;
    left: -18vw;
    width: 136vw;
    height: 136vh;
    z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(42% 40% at 16% 18%, rgba(20, 184, 166, 0.24) 0%, rgba(20, 184, 166, 0.0) 70%),
        radial-gradient(42% 38% at 84% 20%, rgba(99, 102, 241, 0.20) 0%, rgba(99, 102, 241, 0.0) 72%),
        radial-gradient(40% 38% at 50% 52%, rgba(37, 99, 235, 0.13) 0%, rgba(37, 99, 235, 0.0) 72%);
    will-change: transform, opacity;
    animation: obsidianAuroraA 13s ease-in-out infinite;
}
.stApp::after {
    content: "";
    position: fixed;
    top: -18vh;
    left: -18vw;
    width: 136vw;
    height: 136vh;
    z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(46% 42% at 82% 82%, rgba(59, 130, 246, 0.24) 0%, rgba(59, 130, 246, 0.0) 70%),
        radial-gradient(42% 38% at 18% 84%, rgba(16, 185, 129, 0.20) 0%, rgba(16, 185, 129, 0.0) 72%),
        radial-gradient(36% 34% at 52% 16%, rgba(45, 212, 191, 0.12) 0%, rgba(45, 212, 191, 0.0) 70%);
    will-change: transform, opacity;
    animation: obsidianAuroraB 16s ease-in-out infinite;
}
[data-testid="stElementContainer"]:has(style) {
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}
[data-testid="stElementContainer"]:has(.bg-ambient-stage) {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    right: 0 !important;
    bottom: 0 !important;
    z-index: -1 !important;
    pointer-events: none !important;
    margin: 0 !important;
    padding: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    overflow: hidden !important;
}
.bg-ambient-stage {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 100vh;
    z-index: 0;
    pointer-events: none;
    overflow: hidden;
}
.bg-grid-drift {
    position: absolute;
    inset: -64px;
    background-image:
        radial-gradient(rgba(148, 163, 184, 0.13) 1px, transparent 1px);
    background-size: 32px 32px;
    will-change: transform;
    animation: bgGridDrift 8s linear infinite;
}
.bg-orb {
    position: absolute;
    border-radius: 50%;
    filter: blur(72px);
    will-change: transform;
}
.bg-orb-1 {
    width: 440px;
    height: 440px;
    top: -4%;
    left: 4%;
    background: radial-gradient(circle, rgba(45, 212, 191, 0.24) 0%, rgba(45, 212, 191, 0) 70%);
    animation: bgOrbFloat1 14s ease-in-out infinite;
}
.bg-orb-2 {
    width: 480px;
    height: 480px;
    bottom: -6%;
    right: 4%;
    background: radial-gradient(circle, rgba(59, 130, 246, 0.24) 0%, rgba(99, 102, 241, 0.10) 48%, rgba(59, 130, 246, 0) 72%);
    animation: bgOrbFloat2 17s ease-in-out infinite;
}
.bg-orb-3 {
    width: 400px;
    height: 400px;
    top: 8%;
    right: 6%;
    background: radial-gradient(circle, rgba(99, 102, 241, 0.20) 0%, rgba(99, 102, 241, 0) 72%);
    animation: bgOrbFloat3 16s ease-in-out infinite;
}
.bg-orb-4 {
    width: 420px;
    height: 420px;
    bottom: 6%;
    left: 6%;
    background: radial-gradient(circle, rgba(16, 185, 129, 0.20) 0%, rgba(16, 185, 129, 0) 72%);
    animation: bgOrbFloat4 18s ease-in-out infinite;
}
.bg-ring {
    position: absolute;
    border-radius: 50%;
    border: 1px solid rgba(45, 212, 191, 0.16);
    box-shadow: 0 0 32px rgba(45, 212, 191, 0.08), inset 0 0 32px rgba(59, 130, 246, 0.07);
    will-change: transform;
}
.bg-ring-1 {
    width: 560px;
    height: 560px;
    top: -120px;
    right: -100px;
    border-style: dashed;
    animation: bgRingSpinA 24s linear infinite;
}
.bg-ring-2 {
    width: 520px;
    height: 520px;
    bottom: -150px;
    left: -80px;
    border-color: rgba(96, 165, 250, 0.16);
    animation: bgRingSpinB 28s linear infinite;
}
.bg-beam {
    position: absolute;
    top: -20vh;
    left: 0;
    width: 280px;
    height: 150vh;
    background: linear-gradient(90deg, transparent 0%, rgba(45, 212, 191, 0.065) 45%, rgba(96, 165, 250, 0.075) 55%, transparent 100%);
    filter: blur(24px);
    will-change: transform, opacity;
    animation: bgBeamSweep 13s ease-in-out infinite;
}
.bg-beam-2 {
    animation-delay: -6.5s;
    background: linear-gradient(90deg, transparent 0%, rgba(99, 102, 241, 0.06) 45%, rgba(16, 185, 129, 0.065) 55%, transparent 100%);
}
.bg-pt {
    position: absolute;
    top: 0;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(165, 243, 252, 0.95) 0%, rgba(45, 212, 191, 0.38) 55%, transparent 100%);
    box-shadow: 0 0 10px rgba(45, 212, 191, 0.50);
    will-change: transform, opacity;
    animation: bgParticleRise linear infinite;
}
.bg-pt-1  { left:  4%; width: 4px; height: 4px; animation-duration: 11s; animation-delay: -1s; }
.bg-pt-2  { left: 11%; width: 3px; height: 3px; animation-duration: 14s; animation-delay: -6s; }
.bg-pt-3  { left: 18%; width: 5px; height: 5px; animation-duration: 16s; animation-delay: -3s; }
.bg-pt-4  { left: 26%; width: 3px; height: 3px; animation-duration: 12s; animation-delay: -8s; }
.bg-pt-5  { left: 34%; width: 4px; height: 4px; animation-duration: 15s; animation-delay: -2s; }
.bg-pt-6  { left: 42%; width: 5px; height: 5px; animation-duration: 17s; animation-delay: -10s; }
.bg-pt-7  { left: 50%; width: 3px; height: 3px; animation-duration: 13s; animation-delay: -4s; }
.bg-pt-8  { left: 58%; width: 4px; height: 4px; animation-duration: 15.5s; animation-delay: -9s; }
.bg-pt-9  { left: 66%; width: 5px; height: 5px; animation-duration: 14s; animation-delay: -1.5s; }
.bg-pt-10 { left: 74%; width: 3px; height: 3px; animation-duration: 12.5s; animation-delay: -7s; }
.bg-pt-11 { left: 81%; width: 4px; height: 4px; animation-duration: 16s; animation-delay: -5s; }
.bg-pt-12 { left: 88%; width: 5px; height: 5px; animation-duration: 13.5s; animation-delay: -11s; }
.bg-pt-13 { left: 93%; width: 3px; height: 3px; animation-duration: 14.5s; animation-delay: -3.5s; }
.bg-pt-14 { left: 97%; width: 4px; height: 4px; animation-duration: 11.5s; animation-delay: -6.5s; }
@media (prefers-reduced-motion: reduce) {
    .stApp::before, .stApp::after, .bg-grid-drift, .bg-orb, .bg-ring, .bg-beam, .bg-pt {
        animation: none !important;
    }
}
"""
    else:
        ambient_css = f"""
.stApp {{
    position: relative;
    isolation: isolate;
    background-color: {page_bg} !important;
    background-image: radial-gradient(rgba(17, 24, 39, 0.03) 1px, transparent 1px);
    background-size: 28px 28px;
}}
.stApp::before, .stApp::after {{
    content: none;
}}
"""

    base_css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600;6..72,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {{
    --bg: {page_bg};
    --sidebar-bg: {sidebar_bg};
    --surface: {t["surface"]};
    --surface-solid: {t["surface_solid"]};
    --surface-2: {t["surface_2"]};
    --nav-active-bg: {t["nav_active_bg"]};
    --border: {t["border"]};
    --border-soft: {t["border_soft"]};
    --border-strong: {t["border_strong"]};
    --text: {t["text"]};
    --text-2: {t["text_2"]};
    --text-3: {t["text_3"]};
    --brand-bg: {brand_bg};
    --brand-fg: {t["brand_fg"]};
    --accent-pine: {t["accent_pine"]};
    --accent-pine-btn: {t["accent_pine_btn"]};
    --accent-pine-hover: {t["accent_pine_hover"]};
    --accent-pine-soft: {t["accent_pine_soft"]};
    --accent-pine-border: {t["accent_pine_border"]};
    --accent-blue: {t["accent_blue"]};
    --accent-blue-soft: {t["accent_blue_soft"]};
    --accent-blue-border: {t["accent_blue_border"]};
    --accent-green: {t["accent_green"]};
    --accent-green-soft: {t["accent_green_soft"]};
    --accent-crimson: {t["accent_crimson"]};
    --accent-crimson-soft: {t["accent_crimson_soft"]};
    --accent-slate: {t["accent_slate"]};
    --btn-dark-bg: {t["btn_dark_bg"]};
    --btn-dark-hover: {t["btn_dark_hover"]};
    --btn-dark-fg: {t["btn_dark_fg"]};
    --track-bg: {t["track_bg"]};
    --input-bg: {t["input_bg"]};
    --shadow-card: {t["shadow"]};
    --shadow-hover: {t["shadow_hover"]};
    --radius-card: 14px;
    --radius-ctrl: 10px;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
}}

{ambient_css}

html, body, #root, [data-testid="stApp"] {{
    font-family: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
    color: var(--text) !important;
}}
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main {{
    background: transparent !important;
    color: var(--text) !important;
}}
[data-testid="stMainBlockContainer"] {{
    position: relative;
    z-index: 2;
}}

[data-testid="stAppDeployButton"],
.stDeployButton,
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
footer,
#MainMenu {{
    display: none !important;
}}
/* Jaga tinggi halaman agar posisi scroll TIDAK meloncat ke atas saat tombol ditekan */
[data-testid="stMain"] [data-stale="true"] {{
    opacity: 0.98 !important;
    transition: none !important;
}}
[data-testid="stHeader"] {{
    height: 2.3rem !important;
    min-height: 0 !important;
    background: transparent !important;
    backdrop-filter: none !important;
    pointer-events: none !important;
}}
[data-testid="stHeader"] button,
[data-testid="stHeader"] [data-testid="stExpandSidebarButton"] {{
    pointer-events: auto !important;
}}

.block-container,
[data-testid="stMainBlockContainer"] {{
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding-top: 2.75rem !important;
    padding-bottom: 2.6rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
}}

/* ================= PURE-CSS COUNT-UP (@property) & ANIMASI HALUS SESUAI VIDEO ================= */
@property --ci {{
    syntax: '<integer>';
    initial-value: 0;
    inherits: false;
}}
@property --cd1 {{
    syntax: '<integer>';
    initial-value: 0;
    inherits: false;
}}
@property --cd2 {{
    syntax: '<integer>';
    initial-value: 0;
    inherits: false;
}}
@keyframes countUpInt {{
    from {{ --ci: 0; }}
    to   {{ --ci: var(--ti); }}
}}
@keyframes countUp1d {{
    from {{ --ci: 0; --cd1: 0; }}
    to   {{ --ci: var(--ti); --cd1: var(--td1); }}
}}
@keyframes countUp3d {{
    from {{ --ci: 0; --cd1: 0; --cd2: 0; }}
    to   {{ --ci: var(--ti); --cd1: var(--td1); --cd2: var(--td2); }}
}}
.cnt-int {{
    counter-reset: ci var(--ci);
    animation: countUpInt 900ms var(--ease) both;
}}
.cnt-int::after {{
    content: counter(ci);
}}
.cnt-1d {{
    counter-reset: ci var(--ci) cd1 var(--cd1);
    animation: countUp1d 950ms var(--ease) both;
}}
.cnt-1d::after {{
    content: counter(ci) "." counter(cd1);
}}
.cnt-3d {{
    counter-reset: ci var(--ci) cd1 var(--cd1) cd2 var(--cd2);
    animation: countUp3d 950ms var(--ease) both;
}}
.cnt-3d::after {{
    content: counter(ci) "." counter(cd1) counter(cd2, decimal-leading-zero);
}}

@keyframes pageReveal {{
    from {{ opacity: 0; transform: translate3d(0, 10px, 0); }}
    to   {{ opacity: 1; transform: none; }}
}}
@keyframes cardRise {{
    from {{ opacity: 0; transform: translate3d(0, 14px, 0); }}
    to   {{ opacity: 1; transform: none; }}
}}
@keyframes tabReveal {{
    from {{ opacity: 0; transform: translate3d(0, 8px, 0); }}
    to   {{ opacity: 1; transform: none; }}
}}
@keyframes sparkDraw {{
    from {{ stroke-dashoffset: 320; }}
    to   {{ stroke-dashoffset: 0; }}
}}
@keyframes growBarX {{
    from {{ transform: scaleX(0); }}
    to   {{ transform: scaleX(1); }}
}}
@keyframes flowStepIn {{
    from {{ opacity: 0; transform: translate3d(0, 8px, 0); }}
    to   {{ opacity: 1; transform: none; }}
}}
@keyframes rowSlideIn {{
    from {{ opacity: 0; transform: translate3d(0, 6px, 0); }}
    to   {{ opacity: 1; transform: none; }}
}}
@keyframes tokPop {{
    from {{ opacity: 0; transform: translate3d(0, 5px, 0); }}
    to   {{ opacity: 1; transform: none; }}
}}
@keyframes cmPop {{
    from {{ opacity: 0; transform: scale(0.95); }}
    to   {{ opacity: 1; transform: none; }}
}}
@keyframes gaugeArcDraw {{
    from {{ stroke-dashoffset: 277; }}
    to   {{ stroke-dashoffset: var(--gauge-offset); }}
}}
@keyframes imgReveal {{
    from {{ opacity: 0; }}
    to   {{ opacity: 1; }}
}}
@keyframes skelPulse {{
    0%, 100% {{ opacity: 0.42; }}
    50%      {{ opacity: 0.82; }}
}}
.skel-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    padding: 18px 20px;
    margin-bottom: 14px;
}}
.skel-line {{
    border-radius: 6px;
    background: var(--track-bg);
    animation: skelPulse 1.1s ease-in-out infinite;
}}
.skel-status {{
    font-size: 12px;
    color: var(--text-3);
    margin-top: 12px;
}}

[data-baseweb="tab-panel"] {{
    animation: tabReveal 120ms var(--ease) both;
}}
[data-testid="stMain"] [data-testid="stImage"] img {{
    border-radius: 10px;
    animation: imgReveal 180ms var(--ease) both;
}}

/* ================= SIDEBAR (BISA DITUTUP PENUH + RAPAT ATAS) ================= */
[data-testid="stSidebar"] {{
    background: var(--sidebar-bg) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border-right: 1px solid var(--border) !important;
    z-index: 5;
}}
[data-testid="stSidebar"][aria-expanded="true"] {{
    min-width: 248px !important;
    max-width: 248px !important;
}}
[data-testid="stSidebar"][aria-expanded="false"] {{
    min-width: 0 !important;
    max-width: 0 !important;
    width: 0 !important;
    border-right: none !important;
}}
[data-testid="stElementContainer"]:has(iframe[height="0"]) {{
    position: absolute !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
    pointer-events: none !important;
    opacity: 0 !important;
}}
[data-testid="stSidebarHeader"] {{
    position: relative;
    z-index: 3;
    height: auto !important;
    min-height: 0 !important;
    padding: 12px 12px 2px 12px !important;
    margin-bottom: 0 !important;
}}
[data-testid="stSidebarContent"] {{
    padding-top: 0 !important;
}}
[data-testid="stSidebarUserContent"] {{
    padding: 4px 1rem 1rem 1rem !important;
    margin-top: 0 !important;
}}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
    gap: 0.45rem !important;
}}
[data-testid="stSidebar"] hr {{
    margin: 10px 0 !important;
    border-color: var(--border) !important;
}}

.brand-box {{
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 2px 4px 14px 2px;
    margin-bottom: 4px;
    border-bottom: 1px solid var(--border);
}}
.brand-mark {{
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: var(--brand-bg);
    color: var(--brand-fg);
    font-weight: 700;
    font-size: 13px;
    letter-spacing: -0.02em;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.brand-name {{
    font-size: 15px;
    font-weight: 700;
    color: var(--text);
    line-height: 1.2;
    letter-spacing: -0.015em;
}}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
    margin-bottom: 0 !important;
}}
.sb-section-lbl {{
    display: block;
    font-size: 10.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-3);
    line-height: 1.2;
    padding: 8px 4px 10px 4px;
    margin: 0;
}}

/* Navigasi sidebar */
.st-key-sb_nav_group {{
    padding: 0 !important;
    margin: 6px 0 8px 0 !important;
}}
.st-key-sb_nav_group,
.st-key-sb_nav_group [data-testid="stVerticalBlock"] {{
    gap: 6px !important;
}}
.st-key-sb_nav_group .stElementContainer,
.st-key-sb_nav_group .stButton {{
    margin: 0 !important;
    padding: 0 !important;
}}
.st-key-sb_nav_group button {{
    width: 100% !important;
    min-height: 38px !important;
    height: auto !important;
    padding: 7px 11px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 9px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    box-shadow: none !important;
    transition: background-color 200ms ease, color 200ms ease, border-color 200ms ease, transform 200ms var(--ease) !important;
}}
.st-key-sb_nav_group button:active {{
    transform: scale(0.98) !important;
}}
.st-key-sb_nav_group button > div,
.st-key-sb_nav_group button [data-testid="stMarkdownContainer"],
.st-key-sb_nav_group button p {{
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    text-align: left !important;
    gap: 9px !important;
    margin: 0 !important;
    line-height: 1.25 !important;
}}
.st-key-sb_nav_group button[kind="secondary"],
.st-key-sb_nav_group button[data-testid="stBaseButton-secondary"] {{
    background: transparent !important;
    border: 1px solid transparent !important;
    color: var(--text-2) !important;
}}
.st-key-sb_nav_group button[kind="secondary"]:hover,
.st-key-sb_nav_group button[data-testid="stBaseButton-secondary"]:hover {{
    background: var(--surface-2) !important;
    color: var(--text) !important;
    transform: translateX(3px) !important;
}}
.st-key-sb_nav_group button[kind="primary"],
.st-key-sb_nav_group button[data-testid="stBaseButton-primary"] {{
    background: var(--nav-active-bg) !important;
    border: 1px solid var(--accent-pine-border) !important;
    color: var(--accent-pine) !important;
    font-weight: 600 !important;
}}
.st-key-sb_nav_group button[kind="primary"] p,
.st-key-sb_nav_group button[data-testid="stBaseButton-primary"] p {{
    color: var(--text) !important;
    font-weight: 600 !important;
}}

.sb-status-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 4px 4px;
    font-size: 13px;
    color: var(--text-2);
    border-radius: 6px;
    transition: background-color 180ms ease;
}}
.sb-status-row:hover {{
    background: var(--surface-2);
}}
.sb-status-badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--text-3);
}}
.status-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}}
.dot-ready {{
    background-color: var(--accent-green);
}}
.dot-missing {{ background-color: #f59e0b; }}

.sb-footer {{
    margin-top: 16px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    font-size: 12px;
    color: var(--text-3);
    line-height: 1.5;
}}
.sb-footer-name {{
    color: var(--text-2);
    font-weight: 500;
}}

/* ================= HEADER HALAMAN EDITORIAL ================= */
.pg-head-wrap {{
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 18px;
    flex-wrap: nowrap;
    margin-bottom: 22px;
    animation: cardRise 380ms var(--ease) both;
}}
@media (max-width: 980px) {{
    .pg-head-wrap {{ flex-wrap: wrap; }}
}}
.pg-head-left {{
    flex: 1 1 auto;
    min-width: 0;
}}
.pg-crumb {{
    font-size: 12px;
    color: var(--text-3);
    margin-bottom: 6px;
}}
.pg-title {{
    font-size: 26px !important;
    font-weight: 700 !important;
    color: var(--text) !important;
    letter-spacing: -0.025em !important;
    line-height: 1.2 !important;
    margin: 0 !important;
    padding: 0 !important;
}}
.pg-title-serif {{
    font-family: 'Newsreader', Georgia, serif !important;
    font-size: 32px !important;
    font-weight: 600 !important;
    color: var(--text) !important;
    letter-spacing: -0.02em !important;
    line-height: 1.15 !important;
    margin: 0 !important;
    padding: 0 !important;
}}
.pg-sub {{
    font-size: 13.5px;
    color: var(--text-2);
    margin: 9px 0 6px 0;
    line-height: 1.5;
}}
.pg-pills {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    flex-shrink: 0;
    justify-content: flex-end;
}}
.pg-pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 6px 12px;
    border-radius: 9px;
    background: var(--surface);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid var(--border);
    font-size: 12.5px;
    color: var(--text-3);
    white-space: nowrap;
    box-shadow: var(--shadow-card);
    transition: transform 220ms var(--ease), border-color 220ms ease;
}}
.pg-pill:hover {{
    transform: translateY(-2px);
    border-color: var(--border-strong);
}}
.pg-pill strong {{
    color: var(--text);
    font-weight: 600;
}}
.b-ready-pill {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 7px;
    width: 100%;
    height: 38px;
    padding: 0 14px;
    border-radius: 9px;
    background: var(--surface);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid var(--border);
    font-size: 12.5px;
    font-weight: 500;
    color: var(--text-2);
    white-space: nowrap;
    box-shadow: var(--shadow-card);
}}

/* ================= KARTU OBSIDIAN GLASS & KONTAINER STREAMLIT ================= */
[data-testid="stVerticalBlockBorderWrapper"],
[class*="st-key-card_"] {{
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-card) !important;
    padding: 20px 22px 24px 22px !important;
    box-shadow: var(--shadow-card) !important;
    animation: cardRise 280ms var(--ease) both;
    transition: border-color 200ms ease, box-shadow 220ms var(--ease), transform 220ms var(--ease);
}}
[data-testid="stVerticalBlockBorderWrapper"]:hover,
[class*="st-key-card_"]:hover {{
    border-color: var(--border-strong) !important;
    box-shadow: var(--shadow-hover) !important;
}}

.ed-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    padding: 18px 20px;
    box-shadow: var(--shadow-card);
    box-sizing: border-box;
    min-width: 0;
    animation: cardRise 280ms var(--ease) both;
    transition: border-color 200ms ease, box-shadow 220ms var(--ease), transform 220ms var(--ease);
}}
.ed-card:hover {{
    border-color: var(--border-strong);
    box-shadow: var(--shadow-hover);
}}

.sec-head {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
}}
.sec-title {{
    font-size: 15px;
    font-weight: 600;
    color: var(--text);
    letter-spacing: -0.015em;
    margin: 0;
    line-height: 1.3;
}}
.sec-sub {{
    font-size: 12.5px;
    color: var(--text-3);
    margin: 3px 0 0 0;
    line-height: 1.45;
}}
.sec-legend {{
    display: inline-flex;
    align-items: center;
    gap: 14px;
    font-size: 12px;
    color: var(--text-2);
    white-space: nowrap;
    padding-top: 2px;
}}
.leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
}}
.leg-line-solid {{
    width: 14px;
    height: 2px;
    background: #3b82f6;
    display: inline-block;
}}
.leg-line-dash {{
    width: 14px;
    height: 0;
    border-top: 2px dashed #2dd4bf;
    display: inline-block;
}}

/* ================= BERANDA: 4 KPI SPARKLINE & ALUR DEPLOYMENT ================= */
.b-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    align-items: stretch;
    margin: 18px 0 20px 0;
}}
@media (max-width: 1040px) {{
    .b-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 560px) {{
    .b-kpi-grid {{ grid-template-columns: 1fr; }}
}}
.b-kpi-card {{
    position: relative;
    overflow: hidden;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    padding: 18px 18px 16px 18px;
    box-shadow: var(--shadow-card);
    display: flex;
    flex-direction: column;
    min-width: 0;
    animation: cardRise 400ms var(--ease) both;
    transition: transform 200ms ease, border-color 200ms ease, box-shadow 200ms ease;
}}
.b-kpi-card:hover {{
    transform: translateY(-3px);
    border-color: var(--border-strong);
}}
.d1 {{ animation-delay: 0ms !important; }}
.d2 {{ animation-delay: 80ms !important; }}
.d3 {{ animation-delay: 160ms !important; }}
.d4 {{ animation-delay: 240ms !important; }}
.d5 {{ animation-delay: 320ms !important; }}

.bk-head {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 12px;
}}
.bk-title {{
    font-size: 13.5px;
    font-weight: 600;
    color: var(--text);
    line-height: 1.3;
}}
.bk-algo {{
    font-size: 11.5px;
    color: var(--text-3);
    margin-top: 2px;
}}
.bk-icon {{
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: var(--accent-pine-soft);
    border: 1px solid var(--accent-pine-border);
    color: var(--accent-pine);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.bk-val {{
    font-size: 31px;
    font-weight: 700;
    color: var(--text);
    line-height: 1.08;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
}}
.bk-pct {{
    font-size: 16px;
    font-weight: 500;
    color: var(--text-3);
    margin-left: 2px;
}}
.bk-sub {{
    font-size: 11.5px;
    color: var(--text-3);
    margin: 4px 0 10px 0;
}}
.bk-spark {{
    width: 100%;
    height: 36px;
    display: block;
    overflow: visible;
    margin-top: auto;
}}
.bk-spark-path {{
    fill: none;
    stroke-width: 2.0;
    stroke-linecap: round;
    stroke-linejoin: round;
    stroke-dasharray: 320;
    animation: sparkDraw 1000ms var(--ease) both;
}}
.bk-spark-dot {{
    opacity: 1;
}}
.bk-foot {{
    font-size: 11.5px;
    color: var(--text-3);
    margin-top: 8px;
}}

/* Samakan tinggi kartu antar-kolom agar seimbang tanpa ruang kosong */
.st-key-beranda_row2,
.st-key-digit_row_main,
.st-key-tab_row_form,
.st-key-tab_row_res {{
    margin-bottom: 16px;
}}
.st-key-beranda_row2 [data-testid="stHorizontalBlock"],
.st-key-digit_row_main [data-testid="stHorizontalBlock"],
.st-key-tab_row_form [data-testid="stHorizontalBlock"],
.st-key-tab_row_res [data-testid="stHorizontalBlock"],
[class*="st-key-perf_row_"] [data-testid="stHorizontalBlock"] {{
    align-items: stretch !important;
}}
.st-key-beranda_row2 .st-key-card_beranda_epoch,
.st-key-beranda_row2 .st-key-card_beranda_flow {{
    height: 425px !important;
    min-height: 425px !important;
    max-height: 425px !important;
    box-sizing: border-box !important;
}}
.st-key-digit_row_main [data-testid="stColumn"],
.st-key-digit_row_main [data-testid="stColumn"] > div,
.st-key-digit_row_main [data-testid="stColumn"] > div > [data-testid="stVerticalBlock"],
.st-key-digit_row_main [data-testid="stLayoutWrapper"],
.st-key-digit_row_main [data-testid="stElementContainer"]:has([class*="st-key-card_digit_"]),
.st-key-digit_row_main [data-testid="stVerticalBlockBorderWrapper"],
.st-key-digit_row_main .st-key-card_digit_orig,
.st-key-digit_row_main .st-key-card_digit_28,
.st-key-digit_row_main .st-key-card_digit_orig_empty,
.st-key-digit_row_main .st-key-card_digit_28_empty,
.st-key-digit_row_main .st-key-card_digit_res_empty,
[class*="st-key-perf_row_"] [data-testid="stColumn"],
[class*="st-key-perf_row_"] [data-testid="stColumn"] > div,
[class*="st-key-perf_row_"] [data-testid="stColumn"] > div > [data-testid="stVerticalBlock"],
[class*="st-key-perf_row_"] [data-testid="stLayoutWrapper"],
[class*="st-key-perf_row_"] [data-testid="stElementContainer"]:has([class*="st-key-card_perf_"]),
[class*="st-key-perf_row_"] [data-testid="stVerticalBlockBorderWrapper"],
[class*="st-key-perf_row_"] [class*="st-key-card_perf_"] {{
    display: flex !important;
    flex-direction: column !important;
    flex: 1 1 auto !important;
    height: 100% !important;
    box-sizing: border-box !important;
}}
.st-key-tab_row_form [data-testid="stColumn"],
.st-key-tab_row_form [data-testid="stColumn"] > div,
.st-key-tab_row_form [data-testid="stColumn"] > div > [data-testid="stVerticalBlock"],
.st-key-tab_row_form [data-testid="stLayoutWrapper"],
.st-key-tab_row_form [data-testid="stElementContainer"]:has([class*="st-key-card_tab_"]),
.st-key-tab_row_form [data-testid="stVerticalBlockBorderWrapper"],
.st-key-tab_row_form [class*="st-key-card_tab_"] {{
    display: flex !important;
    flex-direction: column !important;
    flex: 1 1 auto !important;
    height: 100% !important;
    box-sizing: border-box !important;
}}
.st-key-tab_row_form [class*="st-key-card_tab_"] {{
    padding: 20px 22px 24px 22px !important;
}}
.st-key-tab_row_form [class*="st-key-card_tab_"] > [data-testid="stVerticalBlock"] {{
    flex: 1 1 auto !important;
    height: auto !important;
}}
.st-key-card_tab_uang [data-testid="stElementContainer"]:has(.tab-auto-box) {{
    margin-top: 2px !important;
    padding-top: 0 !important;
    padding-bottom: 0 !important;
}}
.tab-auto-box {{
    margin: 2px 0 4px 0 !important;
    padding: 12px 14px;
    border-radius: 10px;
    background: var(--surface-2);
    border: 1px solid var(--border);
}}
.tab-auto-lbl {{
    font-size: 10.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-3);
    margin-bottom: 6px;
}}
.tab-auto-val {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px 12px;
    font-size: 12px;
    color: var(--text-2);
    line-height: 1.45;
}}
.tab-auto-note {{
    font-size: 11.5px;
    color: var(--text-3);
    margin-top: 6px;
    line-height: 1.4;
}}
.tab-auto-item {{
    white-space: nowrap;
}}
@media (max-width: 900px) {{
    .st-key-tab_row_form [class*="st-key-card_tab_"] {{
        min-height: 0 !important;
        height: auto !important;
    }}
}}
.st-key-tab_row_res [data-testid="stColumn"],
.st-key-tab_row_res [data-testid="stColumn"] [data-testid="stVerticalBlock"],
.st-key-tab_row_res [data-testid="stLayoutWrapper"],
.st-key-tab_row_res [class*="st-key-card_tab_"] {{
    display: flex !important;
    flex-direction: column !important;
    flex: 1 1 auto !important;
    height: 100% !important;
}}
.st-key-tab_row_res .res-card,
.st-key-tab_row_res .ed-card {{
    flex: 1 1 auto !important;
    margin-bottom: 0 !important;
}}
.st-key-digit_row_main .digit-right-stack {{
    display: flex;
    flex-direction: column;
    gap: 14px;
    flex: 1 1 auto;
    height: 100%;
}}
.st-key-digit_row_main .res-card {{
    margin-bottom: 0 !important;
    flex: 1 1 auto;
}}
.digit-placeholder {{
    min-height: 248px;
    flex: 1 1 auto;
    border-radius: 12px;
    border: 1px dashed var(--border-strong);
    background: var(--surface-2);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
    padding: 20px;
    text-align: center;
    color: var(--text-3);
    font-size: 12.5px;
    line-height: 1.45;
}}
.digit-placeholder-dark {{
    background-color: rgba(6, 8, 12, 0.85);
    background-image:
        linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px);
    background-size: 18px 18px;
}}
.digit-ph-icon {{
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: var(--accent-pine-soft);
    border: 1px solid var(--accent-pine-border);
    color: var(--accent-pine);
    display: inline-flex;
    align-items: center;
    justify-content: center;
}}
.st-key-beranda_row2 .st-key-card_beranda_flow > [data-testid="stElementContainer"]:last-child,
.st-key-beranda_row2 .st-key-card_beranda_flow [data-testid="stMarkdownContainer"] {{
    display: flex !important;
    flex-direction: column !important;
    flex: 1 1 auto !important;
}}
.b-flow-list {{
    list-style: none;
    padding: 0;
    margin: 6px 0 0 0;
    display: flex;
    flex-direction: column;
    flex: 1 1 auto;
    justify-content: space-between;
}}
.b-flow-item {{
    display: flex;
    align-items: flex-start;
    gap: 12px;
    padding: 10px 6px;
    border-bottom: 1px solid var(--border-soft);
    border-radius: 8px;
    animation: flowStepIn 420ms var(--ease) both;
    transition: background-color 200ms ease, transform 220ms var(--ease);
}}
.b-flow-item:hover {{
    background: var(--surface-2);
    transform: translateX(4px);
}}
.b-flow-item:last-child {{
    border-bottom: none;
    padding-bottom: 4px;
}}
.b-flow-num {{
    width: 24px;
    height: 24px;
    border-radius: 6px;
    background: var(--accent-pine-soft);
    border: 1px solid var(--accent-pine-border);
    color: var(--accent-pine);
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11.5px;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 1px;
    transition: transform 220ms var(--ease);
}}
.b-flow-item:hover .b-flow-num {{
    transform: scale(1.1);
}}
.b-flow-t {{
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
    line-height: 1.3;
}}
.b-flow-d {{
    font-size: 12px;
    color: var(--text-3);
    margin-top: 2px;
    line-height: 1.35;
}}

/* ================= TABEL EDITORIAL (RIWAYAT & CLASSIFICATION REPORT) ================= */
.ed-table-wrap {{
    width: 100%;
    overflow-x: auto;
}}
.ed-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}}
.ed-table th {{
    text-align: left;
    font-size: 11.5px;
    font-weight: 500;
    color: var(--text-3);
    padding: 7px 10px 9px 10px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
}}
.ed-table td {{
    padding: 11px 10px;
    border-bottom: 1px solid var(--border-soft);
    color: var(--text);
    vertical-align: middle;
}}
.ed-table tbody tr {{
    animation: rowSlideIn 360ms var(--ease) both;
    transition: background-color 180ms ease;
}}
.ed-table tbody tr:hover {{
    background: var(--surface-2);
}}
.ed-table tr:last-child td {{
    border-bottom: none;
}}
.ed-mono {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12.5px;
    color: var(--text);
    white-space: nowrap;
}}
.ed-muted {{
    color: var(--text-2);
}}
.ed-pill {{
    display: inline-flex;
    align-items: center;
    padding: 3px 9px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
}}
.ed-pill-pine {{ background: var(--accent-pine-soft); color: var(--accent-pine); border: 1px solid var(--accent-pine-border); }}
.ed-pill-crimson {{ background: var(--accent-crimson-soft); color: var(--accent-crimson); }}
.ed-pill-slate {{ background: var(--surface-2); color: var(--text-2); border: 1px solid var(--border); }}

.conf-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 150px;
}}
.bar-track {{
    flex: 1;
    height: 6px;
    border-radius: 999px;
    background: var(--track-bg);
    overflow: hidden;
    min-width: 72px;
}}
.bar-fill {{
    height: 100%;
    border-radius: 999px;
    transform-origin: left center;
    animation: growBarX 880ms var(--ease) both;
}}
.conf-pct {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12px;
    font-weight: 600;
    color: var(--text);
    min-width: 44px;
    text-align: right;
}}
.eval-model-cell {{
    display: flex;
    align-items: center;
    gap: 10px;
}}
.eval-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}}
.eval-model-name {{
    font-weight: 600;
    color: var(--text);
    line-height: 1.25;
}}
.eval-model-sub {{
    font-size: 11.5px;
    color: var(--text-3);
    margin-top: 2px;
}}

/* ================= KARTU KPI PERFORMA MODEL ================= */
.perf-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 16px;
}}
@media (max-width: 960px) {{
    .perf-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
.perf-kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    padding: 16px 18px;
    box-shadow: var(--shadow-card);
    animation: cardRise 280ms var(--ease) both;
    transition: transform 220ms var(--ease), border-color 200ms ease, box-shadow 220ms var(--ease);
}}
.perf-kpi:hover {{
    transform: translateY(-3px);
    border-color: var(--border-strong);
    box-shadow: var(--shadow-hover);
}}
.perf-kpi-lbl {{
    font-size: 12px;
    color: var(--text-3);
    margin-bottom: 6px;
}}
.perf-kpi-val {{
    font-size: 27px;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.025em;
    line-height: 1.12;
    font-variant-numeric: tabular-nums;
    animation: numPop 480ms var(--ease) both;
}}
.perf-kpi-sub {{
    font-size: 12px;
    color: var(--text-3);
    margin-top: 6px;
}}

/* ================= CONFUSION MATRIX TILE GRID ================= */
.cm-grid-wrap {{
    margin-top: 8px;
}}
[data-testid="stMarkdownContainer"] table.cm-table,
.cm-table {{
    width: 100% !important;
    border-collapse: separate !important;
    border-spacing: 8px !important;
    table-layout: fixed !important;
    border: none !important;
    margin: 0 !important;
}}
[data-testid="stMarkdownContainer"] table.cm-table th,
[data-testid="stMarkdownContainer"] table.cm-table td,
.cm-table th,
.cm-table td {{
    border: none !important;
}}
[data-testid="stMarkdownContainer"] table.cm-table th,
.cm-table th {{
    font-size: 12px;
    font-weight: 500;
    color: var(--text-3);
    text-align: center !important;
    padding: 0 4px 6px 4px !important;
    background: transparent !important;
}}
[data-testid="stMarkdownContainer"] table.cm-table td.cm-row-lbl,
.cm-row-lbl {{
    font-size: 12.5px;
    font-weight: 500;
    color: var(--text-2);
    text-align: center !important;
    vertical-align: middle !important;
    padding: 0 8px !important;
    width: 78px;
    white-space: nowrap;
    background: transparent !important;
}}
.cm-cell,
.cm-cell-sm {{
    text-align: center;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-weight: 600;
    vertical-align: middle;
    animation: cmPop 400ms var(--ease) both;
    transition: transform 200ms var(--ease), filter 200ms ease;
}}
.cm-cell {{
    border-radius: 9px;
    font-size: 15px;
    height: 62px;
}}
.cm-cell-sm {{
    border-radius: 5px;
    font-size: 11px;
    height: 28px;
}}
.cm-cell:hover,
.cm-cell-sm:hover {{
    transform: scale(1.06);
    filter: brightness(1.12);
}}
.cm-foot {{
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: var(--text-3);
    margin-top: 10px;
    padding: 0 4px;
}}

/* ================= HASIL PREDIKSI & BAR PROBABILITAS ================= */
.res-card {{
    position: relative;
    overflow: hidden;
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--accent-blue);
    border-radius: var(--radius-card);
    padding: 18px 20px;
    box-shadow: var(--shadow-card);
    margin-bottom: 14px;
    animation: cardRise 290ms var(--ease) both;
    transition: border-color 200ms ease, box-shadow 220ms var(--ease);
}}
.res-card:hover {{
    box-shadow: var(--shadow-hover);
}}
.res-eyebrow {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-3);
    margin-bottom: 4px;
}}
.res-label {{
    font-size: 29px;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.025em;
    line-height: 1.12;
    animation: numPop 460ms var(--ease) both;
}}
.res-sub {{
    font-size: 12.5px;
    color: var(--text-3);
    margin-top: 4px;
    margin-bottom: 16px;
}}
.prob-list {{
    display: flex;
    flex-direction: column;
    gap: 10px;
}}
.prob-row {{
    display: grid;
    grid-template-columns: 96px 1fr 48px;
    align-items: center;
    gap: 10px;
    font-size: 13px;
}}
.prob-row-wide {{
    grid-template-columns: 112px 1fr 44px;
}}
.prob-name {{
    color: var(--text-2);
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.prob-val {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--text);
    text-align: right;
}}

/* ================= BERT TOKEN CHIPS ================= */
.tok-box {{
    border-top: 1px solid var(--border-soft);
    margin-top: 14px;
    padding-top: 14px;
    padding-bottom: 10px;
}}
.tok-title {{
    font-size: 12.5px;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 10px;
}}
.tok-wrap {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 10px;
}}
.tok-chip {{
    display: inline-flex;
    align-items: center;
    padding: 4px 8px;
    border-radius: 7px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12px;
    color: var(--text);
    animation: tokPop 320ms var(--ease) both;
    transition: transform 180ms var(--ease), border-color 180ms ease;
}}
.tok-chip:hover {{
    transform: translateY(-2px);
    border-color: var(--accent-blue-border);
}}
.tok-chip-special {{
    background: var(--accent-blue-soft);
    border-color: var(--accent-blue-border);
    color: var(--accent-blue);
    font-weight: 600;
}}
.tok-note {{
    font-size: 11.5px;
    color: var(--text-3);
    line-height: 1.45;
    margin: 0;
}}

/* ================= GAUGE ARC SVG BERANIMASI ================= */
.gauge-wrap {{
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 8px 0 4px 0;
}}
.gauge-svg {{
    width: 100%;
    max-width: 245px;
    height: auto;
    overflow: visible;
}}
.gauge-arc-fill {{
    stroke-dasharray: 277;
    stroke-dashoffset: var(--gauge-offset);
    animation: gaugeArcDraw 950ms var(--ease) both;
}}
.gauge-center {{
    position: absolute;
    bottom: 14px;
    left: 0;
    right: 0;
    text-align: center;
    pointer-events: none;
}}
.gauge-num {{
    font-size: 31px;
    font-weight: 700;
    color: var(--text);
    line-height: 1.08;
    letter-spacing: -0.025em;
    font-variant-numeric: tabular-nums;
}}
.gauge-lbl {{
    font-size: 11.5px;
    color: var(--text-3);
    margin-top: 3px;
}}

/* ================= FLASK BANNER & 5-STEP PREPROCESSING ================= */
.flask-bar {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    padding: 14px 18px;
    box-shadow: var(--shadow-card);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
    margin: 4px 0 14px 0;
    animation: cardRise 270ms var(--ease) both;
    transition: border-color 200ms ease, box-shadow 220ms var(--ease);
}}
.flask-bar:hover {{
    border-color: var(--border-strong);
    box-shadow: var(--shadow-hover);
}}
.flask-bar-t {{
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
}}
.flask-bar-d {{
    font-size: 12.5px;
    color: var(--text-3);
    margin-top: 2px;
}}
.flask-bar-d code {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 1px 6px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11.5px;
    color: var(--text);
}}
.flask-btn {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 8px 16px;
    border-radius: 9px;
    background: var(--btn-dark-bg);
    color: var(--btn-dark-fg) !important;
    text-decoration: none !important;
    font-size: 13px;
    font-weight: 600;
    white-space: nowrap;
    transition: transform 200ms var(--ease), filter 200ms ease;
}}
.flask-btn:hover {{
    transform: translateY(-2px);
    filter: brightness(1.1);
}}

.prep-grid {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    margin-top: 12px;
}}
@media (max-width: 900px) {{
    .prep-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
.prep-step {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 12px;
    animation: cardRise 420ms var(--ease) both;
    transition: transform 220ms var(--ease), border-color 220ms ease;
}}
.prep-step:hover {{
    transform: translateY(-3px);
    border-color: var(--border-strong);
}}
.prep-step-k {{
    font-size: 11px;
    color: var(--text-3);
    margin-bottom: 3px;
}}
.prep-step-v {{
    font-size: 12.5px;
    font-weight: 600;
    color: var(--text);
    line-height: 1.3;
}}

/* ================= TABS, INPUTS, SLIDERS & BUTTONS ================= */
[data-baseweb="tab-list"] {{
    gap: 22px !important;
    border-bottom: 1px solid var(--border) !important;
    margin-bottom: 18px !important;
    background: transparent !important;
}}
[data-baseweb="tab"] {{
    padding: 8px 2px 10px 2px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--text-3) !important;
    background: transparent !important;
    transition: color 180ms ease !important;
}}
[data-baseweb="tab"]:hover {{
    color: var(--text) !important;
}}
[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--text) !important;
    font-weight: 600 !important;
}}
[data-baseweb="tab-highlight"] {{
    background-color: var(--accent-pine) !important;
    height: 2px !important;
}}

[data-testid="stMain"] .stButton > button[kind="primary"],
[data-testid="stMain"] .stButton > button[data-testid="stBaseButton-primary"],
[data-testid="stMain"] .stFormSubmitButton > button,
[data-testid="stMain"] .stDownloadButton > button[kind="primary"],
[data-testid="stMain"] .stDownloadButton > button[data-testid="stBaseButton-primary"] {{
    background: var(--btn-dark-bg) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: var(--btn-dark-fg) !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    min-height: 38px !important;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.22) !important;
    transition: transform 200ms var(--ease), filter 200ms ease !important;
}}
[data-testid="stMain"] .stButton > button[kind="primary"]:hover,
[data-testid="stMain"] .stButton > button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stMain"] .stFormSubmitButton > button:hover,
[data-testid="stMain"] .stDownloadButton > button[kind="primary"]:hover,
[data-testid="stMain"] .stDownloadButton > button[data-testid="stBaseButton-primary"]:hover {{
    background: var(--btn-dark-hover) !important;
    transform: translateY(-1px) !important;
    filter: brightness(1.06);
}}
[data-testid="stMain"] button:active {{
    transform: scale(0.98) !important;
}}

[data-testid="stMain"] .st-key-beranda_dl_wrap button,
[data-testid="stMain"] .st-key-beranda_dl_wrap .stDownloadButton > button {{
    background: linear-gradient(135deg, var(--accent-pine-btn) 0%, #0d9488 100%) !important;
    border: 1px solid var(--accent-pine-border) !important;
    color: #ffffff !important;
    box-shadow: 0 4px 14px rgba(15, 118, 110, 0.26) !important;
}}
[data-testid="stMain"] .st-key-beranda_dl_wrap button:hover,
[data-testid="stMain"] .st-key-beranda_dl_wrap .stDownloadButton > button:hover {{
    background: var(--accent-pine-hover) !important;
}}

[data-testid="stMain"] .stButton > button[kind="secondary"],
[data-testid="stMain"] .stButton > button[data-testid="stBaseButton-secondary"],
[data-testid="stMain"] .stDownloadButton > button[kind="secondary"],
[data-testid="stMain"] .stDownloadButton > button[data-testid="stBaseButton-secondary"] {{
    background-color: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-2) !important;
    border-radius: 9px !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    min-height: 36px !important;
    transition: border-color 200ms ease, color 200ms ease, transform 200ms var(--ease) !important;
}}
[data-testid="stMain"] .stButton > button[kind="secondary"]:hover,
[data-testid="stMain"] .stButton > button[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stMain"] .stDownloadButton > button[kind="secondary"]:hover,
[data-testid="stMain"] .stDownloadButton > button[data-testid="stBaseButton-secondary"]:hover {{
    border-color: var(--border-strong) !important;
    color: var(--text) !important;
    transform: translateY(-1px) !important;
}}

/* Input fields, dropdowns, popover & widget adaptif Gelap/Terang */
[data-testid="stMain"] textarea,
[data-testid="stMain"] input[type="text"],
[data-testid="stMain"] input[type="number"],
[data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-baseweb="input"] > div,
[data-testid="stMain"] [data-baseweb="base-input"] {{
    background-color: var(--input-bg) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    border-radius: 9px !important;
    transition: border-color 200ms ease !important;
}}
[data-testid="stMain"] textarea:focus,
[data-testid="stMain"] input:focus {{
    border-color: var(--accent-pine) !important;
}}
[data-testid="stMain"] [data-baseweb="select"] span,
[data-testid="stMain"] [data-baseweb="select"] svg {{
    color: var(--text) !important;
    fill: var(--text-3) !important;
}}
[data-baseweb="popover"],
[data-baseweb="popover"] ul[role="listbox"],
[data-baseweb="menu"] {{
    background-color: var(--surface-solid) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
}}
[data-baseweb="popover"] li[role="option"] {{
    background-color: var(--surface-solid) !important;
    color: var(--text) !important;
}}
[data-baseweb="popover"] li[role="option"]:hover,
[data-baseweb="popover"] li[aria-selected="true"] {{
    background-color: var(--surface-2) !important;
    color: var(--text) !important;
}}
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {{
    background-color: var(--surface-2) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
}}
[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stWidgetLabel"] p,
[data-testid="stMain"] [data-testid="stRadio"] p,
[data-testid="stMain"] [data-testid="stCheckbox"] p {{
    color: var(--text-2) !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
}}
[data-testid="stMain"] [data-testid="stThumbValue"],
[data-testid="stMain"] [data-testid="stTickBarMin"],
[data-testid="stMain"] [data-testid="stTickBarMax"] {{
    color: var(--text-2) !important;
}}
[data-testid="stMain"] [data-baseweb="slider"] [role="slider"] {{
    background-color: var(--surface-solid) !important;
    border: 2px solid var(--accent-blue) !important;
}}
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {{
    color: var(--text-3) !important;
}}
[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--surface-2) !important;
    border: 1px dashed var(--border-strong) !important;
    border-radius: 10px !important;
    color: var(--text-2) !important;
    transition: border-color 200ms ease, background-color 200ms ease !important;
}}
[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: var(--accent-pine) !important;
}}
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span {{
    color: var(--text-2) !important;
}}
[data-testid="stMain"] pre,
[data-testid="stMain"] [data-testid="stCode"] {{
    background-color: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
}}
[data-testid="stMain"] [data-testid="stCode"] code {{
    color: var(--text) !important;
}}
[data-testid="stForm"] {{
    border: none !important;
    padding: 0 !important;
}}

.empty-box {{
    text-align: center;
    padding: 26px 16px;
    color: var(--text-3);
    font-size: 13px;
}}
.sim-result {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 14px;
    margin-top: 10px;
    border-radius: 9px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-size: 13px;
    color: var(--text);
    animation: cardRise 320ms var(--ease) both;
}}
.profile-shell {{
    container-type: inline-size;
    width: 100%;
    margin-bottom: 18px;
}}
.profile-card {{
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 26px;
    margin-bottom: 0;
    padding: 24px 28px !important;
    background: linear-gradient(135deg, rgba(15, 19, 28, 0.96) 0%, rgba(16, 24, 36, 0.92) 60%, rgba(18, 32, 38, 0.90) 100%) !important;
}}
.profile-card::before {{
    content: "";
    position: absolute;
    top: -60px;
    right: -40px;
    width: 260px;
    height: 260px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(45, 212, 191, 0.14) 0%, rgba(59, 130, 246, 0.06) 45%, transparent 72%);
    pointer-events: none;
}}
.profile-photo-wrap {{
    position: relative;
    z-index: 1;
    flex-shrink: 0;
    width: 126px;
    height: 126px;
    border-radius: 28px;
    padding: 3px;
    background: linear-gradient(145deg, rgba(45, 212, 191, 0.65), rgba(59, 130, 246, 0.45) 55%, rgba(255, 255, 255, 0.14));
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.50), 0 0 28px rgba(45, 212, 191, 0.14);
    transform: rotate(-1.5deg);
    transition: transform 280ms var(--ease), box-shadow 280ms var(--ease);
}}
.profile-card:hover .profile-photo-wrap {{
    transform: rotate(0deg) translateY(-2px);
    box-shadow: 0 18px 36px rgba(0, 0, 0, 0.56), 0 0 34px rgba(45, 212, 191, 0.22);
}}
.profile-photo {{
    width: 100% !important;
    height: 100% !important;
    max-width: none !important;
    object-fit: cover !important;
    object-position: center 16% !important;
    border-radius: 25px !important;
    display: block !important;
    background: var(--surface-2);
}}
.profile-info {{
    position: relative;
    z-index: 1;
    flex: 1 1 auto;
    min-width: 0;
}}
.profile-eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: var(--accent-pine);
    margin-bottom: 6px;
}}
.profile-eyebrow-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent-pine);
    box-shadow: 0 0 10px rgba(45, 212, 191, 0.75);
}}
.profile-head-row {{
    display: flex;
    align-items: baseline;
    gap: 12px;
    flex-wrap: wrap;
}}
.profile-name {{
    font-family: 'Newsreader', Georgia, serif;
    font-size: 30px;
    font-weight: 600;
    color: var(--text);
    letter-spacing: -0.02em;
    line-height: 1.12;
    margin: 0;
}}
.profile-nim-tag {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12px;
    font-weight: 500;
    color: var(--text-3);
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid var(--border);
}}
.profile-bio {{
    font-size: 13.5px;
    color: var(--text-2);
    margin: 8px 0 16px 0;
    line-height: 1.55;
    max-width: 700px;
}}
.profile-pill-row {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}}
.profile-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid var(--border);
    font-size: 12px;
    color: var(--text-2);
    line-height: 1.2;
    transition: border-color 200ms ease, color 200ms ease, transform 200ms var(--ease);
}}
.profile-chip svg {{
    width: 13px;
    height: 13px;
    flex-shrink: 0;
    opacity: 0.8;
}}
.profile-chip-link {{
    background: var(--accent-pine-soft);
    border-color: var(--accent-pine-border);
    color: var(--accent-pine) !important;
    text-decoration: none !important;
    font-weight: 600;
}}
.profile-chip-link:hover {{
    transform: translateY(-2px);
    filter: brightness(1.12);
}}
.profile-stats {{
    position: relative;
    z-index: 1;
    flex-shrink: 0;
    display: grid;
    grid-template-columns: repeat(3, minmax(96px, 1fr));
    gap: 10px;
    padding-left: 24px;
    border-left: 1px solid var(--border);
}}
.profile-stat-box {{
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
    text-align: left;
    transition: transform 200ms var(--ease), border-color 200ms ease;
}}
.profile-stat-box:hover {{
    transform: translateY(-2px);
    border-color: var(--border-strong);
}}
.profile-stat-val {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 20px;
    font-weight: 700;
    color: var(--text);
    line-height: 1.15;
    letter-spacing: -0.02em;
}}
.profile-stat-val span {{
    color: var(--accent-pine);
    font-size: 13px;
    font-weight: 600;
}}
.profile-stat-lbl {{
    font-size: 11px;
    font-weight: 600;
    color: var(--text-2);
    margin-top: 5px;
    line-height: 1.25;
}}
.profile-stat-sub {{
    font-size: 10.5px;
    color: var(--text-3);
    margin-top: 2px;
    line-height: 1.25;
}}
@container (max-width: 980px) {{
    .profile-card {{
        flex-wrap: wrap;
        gap: 20px 24px;
        padding: 22px 24px !important;
    }}
    .profile-info {{
        flex: 1 1 320px;
    }}
    .profile-stats {{
        width: 100%;
        flex-basis: 100%;
        padding-left: 0;
        padding-top: 16px;
        border-left: none;
        border-top: 1px solid var(--border);
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
}}
@container (max-width: 620px) {{
    .profile-card {{
        flex-direction: column;
        align-items: flex-start;
        gap: 16px;
        padding: 20px !important;
    }}
    .profile-photo-wrap {{
        width: 104px;
        height: 104px;
        border-radius: 22px;
        transform: none;
    }}
    .profile-photo {{
        border-radius: 19px !important;
    }}
    .profile-stats {{
        grid-template-columns: 1fr;
    }}
}}
.tech-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 16px;
}}
@media (max-width: 960px) {{
    .tech-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
.tech-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    padding: 14px 16px;
    box-shadow: var(--shadow-card);
    animation: cardRise 280ms var(--ease) both;
    transition: transform 200ms var(--ease), border-color 200ms ease, box-shadow 220ms var(--ease);
}}
.tech-card:hover {{
    transform: translateY(-3px);
    border-color: var(--border-strong);
    box-shadow: var(--shadow-hover);
}}
.tech-name {{
    font-size: 13.5px;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 4px;
}}
.tech-desc {{
    font-size: 12px;
    color: var(--text-3);
    line-height: 1.45;
    margin: 0;
}}

/* Tab bar kustom lazy-render (spesifisitas tinggi agar tampil garis bawah minimalis seperti video, bukan tombol kotak) */
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] {{
    border-bottom: 1px solid var(--border) !important;
    margin: 2px 0 18px 0 !important;
    padding: 0 !important;
}}
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] [data-testid="stHorizontalBlock"] {{
    gap: 8px !important;
    align-items: flex-end !important;
}}
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button,
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button[kind="secondary"],
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button[data-testid="stBaseButton-secondary"] {{
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    padding: 6px 4px 10px 4px !important;
    min-height: 34px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--text-3) !important;
    transition: color 200ms ease, border-color 220ms ease !important;
}}
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button:hover,
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button[kind="secondary"]:hover,
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button[data-testid="stBaseButton-secondary"]:hover {{
    color: var(--text) !important;
    background: transparent !important;
    border-color: transparent !important;
    border-bottom-color: var(--border-strong) !important;
    transform: none !important;
    filter: none !important;
}}
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button[kind="primary"],
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button[data-testid="stBaseButton-primary"] {{
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid var(--accent-pine) !important;
    border-radius: 0 !important;
    color: var(--text) !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}}
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button[kind="primary"]:hover,
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button[data-testid="stBaseButton-primary"]:hover {{
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid var(--accent-pine) !important;
    transform: none !important;
    filter: none !important;
}}
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button[kind="primary"] p,
[data-testid="stMain"] [class*="st-key-lazy_tabs_"] .stButton > button[data-testid="stBaseButton-primary"] p {{
    color: var(--text) !important;
    font-weight: 600 !important;
}}

/* Komponen tambahan Klasifikasi Citra sesuai video: info ukuran foto, kotak 3-kolom simulasi & 3-langkah proses */
.img-meta-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 12px;
    color: var(--text-3);
    margin: 6px 2px 10px 2px;
}}
.sim-grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin: 4px 0 12px 0;
}}
.sim-box {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
}}
.sim-box-win {{
    background: var(--accent-pine-soft);
    border-color: var(--accent-pine-border);
}}
.sim-box-lose {{
    background: var(--accent-crimson-soft);
    border-color: rgba(244, 63, 94, 0.32);
}}
.sim-box-k {{
    font-size: 11px;
    color: var(--text-3);
    margin-bottom: 3px;
}}
.sim-box-v {{
    font-size: 15px;
    font-weight: 700;
    color: var(--text);
}}
.sim-box-win .sim-box-v {{ color: var(--accent-pine); }}
.sim-box-lose .sim-box-v {{ color: var(--accent-crimson); }}
.prep-grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin-top: 10px;
}}
@media (max-width: 720px) {{
    .sim-grid-3, .prep-grid-3 {{ grid-template-columns: 1fr; }}
}}

/* Samakan tinggi 3 kartu hasil di halaman Prediksi Pendapatan secara presisi */
.st-key-tab_row_res [data-testid="stHorizontalBlock"] {{
    align-items: stretch !important;
}}
.st-key-tab_row_res [data-testid="stColumn"] {{
    display: flex !important;
    flex-direction: column !important;
}}
.st-key-tab_row_res [data-testid="stColumn"] > div,
.st-key-tab_row_res [data-testid="stColumn"] [data-testid="stVerticalBlock"],
.st-key-tab_row_res [data-testid="stColumn"] [data-testid="stElementContainer"],
.st-key-tab_row_res [data-testid="stColumn"] [data-testid="stMarkdown"],
.st-key-tab_row_res [data-testid="stColumn"] [data-testid="stMarkdownContainer"] {{
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
    height: 100% !important;
}}
.st-key-tab_row_res .tab-eq-card {{
    flex: 1 1 auto !important;
    height: 100% !important;
    min-height: 326px !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
    margin-bottom: 0 !important;
    box-sizing: border-box !important;
}}
.st-key-tab_row_res .tab-eq-body {{
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
    justify-content: center;
}}
.st-key-tab_row_res .res-card.tab-eq-card .prob-list {{
    margin-top: auto;
    padding-top: 10px;
}}
.st-key-tab_row_res .ed-card.tab-eq-card .prob-list {{
    margin-top: auto;
    padding-top: 4px;
}}
.st-key-tab_submit_wrap {{
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    width: 100% !important;
    margin: 2px 0 18px 0 !important;
}}
.st-key-tab_row_res {{
    margin-top: 10px !important;
}}
/* ================= BERANDA: SOROTAN ANALISIS EVALUASI & AKTIVITAS SESI ================= */
.b-insight-section {{
    margin: 8px 0 22px 0;
}}
.b-insight-head {{
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 12px;
    margin: 0 2px 14px 2px;
    flex-wrap: wrap;
}}
.b-insight-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
    align-items: stretch;
}}
@media (max-width: 1020px) {{
    .b-insight-grid {{ grid-template-columns: 1fr; }}
}}
.b-insight-card {{
    position: relative;
    overflow: hidden;
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--accent-pine);
    border-radius: var(--radius-card);
    padding: 20px 22px 22px 22px;
    box-shadow: var(--shadow-card);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 14px;
    min-width: 0;
    animation: cardRise 320ms var(--ease) both;
    transition: translate 220ms var(--ease), transform 220ms var(--ease), border-color 220ms ease, box-shadow 240ms var(--ease);
}}
.b-insight-card::before {{
    content: "";
    position: absolute;
    top: -42px;
    right: -42px;
    width: 150px;
    height: 150px;
    border-radius: 50%;
    background: radial-gradient(circle, var(--ins-glow, rgba(45, 212, 191, 0.14)) 0%, transparent 70%);
    pointer-events: none;
    transition: transform 320ms var(--ease), opacity 260ms ease;
}}
.b-insight-card:hover {{
    translate: 0 -4px;
    border-color: var(--border-strong);
    box-shadow: var(--shadow-hover);
}}
.b-insight-card:hover::before {{
    transform: scale(1.18);
}}
.b-ins-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}}
.b-ins-eyebrow {{
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-3);
}}
.b-ins-badge {{
    font-size: 11px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 999px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--text-2);
    white-space: nowrap;
}}
.b-ins-val-row {{
    display: flex;
    align-items: baseline;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 6px;
}}
.b-ins-num {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 32px;
    font-weight: 700;
    color: var(--text);
    line-height: 1.08;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
}}
.b-ins-unit {{
    font-size: 16px;
    font-weight: 500;
    color: var(--text-3);
    margin-left: 2px;
}}
.b-ins-model {{
    font-size: 14.5px;
    font-weight: 600;
    color: var(--text);
    margin-top: 6px;
    line-height: 1.3;
}}
.b-ins-bar-wrap {{
    display: flex;
    flex-direction: column;
    gap: 6px;
}}
.b-ins-bar-meta {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11.5px;
    color: var(--text-3);
}}
.b-ins-bar-meta strong {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    color: var(--text-2);
    font-weight: 600;
}}
.b-ins-note {{
    font-size: 12.5px;
    color: var(--text-2);
    line-height: 1.5;
    margin: 0;
    padding-top: 10px;
    border-top: 1px solid var(--border-soft);
}}
.b-session-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    align-items: stretch;
    margin: 6px 0 20px 0;
}}
@media (max-width: 820px) {{
    .b-session-grid {{ grid-template-columns: 1fr; }}
}}
.b-session-tile {{
    position: relative;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 8px;
    min-width: 0;
    transition: translate 200ms var(--ease), transform 200ms var(--ease), border-color 200ms ease, background-color 200ms ease;
}}
.b-session-tile:hover {{
    translate: 0 -2px;
    border-color: var(--border-strong);
}}
.b-ses-lbl {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-3);
}}
@keyframes livePulse {{
    0%, 100% {{ transform: scale(1); opacity: 1; }}
    50%      {{ transform: scale(1.35); opacity: 0.55; }}
}}
.b-ses-live {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 10.5px;
    font-weight: 600;
    text-transform: none;
    letter-spacing: 0;
    color: var(--accent-pine);
}}
.b-ses-live-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent-pine);
    animation: livePulse 1.8s ease-in-out infinite;
}}
.b-ses-val {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 23px;
    font-weight: 700;
    color: var(--text);
    line-height: 1.15;
    letter-spacing: -0.02em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.b-ses-val-text {{
    font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
    font-size: 17px;
    font-weight: 600;
    letter-spacing: -0.015em;
}}
.b-ses-sub {{
    font-size: 12px;
    color: var(--text-3);
    line-height: 1.4;
}}
.st-key-card_beranda_eval_chart,
.st-key-card_beranda_eval_table,
.st-key-card_beranda_riwayat {{
    margin-bottom: 18px !important;
}}
.st-key-tab_submit_wrap > [data-testid="stVerticalBlock"],
.st-key-tab_submit_wrap [data-testid="stElementContainer"],
.st-key-tab_submit_wrap [data-testid="stFormSubmitButton"] {{
    display: flex !important;
    justify-content: center !important;
    width: 100% !important;
}}
.st-key-tab_submit_wrap .stFormSubmitButton > button {{
    width: 260px !important;
    max-width: 100% !important;
    margin: 0 auto !important;
    min-height: 42px !important;
    padding: 0 24px !important;
    font-size: 13.5px !important;
}}
.res-insight-box {{
    margin: 12px 0 8px 0;
    padding: 10px 12px;
    border-radius: 10px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
}}
.res-insight-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
}}
.res-tier-pill {{
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.01em;
    border: 1px solid var(--border);
}}
.res-tier-high {{
    background: rgba(34, 197, 94, 0.14);
    border-color: rgba(34, 197, 94, 0.35);
    color: #4ade80;
}}
.res-tier-mid {{
    background: rgba(59, 130, 246, 0.14);
    border-color: rgba(59, 130, 246, 0.35);
    color: #60a5fa;
}}
.res-tier-low {{
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(245, 158, 11, 0.35);
    color: #fbbf24;
}}
.res-margin-txt {{
    font-size: 11.5px;
    color: var(--text-2);
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
}}
.res-prof-lbl {{
    font-size: 10.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-3);
}}
.res-prof-chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
}}
.res-prof-chip {{
    font-size: 11.5px;
    color: var(--text-2);
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px 7px;
    line-height: 1.4;
}}
@media (max-width: 900px) {{
    .st-key-tab_row_res .tab-eq-card {{
        min-height: 0 !important;
        height: auto !important;
    }}
}}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }}
}}
"""

    # Animasi scroll 3D dua arah (scroll ke bawah & scroll ke atas) untuk seluruh fitur
    scroll_reveal_css = """
@keyframes scroll3DCard {
    0% {
        opacity: 0.12;
        transform: perspective(1000px) translate3d(0, 48px, -85px) rotateX(16deg) scale(0.93);
    }
    14% {
        opacity: 1;
        transform: perspective(1000px) translate3d(0, 0, 0) rotateX(0deg) scale(1);
    }
    86% {
        opacity: 1;
        transform: perspective(1000px) translate3d(0, 0, 0) rotateX(0deg) scale(1);
    }
    100% {
        opacity: 0.12;
        transform: perspective(1000px) translate3d(0, -44px, -80px) rotateX(-16deg) scale(0.93);
    }
}
@keyframes scroll3DRow {
    0% {
        opacity: 0.14;
        transform: perspective(1200px) translate3d(0, 40px, -65px) rotateX(12deg) scale(0.95);
    }
    14% {
        opacity: 1;
        transform: perspective(1200px) translate3d(0, 0, 0) rotateX(0deg) scale(1);
    }
    86% {
        opacity: 1;
        transform: perspective(1200px) translate3d(0, 0, 0) rotateX(0deg) scale(1);
    }
    100% {
        opacity: 0.14;
        transform: perspective(1200px) translate3d(0, -38px, -60px) rotateX(-12deg) scale(0.95);
    }
}
@supports (animation-timeline: view()) {
    /* Baris & grid multi-kolom (Beranda, Tabular, Angka, Performa Model, Tentang) */
    .b-kpi-grid,
    .b-insight-section,
    .perf-kpi-grid,
    .tech-grid,
    .st-key-beranda_row2,
    .st-key-tab_row_form,
    .st-key-tab_row_res,
    .st-key-digit_row_main {
        animation-name: scroll3DRow !important;
        animation-duration: auto !important;
        animation-delay: 0s !important;
        animation-timing-function: linear !important;
        animation-fill-mode: both !important;
        animation-timeline: view(block) !important;
        animation-range: entry 0% exit 100% !important;
        transform-origin: center center !important;
        backface-visibility: hidden;
        will-change: transform, opacity;
    }

    /* Kartu & panel di setiap halaman fitur */
    .st-key-card_beranda_eval_chart,
    .st-key-card_beranda_eval_table,
    .st-key-card_beranda_riwayat,
    .st-key-card_citra_input,
    .st-key-card_citra_sim,
    .st-key-card_citra_empty,
    .st-key-card_teks_input,
    .st-key-card_teks_empty,
    .st-key-card_teks_quick_csv,
    .st-key-card_teks_csv_up,
    .st-key-card_teks_csv_pie,
    .st-key-card_teks_csv_tbl,
    .st-key-card_tab_csv_up,
    .st-key-card_tab_csv_hist,
    .st-key-card_tab_csv_tbl,
    .st-key-card_digit_up,
    [class*="st-key-card_perf_"],
    .st-key-card_about_models,
    .st-key-card_about_tree,
    .flask-bar,
    .prep-scroll-card,
    [data-testid="stMain"] .res-card:not(.tab-eq-card),
    [data-testid="stMain"] .ed-card:not(.tab-eq-card) {
        animation-name: scroll3DCard !important;
        animation-duration: auto !important;
        animation-delay: 0s !important;
        animation-timing-function: linear !important;
        animation-fill-mode: both !important;
        animation-timeline: view(block) !important;
        animation-range: entry 0% exit 100% !important;
        transform-origin: center center !important;
        backface-visibility: hidden;
        will-change: transform, opacity;
    }

    /* Cegah rotasi 3D ganda untuk kartu yang berada di dalam baris 3D */
    .st-key-digit_row_main .res-card,
    .st-key-digit_row_main .ed-card,
    .st-key-beranda_row2 [class*="st-key-card_"],
    .st-key-tab_row_form [class*="st-key-card_"],
    .st-key-digit_row_main [class*="st-key-card_"] {
        animation-timeline: auto !important;
    }
}
@media (prefers-reduced-motion: reduce) {
    .b-kpi-grid, .b-insight-section, .perf-kpi-grid, .tech-grid,
    .st-key-beranda_row2, .st-key-tab_row_form, .st-key-tab_row_res, .st-key-digit_row_main,
    [class*="st-key-card_"], .flask-bar, .prep-scroll-card, .res-card, .ed-card {
        animation-timeline: auto !important;
        animation-name: none !important;
        transform: none !important;
        opacity: 1 !important;
    }
}
"""
    return f"{base_css}\n{page_assembly_css}\n{scroll_reveal_css}\n</style>"


def inject_css(t: dict, is_dark: bool, is_beranda: bool = False, page_idx: int = 0):
    st.markdown(_build_cached_full_css(is_dark), unsafe_allow_html=True)
    if is_dark:
        st.markdown(
            '<div class="bg-ambient-stage" aria-hidden="true">'
            '  <div class="bg-grid-drift"></div>'
            '  <div class="bg-orb bg-orb-1"></div>'
            '  <div class="bg-orb bg-orb-2"></div>'
            '  <div class="bg-orb bg-orb-3"></div>'
            '  <div class="bg-orb bg-orb-4"></div>'
            '  <div class="bg-ring bg-ring-1"></div>'
            '  <div class="bg-ring bg-ring-2"></div>'
            '  <div class="bg-beam"></div>'
            '  <div class="bg-beam bg-beam-2"></div>'
            '  <span class="bg-pt bg-pt-1"></span>'
            '  <span class="bg-pt bg-pt-2"></span>'
            '  <span class="bg-pt bg-pt-3"></span>'
            '  <span class="bg-pt bg-pt-4"></span>'
            '  <span class="bg-pt bg-pt-5"></span>'
            '  <span class="bg-pt bg-pt-6"></span>'
            '  <span class="bg-pt bg-pt-7"></span>'
            '  <span class="bg-pt bg-pt-8"></span>'
            '  <span class="bg-pt bg-pt-9"></span>'
            '  <span class="bg-pt bg-pt-10"></span>'
            '  <span class="bg-pt bg-pt-11"></span>'
            '  <span class="bg-pt bg-pt-12"></span>'
            '  <span class="bg-pt bg-pt-13"></span>'
            '  <span class="bg-pt bg-pt-14"></span>'
            '</div>',
            unsafe_allow_html=True,
        )


# ============================================================
# MEMUAT MODEL DENGAN MANAJEMEN MEMORI AMAN (TANPA MENGUBAH LOGIKA PREDIKSI)
# ============================================================
@st.cache_resource(show_spinner=False)
def _get_model_registry() -> dict:
    return {
        "models": {},
        "lock": threading.Lock(),
    }


def _release_backend_memory(evicted_keys: list[str]) -> None:
    """Bebaskan sesi Keras/TF-Keras & memori Python saat model besar dilepas dari cache."""
    if any(k in ("citra", "digit") for k in evicted_keys) and "keras" in sys.modules:
        try:
            sys.modules["keras"].backend.clear_session()
        except Exception:
            pass
    if "teks" in evicted_keys and "tf_keras" in sys.modules:
        try:
            sys.modules["tf_keras"].backend.clear_session()
        except Exception:
            pass
    gc.collect()


def _load_cached_model(name: str, loader_fn):
    reg = _get_model_registry()
    if name in reg["models"]:
        return reg["models"][name]
    with reg["lock"]:
        if name in reg["models"]:
            return reg["models"][name]

        # BERT (~440 MB) membutuhkan ruang RAM besar: lepas model lain dulu sebelum memuat BERT,
        # dan lepas BERT saat pindah ke model lain agar RAM/pagefile Windows tidak penuh.
        evict_targets = (
            [k for k in list(reg["models"].keys()) if k != "teks"]
            if name == "teks"
            else (["teks"] if "teks" in reg["models"] else [])
        )
        if evict_targets:
            for k in evict_targets:
                reg["models"].pop(k, None)
            _release_backend_memory(evict_targets)
        elif name == "teks":
            gc.collect()

        try:
            reg["models"][name] = loader_fn()
        except MemoryError:
            # Coba bersihkan seluruh cache model lalu muat ulang sekali
            all_keys = list(reg["models"].keys())
            reg["models"].clear()
            _release_backend_memory(all_keys)
            reg["models"][name] = loader_fn()
        return reg["models"][name]


def _is_model_warm(name: str) -> bool:
    return name in _get_model_registry()["models"]


def get_image_model():
    return _load_cached_model("citra", P.load_image_model)


DEFAULT_BERT_MODEL_URL = "https://github.com/paulusleo/DEMO_MODUL-6/releases/download/v1.0/tf_model.h5"


def _get_bert_download_url() -> str:
    try:
        sec_url = st.secrets.get("BERT_MODEL_URL", "")
        if sec_url:
            return str(sec_url).strip()
    except Exception:
        pass
    return os.environ.get("BERT_MODEL_URL", DEFAULT_BERT_MODEL_URL).strip()


def ensure_bert_model_downloaded() -> tuple[bool, str]:
    """Unduh models/teks/tf_model.h5 secara streaming (hemat RAM) saat berjalan di cloud jika belum tersedia lokal."""
    target = P.MODEL_FILES["teks"]
    if target.exists() and target.stat().st_size > 10_000_000:
        return True, ""
    url = _get_bert_download_url()
    if not url:
        return False, "URL unduhan model BERT belum diatur."
    import urllib.request
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".h5.part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        if tmp_path.stat().st_size < 10_000_000:
            tmp_path.unlink(missing_ok=True)
            return False, "File yang diunduh terlalu kecil (pastikan Release v1.0 sudah berisi tf_model.h5)."
        tmp_path.replace(target)
        get_ready_map.clear()
        return True, ""
    except Exception as err:
        tmp_path.unlink(missing_ok=True)
        return False, str(err)


def get_text_model():
    if not P.model_ready("teks"):
        ok, err_msg = ensure_bert_model_downloaded()
        if not ok:
            raise FileNotFoundError(err_msg)
    return _load_cached_model("teks", P.load_text_model)


def get_tabular_model():
    return _load_cached_model("tabular", P.load_tabular_model)


def get_digit_model():
    return _load_cached_model("digit", P.load_digit_model)


@st.cache_data(ttl=600, show_spinner=False)
def get_ready_map() -> dict[str, bool]:
    return {k: P.model_ready(k) for k in ("citra", "teks", "tabular", "digit")}


@st.cache_data(show_spinner=False)
def get_info(name: str) -> dict:
    return P.load_info(name)


@st.cache_data(show_spinner=False)
def read_sample_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def _load_profile_photo_b64() -> str:
    photo_path = Path(__file__).resolve().parent / "assets" / "profile_paulus.jpg"
    if not photo_path.exists():
        return ""
    return base64.b64encode(photo_path.read_bytes()).decode("ascii")


@st.cache_data(show_spinner=False)
def get_sample_citra_names() -> list[str]:
    folder = P.MODEL_DIR / "citra" / "contoh"
    return [p.name for p in sorted(folder.glob("*.png"))] if folder.exists() else []


@st.cache_data(show_spinner=False)
def make_sample_digit_image(digit: int) -> Image.Image:
    """Buat contoh citra angka tulisan tangan (tinta gelap di atas kertas putih) untuk uji model CNN (Windows & Linux)."""
    font = None
    for font_path in (
        "C:/Windows/Fonts/segoesc.ttf",
        "C:/Windows/Fonts/segoepr.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ):
        if Path(font_path).exists():
            try:
                font = ImageFont.truetype(font_path, 170)
                break
            except Exception:
                pass
    if font is None:
        try:
            font = ImageFont.load_default(size=170)
        except TypeError:
            font = ImageFont.load_default()
    img = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(img)
    txt = str(int(digit))
    bb = draw.textbbox((0, 0), txt, font=font)
    x = (256 - (bb[2] - bb[0])) / 2 - bb[0]
    y = (256 - (bb[3] - bb[1])) / 2 - bb[1]
    draw.text((x, y), txt, fill="black", font=font)
    return img


def _style_plotly_with_tokens(fig, tok: dict, height: int = 260, margin: dict | None = None, **kwargs):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, Inter, system-ui, -apple-system, sans-serif", color=tok["plot_font"], size=11.5),
        height=height,
        margin=margin or dict(l=8, r=10, t=10, b=8),
        hoverlabel=dict(bgcolor=tok["hover_bg"], bordercolor=tok["border"], font=dict(color=tok["text"], size=12)),
        transition=dict(duration=420, easing="cubic-in-out"),
        **kwargs,
    )
    fig.update_xaxes(gridcolor=tok["grid_color"], showline=False, zeroline=False, tickfont=dict(color=tok["plot_font"], size=11))
    fig.update_yaxes(gridcolor=tok["grid_color"], showline=False, zeroline=False, tickfont=dict(color=tok["plot_font"], size=11))
    return fig


def style_plotly(fig, height: int = 260, margin: dict | None = None, **kwargs):
    return _style_plotly_with_tokens(fig, T, height=height, margin=margin, **kwargs)


def _val_acc_series(info_dict: dict) -> list[float]:
    h = info_dict.get("history") or {}
    raw = h.get("val_accuracy") or h.get("valid_accuracy") or []
    return [float(v) * 100.0 if float(v) <= 1.5 else float(v) for v in raw]


@st.cache_data(show_spinner=False)
def build_beranda_epoch_fig(is_dark: bool):
    """Bangun dan cache grafik validasi per epoch Beranda agar perpindahan halaman instan."""
    tok = get_theme_tokens(is_dark)
    specs = [
        ("citra", "Klasifikasi Citra", "#2dd4bf" if is_dark else "#1d5b4f"),
        ("teks", "Analisis Sentimen", "#fb923c" if is_dark else "#b85d38"),
        ("tabular", "Prediksi Pendapatan", "#60a5fa" if is_dark else "#3d6386"),
        ("digit", "Angka (ekstra)", "#f472b6" if is_dark else "#8e4a6d"),
    ]
    fig = go.Figure()
    all_y = []
    for key, title, line_color in specs:
        vals = _val_acc_series(get_info(key))
        if not vals:
            continue
        all_y.extend(vals)
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(vals) + 1)),
                y=vals,
                name=title,
                mode="lines",
                line=dict(color=line_color, width=2.2),
                hovertemplate="%{fullData.name}<br>Epoch %{x}: %{y:.2f}%<extra></extra>",
            )
        )
    if not all_y:
        return None
    y_min = max(0.0, min(80.0, float(min(all_y)) - 2.0))
    _style_plotly_with_tokens(
        fig,
        tok,
        height=292,
        margin=dict(l=8, r=10, t=6, b=34),
        legend=dict(
            orientation="h",
            y=-0.20,
            x=0.0,
            xanchor="left",
            font=dict(size=11, color=tok["text_2"]),
            tracegroupgap=4,
            itemwidth=30,
        ),
    )
    fig.update_xaxes(showgrid=False, dtick=5, rangemode="tozero")
    fig.update_yaxes(range=[y_min, 101.5], tickvals=[80, 85, 90, 95, 100] if y_min >= 79 else None)
    return fig


@st.cache_data(show_spinner=False)
def get_eval_records(is_dark: bool) -> list[dict]:
    """Kumpulkan ringkasan metrik evaluasi data test dari info_*.json untuk 4 model."""
    specs = [
        ("citra", "Klasifikasi Citra", "MobileNetV2", "Rock-Paper-Scissors", "#2dd4bf" if is_dark else "#1d5b4f"),
        ("teks", "Analisis Sentimen", "BERT", "Ulasan Produk (EN)", "#fb923c" if is_dark else "#b85d38"),
        ("tabular", "Prediksi Pendapatan", "TabNet", "Adult Income", "#60a5fa" if is_dark else "#3d6386"),
        ("digit", "Angka (ekstra)", "CNN · MNIST", "MNIST 28 × 28", "#f472b6" if is_dark else "#8e4a6d"),
    ]
    records = []
    for key, title, algo, dataset, color in specs:
        info = get_info(key)
        acc_val = info.get("test_accuracy")
        if acc_val is None:
            continue
        rep_macro = (info.get("report") or {}).get("macro avg") or {}
        records.append({
            "key": key,
            "Model": title,
            "Algoritma": algo,
            "Dataset": dataset,
            "Color": color,
            "Epoch": len(_val_acc_series(info)),
            "Akurasi": float(acc_val) * 100.0,
            "Precision": float(rep_macro.get("precision", 0.0)) * 100.0,
            "Recall": float(rep_macro.get("recall", 0.0)) * 100.0,
            "F1-Score": float(rep_macro.get("f1-score", 0.0)) * 100.0,
            "Data Uji": int(round(float(rep_macro.get("support", 0)))),
        })
    return records


@st.cache_data(show_spinner=False)
def build_beranda_eval_bar_fig(is_dark: bool):
    """Bangun dan cache grafik batang perbandingan hasil evaluasi 4 model."""
    records = get_eval_records(is_dark)
    if not records:
        return None
    tok = get_theme_tokens(is_dark)
    model_names = [r["Model"] for r in records]
    metric_specs = [
        ("Akurasi", "Akurasi Test", "#2dd4bf"),
        ("Precision", "Precision (Macro)", "#60a5fa"),
        ("Recall", "Recall (Macro)", "#a78bfa"),
        ("F1-Score", "F1-Score (Macro)", "#fb923c"),
    ]
    fig = go.Figure()
    for col_key, label_name, bar_color in metric_specs:
        vals_pct = [r[col_key] for r in records]
        fig.add_trace(
            go.Bar(
                name=label_name,
                x=model_names,
                y=vals_pct,
                marker=dict(color=bar_color, cornerradius=6),
                text=[f"{v:.1f}%" for v in vals_pct],
                textposition="outside",
                textfont=dict(size=11, color=tok["text_2"]),
                hovertemplate="%{x}<br>" + label_name + ": <b>%{y:.2f}%</b><extra></extra>",
            )
        )
    _style_plotly_with_tokens(
        fig,
        tok,
        height=330,
        margin=dict(l=10, r=12, t=22, b=36),
        barmode="group",
        bargap=0.24,
        bargroupgap=0.08,
        legend=dict(orientation="h", y=-0.18, x=0.0, xanchor="left", font=dict(size=11.5, color=tok["text_2"])),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(range=[0, 112], dtick=20, ticksuffix="%")
    return fig


@st.cache_data(show_spinner=False)
def build_perf_curve_figs(model_key: str, is_dark: bool):
    """Bangun dan cache sepasang grafik Akurasi & Loss per epoch untuk tab Performa Model."""
    tok = get_theme_tokens(is_dark)
    info = get_info(model_key)
    h = info.get("history") or {}
    if not h:
        return None, None
    if "accuracy" in h:
        acc_k, vacc_k, loss_k, vloss_k = "accuracy", "val_accuracy", "loss", "val_loss"
    else:
        acc_k, vacc_k, loss_k, vloss_k = "train_accuracy", "valid_accuracy", "train_logloss", "valid_logloss"

    ep_x = list(range(1, len(h.get(acc_k, [])) + 1))
    train_col = "#60a5fa" if is_dark else "#2563eb"
    val_col = "#2dd4bf" if is_dark else "#1d8f72"

    fig_a = go.Figure()
    if acc_k in h:
        fig_a.add_trace(go.Scatter(
            x=ep_x, y=h[acc_k], name="Train", mode="lines",
            line=dict(color=train_col, width=2.2),
            hovertemplate="Epoch %{x}<br>Train: %{y:.3f}<extra></extra>",
        ))
    if vacc_k in h:
        fig_a.add_trace(go.Scatter(
            x=ep_x, y=h[vacc_k], name="Validation", mode="lines",
            line=dict(color=val_col, width=2.2, dash="dot"),
            hovertemplate="Epoch %{x}<br>Validation: %{y:.3f}<extra></extra>",
        ))
    _style_plotly_with_tokens(fig_a, tok, height=235, margin=dict(l=6, r=10, t=6, b=10), showlegend=False)
    fig_a.update_xaxes(showgrid=False, dtick=1 if len(ep_x) <= 12 else 5)
    fig_a.update_yaxes(tickformat=".2f")

    fig_l = go.Figure()
    if loss_k in h:
        fig_l.add_trace(go.Scatter(
            x=ep_x, y=h[loss_k], name="Train", mode="lines",
            line=dict(color=train_col, width=2.2),
            hovertemplate="Epoch %{x}<br>Train: %{y:.3f}<extra></extra>",
        ))
    if vloss_k in h:
        fig_l.add_trace(go.Scatter(
            x=ep_x, y=h[vloss_k], name="Validation", mode="lines",
            line=dict(color=val_col, width=2.2, dash="dot"),
            hovertemplate="Epoch %{x}<br>Validation: %{y:.3f}<extra></extra>",
        ))
    _style_plotly_with_tokens(fig_l, tok, height=235, margin=dict(l=6, r=10, t=6, b=10), showlegend=False)
    fig_l.update_xaxes(showgrid=False, dtick=1 if len(ep_x) <= 12 else 5)
    fig_l.update_yaxes(tickformat=".2f", rangemode="tozero")
    return fig_a, fig_l


# ============================================================
# KOMPONEN HELPER UI
# ============================================================
def render_tab_bar(tabs: list[str], state_key: str) -> str:
    """Tab bar horizontal dengan lazy execution: hanya merender tab aktif agar pindah fitur langsung instan."""
    if state_key not in st.session_state or st.session_state[state_key] not in tabs:
        st.session_state[state_key] = tabs[0]
    active = st.session_state[state_key]

    def _set_tab(val: str):
        st.session_state[state_key] = val

    with st.container(key=f"lazy_tabs_{state_key}"):
        widths = [max(len(t) * 0.095, 0.95) for t in tabs] + [max(3.6, 5.8 - len(tabs))]
        cols = st.columns(widths, gap="small")
        for idx, lbl in enumerate(tabs):
            with cols[idx]:
                st.button(
                    lbl,
                    key=f"ltab_{state_key}_{idx}",
                    type="primary" if active == lbl else "secondary",
                    width="stretch",
                    on_click=_set_tab,
                    args=(lbl,),
                )
    return active


def page_header(crumb: str, title: str, subtitle: str, pills: list[tuple[str, str]] | None = None):
    pills_html = ""
    if pills:
        items = "".join(
            f'<span class="pg-pill">{html.escape(k)} <strong>{html.escape(v)}</strong></span>'
            for k, v in pills
        )
        pills_html = f'<div class="pg-pills">{items}</div>'
    st.markdown(
        f'<div class="pg-head-wrap">'
        f'  <div class="pg-head-left">'
        f'    <div class="pg-crumb">{html.escape(crumb)}</div>'
        f'    <div class="pg-title">{html.escape(title)}</div>'
        f'    <p class="pg-sub">{html.escape(subtitle)}</p>'
        f'  </div>'
        f'  {pills_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_card(title: str, subtitle: str = "", right_html: str = ""):
    sub_html = f'<p class="sec-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="sec-head">'
        f'  <div><div class="sec-title">{html.escape(title)}</div>{sub_html}</div>'
        f'  {right_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def add_history(model, masukan, hasil, keyakinan):
    st.session_state.setdefault("riwayat", []).append({
        "waktu": datetime.now().strftime("%H:%M:%S"),
        "model": model,
        "input": masukan,
        "hasil": hasil,
        "keyakinan": f"{keyakinan:.1%}",
    })


def model_missing(name, folder_desc=""):
    st.warning(
        f"**File model belum tersedia.** Ekstrak `{P.EXPORT_ZIP[name]}` (hasil ekspor dari Colab) "
        f"ke folder `models/{name}/` hingga tersedia file `{P.MODEL_FILES[name].name}`. {folder_desc}"
    )


def cnt_1d_html(val: float, delay_ms: int = 0) -> str:
    """Angka desimal 1 digit yang menghitung naik mulus dari 0.0 (pure CSS @property)."""
    scaled = int(round(max(0.0, float(val)) * 10))
    ti, td1 = divmod(scaled, 10)
    return f'<span class="cnt-1d" style="--ti:{ti};--td1:{td1};animation-delay:{delay_ms}ms;" aria-label="{val:.1f}"></span>'


def cnt_3d_html(val: float, delay_ms: int = 0) -> str:
    """Angka desimal 3 digit (mis. 0.935) atau ribuan (mis. 3.843) yang menghitung naik mulus."""
    scaled = int(round(max(0.0, float(val)) * 1000))
    ti, rem = divmod(scaled, 1000)
    td1, td2 = divmod(rem, 100)
    return f'<span class="cnt-3d" style="--ti:{ti};--td1:{td1};--td2:{td2};animation-delay:{delay_ms}ms;" aria-label="{val:.3f}"></span>'


def cnt_int_html(val: int, delay_ms: int = 0) -> str:
    """Bilangan bulat yang menghitung naik mulus dari 0 (atau format ribuan Indonesia bila >= 1000)."""
    n = max(0, int(val))
    if n >= 1000:
        ti, rem = divmod(n, 1000)
        td1, td2 = divmod(rem, 100)
        return f'<span class="cnt-3d" style="--ti:{ti};--td1:{td1};--td2:{td2};animation-delay:{delay_ms}ms;" aria-label="{_format_int_id(n)}"></span>'
    return f'<span class="cnt-int" style="--ti:{n};animation-delay:{delay_ms}ms;" aria-label="{n}"></span>'


def skeleton_card_html(status_text: str = "Memproses prediksi...", extra_cls: str = "") -> str:
    """Kerangka (skeleton) halus yang tampil sementara saat model sedang bekerja."""
    cls = f"skel-card {extra_cls}".strip()
    return (
        f'<div class="{cls}">'
        f'  <div>'
        f'    <div class="skel-line" style="width:92px;height:11px;margin-bottom:10px;"></div>'
        f'    <div class="skel-line" style="width:150px;height:28px;margin-bottom:8px;"></div>'
        f'    <div class="skel-line" style="width:190px;height:12px;margin-bottom:18px;"></div>'
        f'  </div>'
        f'  <div>'
        f'    <div class="skel-line" style="width:100%;height:8px;margin-bottom:11px;"></div>'
        f'    <div class="skel-line" style="width:84%;height:8px;margin-bottom:11px;"></div>'
        f'    <div class="skel-line" style="width:66%;height:8px;"></div>'
        f'    <div class="skel-status">{html.escape(status_text)}</div>'
        f'  </div>'
        f'</div>'
    )


def result_box_html(
    title_label: str,
    subtitle: str,
    accent_color: str,
    bars: list[tuple[str, float, str]],
    wide_label: bool = False,
    extra_cls: str = "",
    middle_html: str = "",
) -> str:
    row_cls = "prob-row prob-row-wide" if wide_label else "prob-row"
    rows_html = []
    for idx, (name, pct, color) in enumerate(bars):
        p = max(0.0, min(100.0, float(pct)))
        delay_ms = idx * 80
        rows_html.append(
            f'<div class="{row_cls}">'
            f'  <span class="prob-name">{html.escape(name)}</span>'
            f'  <div class="bar-track"><div class="bar-fill" style="width:{p:.1f}%;background:{color};animation-delay:{delay_ms}ms;"></div></div>'
            f'  <span class="prob-val">{cnt_1d_html(p, delay_ms)}%</span>'
            f'</div>'
        )
    card_cls = f"res-card {extra_cls}".strip()
    return (
        f'<div class="{card_cls}" style="border-top-color:{accent_color};">'
        f'  <div>'
        f'    <div class="res-eyebrow">HASIL PREDIKSI</div>'
        f'    <div class="res-label">{html.escape(title_label)}</div>'
        f'    <div class="res-sub">{html.escape(subtitle)}</div>'
        f'  </div>'
        f'  {middle_html}'
        f'  <div class="prob-list">{"".join(rows_html)}</div>'
        f'</div>'
    )


def render_result_box(
    title_label: str,
    subtitle: str,
    accent_color: str,
    bars: list[tuple[str, float, str]],
    wide_label: bool = False,
    extra_cls: str = "",
    middle_html: str = "",
):
    st.markdown(
        result_box_html(
            title_label,
            subtitle,
            accent_color,
            bars,
            wide_label=wide_label,
            extra_cls=extra_cls,
            middle_html=middle_html,
        ),
        unsafe_allow_html=True,
    )


def svg_gauge_html(prob: float) -> str:
    """Bangun HTML semi-circle arc gauge beranimasi mulus dengan batas keputusan 50%."""
    p = max(0.0, min(1.0, float(prob)))
    r = 88
    cx, cy = 110, 104
    circ_half = math.pi * r
    offset = circ_half * (1.0 - p)
    pct_val = p * 100.0
    return (
        f'<div class="gauge-wrap">'
        f'  <svg class="gauge-svg" viewBox="0 0 220 124">'
        f'    <path d="M {cx - r},{cy} A {r},{r} 0 0 1 {cx + r},{cy}" '
        f'          fill="none" stroke="{T["track_bg"]}" stroke-width="14" stroke-linecap="round"/>'
        f'    <path class="gauge-arc-fill" d="M {cx - r},{cy} A {r},{r} 0 0 1 {cx + r},{cy}" '
        f'          fill="none" stroke="{T["accent_blue"]}" stroke-width="14" stroke-linecap="round" '
        f'          style="--gauge-offset:{offset:.2f};"/>'
        f'    <line x1="{cx}" y1="{cy - r - 10}" x2="{cx}" y2="{cy - r + 10}" '
        f'          stroke="{T["text"]}" stroke-width="2" stroke-linecap="round"/>'
        f'  </svg>'
        f'  <div class="gauge-center">'
        f'    <div class="gauge-num">{cnt_1d_html(pct_val, 60)}%</div>'
        f'    <div class="gauge-lbl">peluang pendapatan &gt; 50K</div>'
        f'  </div>'
        f'</div>'
    )


def render_svg_gauge(prob: float):
    """Semi-circle arc gauge beranimasi mulus dengan angka peluang menghitung naik & batas keputusan 50%."""
    st.markdown(svg_gauge_html(prob), unsafe_allow_html=True)


def _format_int_id(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def _render_cm_html(cm, labels, label_map: dict | None = None):
    arr = np.array(cm)
    n = len(labels)
    disp = [label_map.get(str(x), str(x)) if label_map else str(x) for x in labels]
    vmax = max(float(arr.max()), 1.0)
    compact = n > 4
    cell_cls = "cm-cell-sm" if compact else "cm-cell"
    hdr_cols = "".join(f"<th>{html.escape(d)}</th>" for d in disp)
    rows_html = []
    for i in range(n):
        cells = []
        for j in range(n):
            val = int(arr[i, j])
            if val == 0:
                bg, fg = T["cm_zero_bg"], T["cm_zero_fg"]
            elif val / vmax >= 0.45:
                bg, fg = T["cm_high_bg"], T["cm_high_fg"]
            else:
                bg, fg = T["cm_low_bg"], T["cm_low_fg"]
            delay_ms = min((i * n + j) * (14 if compact else 65), 480)
            val_html = cnt_int_html(val, delay_ms) if (val > 0 and not compact) else str(val)
            cells.append(f'<td class="{cell_cls}" style="background:{bg};color:{fg};animation-delay:{delay_ms}ms;">{val_html}</td>')
        lbl_w = ' style="width:32px;"' if compact else ' style="width:78px;"'
        rows_html.append(f'<tr><td class="cm-row-lbl"{lbl_w}>{html.escape(disp[i])}</td>{"".join(cells)}</tr>')
    corner_w = "32px" if compact else "78px"
    st.markdown(
        f'<div class="cm-grid-wrap">'
        f'  <table class="cm-table">'
        f'    <thead><tr><th style="width:{corner_w};"></th>{hdr_cols}</tr></thead>'
        f'    <tbody>{"".join(rows_html)}</tbody>'
        f'  </table>'
        f'  <div class="cm-foot"><span>Baris = label asli</span><span>Kolom = prediksi</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_performance(info: dict, labels: list, model_key: str, label_map: dict | None = None):
    """Tab 'Performa model': 4 KPI beranimasi, 2 grafik terpisah ter-cache, CM tile + Report tabel."""
    if not info:
        st.info("File `info_*.json` belum tersedia sehingga informasi performa model belum dapat ditampilkan.")
        return

    rep = info.get("report", {})
    acc = float(info.get("test_accuracy", 0))
    f1 = float(rep.get("macro avg", {}).get("f1-score", 0))
    support_total = int(round(float(rep.get("macro avg", {}).get("support", 0))))
    h = info.get("history", {})
    epochs = len(next(iter(h.values()), [])) if h else 0
    n_classes = len(labels)

    if model_key == "citra":
        sub_acc = f"{_format_int_id(support_total)} gambar test"
        ep_sub = "EarlyStopping patience 3"
        k4_lbl, k4_num, k4_sub = "Parameter dilatih", 3843, "dari 2.26 juta total"
    elif model_key == "teks":
        sub_acc = f"{_format_int_id(support_total)} ulasan test"
        ep_sub = "Fine-tuning BERT base"
        k4_lbl, k4_num, k4_sub = "Maks panjang", int(info.get("max_len", 128)), "token per ulasan"
    elif model_key == "tabular":
        sub_acc = f"{_format_int_id(support_total)} baris test"
        ep_sub = "TabNet self-supervised"
        k4_lbl, k4_num, k4_sub = "Fitur masukan", int(len(info.get("feature_importance", {})) or 14), "kolom tabular sensus"
    else:
        sub_acc = f"{_format_int_id(support_total)} citra test"
        ep_sub = "CNN dari nol (MNIST)"
        k4_lbl, k4_num, k4_sub = "Jumlah kelas", int(n_classes), "angka 0 sampai 9"

    st.markdown(
        f'<div class="perf-kpi-grid">'
        f'  <div class="perf-kpi d1">'
        f'    <div class="perf-kpi-lbl">Akurasi data test</div>'
        f'    <div class="perf-kpi-val">{cnt_1d_html(acc * 100.0, 40)}%</div>'
        f'    <div class="perf-kpi-sub">{html.escape(sub_acc)}</div>'
        f'  </div>'
        f'  <div class="perf-kpi d2">'
        f'    <div class="perf-kpi-lbl">F1-score macro</div>'
        f'    <div class="perf-kpi-val">{cnt_3d_html(f1, 120)}</div>'
        f'    <div class="perf-kpi-sub">rata-rata {n_classes} kelas</div>'
        f'  </div>'
        f'  <div class="perf-kpi d3">'
        f'    <div class="perf-kpi-lbl">Epoch dilatih</div>'
        f'    <div class="perf-kpi-val">{cnt_int_html(epochs, 200)}</div>'
        f'    <div class="perf-kpi-sub">{html.escape(ep_sub)}</div>'
        f'  </div>'
        f'  <div class="perf-kpi d4">'
        f'    <div class="perf-kpi-lbl">{html.escape(k4_lbl)}</div>'
        f'    <div class="perf-kpi-val">{cnt_int_html(k4_num, 280)}</div>'
        f'    <div class="perf-kpi-sub">{html.escape(k4_sub)}</div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    fig_a, fig_l = build_perf_curve_figs(model_key, IS_DARK)
    if fig_a is not None and fig_l is not None:
        legend_html = (
            '<div class="sec-legend">'
            '<span class="leg-item"><span class="leg-line-solid"></span>Train</span>'
            '<span class="leg-item"><span class="leg-line-dash"></span>Validation</span>'
            '</div>'
        )
        with st.container(key=f"perf_row_curves_{model_key}"):
            c_acc, c_loss = st.columns(2, gap="medium")
            with c_acc:
                with st.container(border=True, height="stretch", key=f"card_perf_acc_{model_key}"):
                    section_card(
                        "Akurasi per epoch",
                        "Garis train dan validation berdekatan, tidak overfitting.",
                        right_html=legend_html,
                    )
                    st.plotly_chart(fig_a, width="stretch", config={"displayModeBar": False})

            with c_loss:
                with st.container(border=True, height="stretch", key=f"card_perf_loss_{model_key}"):
                    section_card(
                        "Loss per epoch",
                        "Loss turun stabil di kedua data.",
                        right_html=legend_html,
                    )
                    st.plotly_chart(fig_l, width="stretch", config={"displayModeBar": False})

    with st.container(key=f"perf_row_eval_{model_key}"):
        c_cm, c_rep = st.columns([1.0, 1.04], gap="medium")
        with c_cm:
            with st.container(border=True, height="stretch", key=f"card_perf_cm_{model_key}"):
                cm_sub = "Distribusi prediksi terhadap label aktual pada data test."
                if "confusion_matrix" in info:
                    cm_arr = np.array(info["confusion_matrix"])
                    off = cm_arr.copy()
                    np.fill_diagonal(off, 0)
                    if off.max() > 0:
                        ri, ci = np.unravel_index(int(off.argmax()), off.shape)
                        disp_l = [label_map.get(str(x), str(x)) if label_map else str(x) for x in labels]
                        unit = "gambar" if model_key in ("citra", "digit") else "sampel"
                        cm_sub = f"Paling sering salah: {disp_l[ri].lower()} tertebak {disp_l[ci].lower()} ({int(off[ri, ci])} {unit})."
                section_card("Confusion matrix", cm_sub)
                if "confusion_matrix" in info:
                    _render_cm_html(info["confusion_matrix"], labels, label_map=label_map)

        with c_rep:
            with st.container(border=True, height="stretch", key=f"card_perf_rep_{model_key}"):
                section_card("Classification report", "Precision, recall, dan F1-score per kelas pada data test.")
                rep_rows = []
                row_i = 0
                for k, v in rep.items():
                    if not isinstance(v, dict):
                        continue
                    if k == "macro avg":
                        disp_k = "Macro avg"
                    elif k == "weighted avg":
                        disp_k = "Weighted avg"
                    else:
                        disp_k = label_map.get(str(k), str(k)) if label_map else str(k)
                    delay_ms = min(row_i * 40, 320)
                    row_i += 1
                    rep_rows.append(
                        f'<tr style="animation-delay:{delay_ms}ms;">'
                        f'<td style="font-weight:500;">{html.escape(disp_k)}</td>'
                        f'<td class="ed-mono">{float(v.get("precision", 0)):.3f}</td>'
                        f'<td class="ed-mono">{float(v.get("recall", 0)):.3f}</td>'
                        f'<td class="ed-mono">{float(v.get("f1-score", 0)):.3f}</td>'
                        f'<td class="ed-mono">{int(round(float(v.get("support", 0))))}</td>'
                        f'</tr>'
                    )
                st.markdown(
                    f'<div class="ed-table-wrap">'
                    f'<table class="ed-table">'
                    f'<thead><tr><th>Kelas</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr></thead>'
                    f'<tbody>{"".join(rep_rows)}</tbody>'
                    f'</table></div>',
                    unsafe_allow_html=True,
                )


# ============================================================
# SIDEBAR — BRAND, TOGGLE GELAP/TERANG, MENU & STATUS MODEL
# ============================================================
PAGES = [
    ":material/home: Beranda",
    ":material/image: Klasifikasi Citra",
    ":material/chat_bubble_outline: Analisis Sentimen",
    ":material/table_chart: Prediksi Pendapatan",
    ":material/edit: Angka (ekstra)",
    ":material/info: Tentang",
]

def _nav_to(target_page: str):
    st.session_state["nav_page"] = target_page
    st.session_state["close_sb_nonce"] = st.session_state.get("close_sb_nonce", 0) + 1


if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGES:
    st.session_state["nav_page"] = PAGES[0]

page = st.session_state["nav_page"]
READY_MAP = get_ready_map()
inject_css(T, IS_DARK, is_beranda=(page == PAGES[0]), page_idx=PAGES.index(page))

_close_nonce = int(st.session_state.get("close_sb_nonce", 0))
if _close_nonce > int(st.session_state.get("_handled_close_sb_nonce", 0)):
    st.session_state["_handled_close_sb_nonce"] = _close_nonce
    components.html(
        f"""
        <script>
        (function() {{
            const nonce = {_close_nonce};
            const win = window.parent;
            if (!win || !win.document || win.__lastClosedSbNonce === nonce) return;
            const tryClose = () => {{
                if (win.__lastClosedSbNonce === nonce) return;
                const doc = win.document;
                const sb = doc.querySelector('[data-testid="stSidebar"]');
                if (!sb || sb.getAttribute('aria-expanded') !== 'true') {{
                    win.__lastClosedSbNonce = nonce;
                    return;
                }}
                const btn =
                    doc.querySelector('[data-testid="stSidebarCollapseButton"] button') ||
                    doc.querySelector('[data-testid="stSidebarHeader"] button') ||
                    doc.querySelector('[data-testid="stSidebar"] button[aria-label*="Collapse" i]') ||
                    doc.querySelector('[data-testid="stSidebar"] button[aria-label*="Close" i]');
                if (btn) {{
                    win.__lastClosedSbNonce = nonce;
                    btn.click();
                }}
            }};
            win.requestAnimationFrame(tryClose);
            setTimeout(tryClose, 25);
        }})();
        </script>
        """,
        height=0,
    )

st.sidebar.markdown(
    '<div class="brand-box">'
    '  <div class="brand-mark">ML</div>'
    '  <div class="brand-name">ML Dashboard</div>'
    '</div>',
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="sb-section-lbl">MENU</div>', unsafe_allow_html=True)
with st.sidebar.container(key="sb_nav_group", gap=None):
    for idx, nav_label in enumerate(PAGES):
        is_active = page == nav_label
        st.button(
            nav_label,
            key=f"sb_nav_{idx}",
            type="primary" if is_active else "secondary",
            width="stretch",
            on_click=_nav_to,
            args=(nav_label,),
        )

st.sidebar.markdown('<div class="sb-section-lbl" style="padding-top:14px;">STATUS MODEL</div>', unsafe_allow_html=True)
_sb_models = [("citra", "Citra"), ("teks", "Teks"), ("tabular", "Tabular"), ("digit", "Angka")]
sb_rows = []
for key, nama in _sb_models:
    ready = READY_MAP.get(key, False)
    dot_cls = "dot-ready" if ready else "dot-missing"
    status_txt = "Siap" if ready else "Belum"
    sb_rows.append(
        f'<div class="sb-status-row">'
        f'  <span>{html.escape(nama)}</span>'
        f'  <span class="sb-status-badge"><span class="status-dot {dot_cls}"></span>{status_txt}</span>'
        f'</div>'
    )
st.sidebar.markdown("".join(sb_rows), unsafe_allow_html=True)


# ============================================================
# HALAMAN 1 — BERANDA
# ============================================================
if page == PAGES[0]:
    riwayat_list = st.session_state.get("riwayat", [])

    def _sparkline_svg(vals: list[float], color: str) -> str:
        if not vals:
            return f'<svg class="bk-spark" viewBox="0 0 200 36"><line x1="4" y1="20" x2="196" y2="20" stroke="{T["border"]}" stroke-width="1.5" stroke-dasharray="4 4"/></svg>'
        lo, hi = min(vals), max(vals)
        span = max(hi - lo, 2.5)
        pad_lo = lo - span * 0.15
        pad_hi = hi + span * 0.15
        n = len(vals)
        pts = []
        for i, v in enumerate(vals):
            x = 4.0 + (190.0 * i / max(n - 1, 1)) if n > 1 else 100.0
            y = 31.0 - (25.0 * (v - pad_lo) / max(pad_hi - pad_lo, 1e-6))
            pts.append((x, y))
        d_str = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        lx, ly = pts[-1]
        return (
            f'<svg class="bk-spark" viewBox="0 0 200 36" preserveAspectRatio="none">'
            f'<path class="bk-spark-path" d="{d_str}" stroke="{color}"/>'
            f'<circle class="bk-spark-dot" cx="{lx:.1f}" cy="{ly:.1f}" r="3.1" fill="{color}"/>'
            f'</svg>'
        )

    beranda_models = [
        ("citra", "Klasifikasi Citra", "MobileNetV2", "#2dd4bf" if IS_DARK else "#1d5b4f"),
        ("teks", "Analisis Sentimen", "BERT", "#fb923c" if IS_DARK else "#b85d38"),
        ("tabular", "Prediksi Pendapatan", "TabNet", "#60a5fa" if IS_DARK else "#3d6386"),
        ("digit", "Angka (ekstra)", "CNN · MNIST", "#f472b6" if IS_DARK else "#8e4a6d"),
    ]
    ready_count = sum(1 for key, _, _, _ in beranda_models if READY_MAP.get(key, False))
    hist_csv_bytes = (
        pd.DataFrame(riwayat_list).to_csv(index=False).encode()
        if riwayat_list
        else "waktu,model,input,hasil,keyakinan\n".encode()
    )

    h_left, h_right = st.columns([2.35, 1.35], vertical_alignment="bottom")
    with h_left:
        st.markdown(
            '<div class="pg-crumb">Dashboard / Beranda</div>'
            '<div class="pg-title-serif">Ringkasan model</div>'
            '<p class="pg-sub">Tiga model Modul 5 dan satu model ekstra, siap dipakai tanpa training ulang.</p>',
            unsafe_allow_html=True,
        )
    with h_right:
        hr1, hr2 = st.columns([1.22, 0.92], gap="small", vertical_alignment="center")
        with hr1:
            dot_hdr = "dot-ready" if ready_count == len(beranda_models) else "dot-missing"
            st.markdown(
                f'<div class="b-ready-pill"><span class="status-dot {dot_hdr}"></span>'
                f'<span>{ready_count} dari {len(beranda_models)} model siap</span></div>',
                unsafe_allow_html=True,
            )
        with hr2:
            with st.container(key="beranda_dl_wrap"):
                st.download_button(
                    "Unduh riwayat",
                    hist_csv_bytes,
                    "riwayat_prediksi.csv",
                    "text/csv",
                    type="primary",
                    width="stretch",
                    disabled=len(riwayat_list) == 0,
                    key="dl_riwayat_top",
                )

    # Baris 1: 4 kartu KPI dengan angka menghitung naik & sparkline tergambar (sesuai video)
    kpi_html_parts = []
    for idx, (key, title, algo, line_color) in enumerate(beranda_models):
        info = get_info(key)
        acc_val = info.get("test_accuracy")
        val_html = f'{cnt_1d_html(float(acc_val) * 100.0, idx * 80)}<span class="bk-pct">%</span>' if acc_val is not None else "—"
        vals = _val_acc_series(info)
        spark_svg = _sparkline_svg(vals, line_color)
        kpi_html_parts.append(
            f'<div class="b-kpi-card d{idx + 1}">'
            f'  <div class="bk-head">'
            f'    <div><div class="bk-title">{html.escape(title)}</div><div class="bk-algo">{html.escape(algo)}</div></div>'
            f'    <div class="bk-icon">{SVG_ICONS[key]}</div>'
            f'  </div>'
            f'  <div class="bk-val">{val_html}</div>'
            f'  <div class="bk-sub">Akurasi data test</div>'
            f'  {spark_svg}'
            f'  <div class="bk-foot">Validasi per epoch</div>'
            f'</div>'
        )
    st.markdown(f'<div class="b-kpi-grid">{"".join(kpi_html_parts)}</div>', unsafe_allow_html=True)

    # Baris 2: Akurasi validasi per epoch (kiri) + Alur deployment (kanan) — tinggi identik presisi 425px
    with st.container(key="beranda_row2"):
        c_chart, c_flow = st.columns([1.95, 1.0], gap="medium")
        with c_chart:
            with st.container(border=True, height=425, key="card_beranda_epoch"):
                section_card("Akurasi validasi per epoch", "Riwayat training tiap model di Google Colab")
                fig_ep = build_beranda_epoch_fig(IS_DARK)
                if fig_ep is not None:
                    st.plotly_chart(fig_ep, width="stretch", config={"displayModeBar": False})
                else:
                    st.info("Data riwayat epoch (`info_*.json`) belum tersedia.")

        with c_flow:
            with st.container(border=True, height=425, key="card_beranda_flow"):
                compact_steps = [
                    ("1", "Input pengguna", "Gambar, teks, atau formulir"),
                    ("2", "Preprocessing", "Sama persis dengan training"),
                    ("3", "Model tersimpan", "keras · BERT · TabNet"),
                    ("4", "Prediksi", "Probabilitas tiap kelas"),
                    ("5", "Visualisasi", "Hasil dan grafik"),
                ]
                compact_html = "".join(
                    f'<li class="b-flow-item" style="animation-delay:{idx * 70 + 80}ms;">'
                    f'<span class="b-flow-num">{num}</span>'
                    f'<div><div class="b-flow-t">{html.escape(t_step)}</div><div class="b-flow-d">{html.escape(d_step)}</div></div>'
                    f'</li>'
                    for idx, (num, t_step, d_step) in enumerate(compact_steps)
                )
                st.markdown(
                    f'<div style="display:flex;flex-direction:column;height:378px;">'
                    f'  <div class="sec-head" style="margin-bottom:6px;">'
                    f'    <div><div class="sec-title">Alur deployment</div>'
                    f'    <p class="sec-sub">Dari input pengguna sampai hasil</p></div>'
                    f'  </div>'
                    f'  <ul class="b-flow-list" style="flex:1;justify-content:space-between;margin:4px 0 0 0;">{compact_html}</ul>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # Baris 2.5: Sorotan Analisis Evaluasi Otomatis (3 kartu wawasan nyata dari info_*.json)
    eval_records = get_eval_records(IS_DARK)
    if eval_records:
        best_m = max(eval_records, key=lambda x: x["Akurasi"])
        hard_m = min(eval_records, key=lambda x: x["Akurasi"])
        avg_acc_all = sum(r["Akurasi"] for r in eval_records) / len(eval_records)
        avg_f1_all = sum(r["F1-Score"] for r in eval_records) / len(eval_records)
        total_test_n = sum(int(r["Data Uji"]) for r in eval_records)
        spread_pp = best_m["Akurasi"] - hard_m["Akurasi"]
        st.markdown(
            f'<div class="b-insight-section">'
            f'  <div class="b-insight-head">'
            f'    <div>'
            f'      <div class="sec-title">Sorotan analisis evaluasi</div>'
            f'      <p class="sec-sub">Kesimpulan otomatis dari pengujian data test keempat model terlatih.</p>'
            f'    </div>'
            f'    <span class="ed-pill ed-pill-pine">Auto-Insight · {len(eval_records)} Model</span>'
            f'  </div>'
            f'  <div class="b-insight-grid">'
            f'    <div class="b-insight-card d1" style="border-top-color:#2dd4bf;--ins-glow:rgba(45,212,191,0.16);">'
            f'      <div>'
            f'        <div class="b-ins-top">'
            f'          <span class="b-ins-eyebrow">Performa tertinggi</span>'
            f'          <span class="b-ins-badge">{html.escape(best_m["Algoritma"])}</span>'
            f'        </div>'
            f'        <div class="b-ins-val-row">'
            f'          <div class="b-ins-num">{cnt_1d_html(best_m["Akurasi"], 40)}<span class="b-ins-unit">%</span></div>'
            f'        </div>'
            f'        <div class="b-ins-model">{html.escape(best_m["Model"])}</div>'
            f'      </div>'
            f'      <div class="b-ins-bar-wrap">'
            f'        <div class="b-ins-bar-meta"><span>F1-Score Macro</span><strong>{best_m["F1-Score"]:.2f}%</strong></div>'
            f'        <div class="bar-track"><div class="bar-fill" style="width:{best_m["F1-Score"]:.1f}%;background:#2dd4bf;animation-delay:80ms;"></div></div>'
            f'      </div>'
            f'      <p class="b-ins-note">Pola visual terstruktur pada {_format_int_id(best_m["Data Uji"])} sampel uji menghasilkan klasifikasi paling konsisten di antara keempat model.</p>'
            f'    </div>'
            f'    <div class="b-insight-card d2" style="border-top-color:#f59e0b;--ins-glow:rgba(245,158,11,0.15);">'
            f'      <div>'
            f'        <div class="b-ins-top">'
            f'          <span class="b-ins-eyebrow">Paling menantang</span>'
            f'          <span class="b-ins-badge">{html.escape(hard_m["Algoritma"])}</span>'
            f'        </div>'
            f'        <div class="b-ins-val-row">'
            f'          <div class="b-ins-num">{cnt_1d_html(hard_m["Akurasi"], 100)}<span class="b-ins-unit">%</span></div>'
            f'        </div>'
            f'        <div class="b-ins-model">{html.escape(hard_m["Model"])}</div>'
            f'      </div>'
            f'      <div class="b-ins-bar-wrap">'
            f'        <div class="b-ins-bar-meta"><span>F1-Score Macro</span><strong>{hard_m["F1-Score"]:.2f}%</strong></div>'
            f'        <div class="bar-track"><div class="bar-fill" style="width:{hard_m["F1-Score"]:.1f}%;background:#f59e0b;animation-delay:140ms;"></div></div>'
            f'      </div>'
            f'      <p class="b-ins-note">Fitur campuran pada {_format_int_id(hard_m["Data Uji"])} data uji dan ketidakseimbangan kelas memberi tantangan terbesar (selisih {spread_pp:.1f}% dari puncak).</p>'
            f'    </div>'
            f'    <div class="b-insight-card d3" style="border-top-color:#3b82f6;--ins-glow:rgba(59,130,246,0.16);">'
            f'      <div>'
            f'        <div class="b-ins-top">'
            f'          <span class="b-ins-eyebrow">Rata-rata &amp; skala uji</span>'
            f'          <span class="b-ins-badge">{_format_int_id(total_test_n)} sampel</span>'
            f'        </div>'
            f'        <div class="b-ins-val-row">'
            f'          <div class="b-ins-num">{cnt_1d_html(avg_acc_all, 160)}<span class="b-ins-unit">%</span></div>'
            f'        </div>'
            f'        <div class="b-ins-model">Rata-rata {len(eval_records)} Model Terlatih</div>'
            f'      </div>'
            f'      <div class="b-ins-bar-wrap">'
            f'        <div class="b-ins-bar-meta"><span>Rata-rata F1-Macro</span><strong>{avg_f1_all:.2f}%</strong></div>'
            f'        <div class="bar-track"><div class="bar-fill" style="width:{avg_f1_all:.1f}%;background:#3b82f6;animation-delay:200ms;"></div></div>'
            f'      </div>'
            f'      <p class="b-ins-note">Seluruh model dievaluasi terpisah dengan rentang akurasi {hard_m["Akurasi"]:.1f}% hingga {best_m["Akurasi"]:.1f}% tanpa training ulang di lokal.</p>'
            f'    </div>'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Baris 3: Grafik perbandingan hasil evaluasi 4 model (ter-cache)
    with st.container(border=True, key="card_beranda_eval_chart"):
        section_card(
            "Grafik perbandingan hasil evaluasi",
            "Perbandingan Akurasi Test, Precision, Recall, dan F1-Score (Macro) keempat model pada data uji",
            right_html=f'<span class="ed-pill ed-pill-pine">{len(eval_records)} Model</span>',
        )
        fig_eval = build_beranda_eval_bar_fig(IS_DARK)
        if fig_eval is not None:
            st.plotly_chart(fig_eval, width="stretch", config={"displayModeBar": False})
        else:
            st.info("Data evaluasi (`info_*.json`) belum tersedia.")

    # Baris 4: Tabel ringkasan hasil evaluasi lengkap + ekspor CSV
    with st.container(border=True, key="card_beranda_eval_table"):
        section_card(
            "Tabel ringkasan hasil evaluasi",
            "Rekap metrik pengujian data test lengkap dari seluruh model terlatih",
            right_html='<span class="ed-pill ed-pill-slate">Dataset Uji</span>',
        )
        if eval_records:
            eval_tr = []
            for idx, r in enumerate(eval_records):
                sup_fmt = _format_int_id(r["Data Uji"]) if r["Data Uji"] > 0 else "—"
                ep_fmt = f"{r['Epoch']} ep" if r["Epoch"] > 0 else "—"
                d_ms = idx * 60
                eval_tr.append(
                    f'<tr style="animation-delay:{d_ms}ms;">'
                    f'<td><div class="eval-model-cell">'
                    f'<span class="eval-dot" style="background:{r["Color"]};"></span>'
                    f'<div><div class="eval-model-name">{html.escape(r["Model"])}</div>'
                    f'<div class="eval-model-sub">{html.escape(r["Algoritma"])}</div></div>'
                    f'</div></td>'
                    f'<td class="ed-muted">{html.escape(r["Dataset"])}</td>'
                    f'<td class="ed-mono ed-muted">{ep_fmt}</td>'
                    f'<td><div class="conf-row"><div class="bar-track">'
                    f'<div class="bar-fill" style="width:{r["Akurasi"]:.1f}%;background:{r["Color"]};animation-delay:{d_ms + 80}ms;"></div></div>'
                    f'<span class="conf-pct">{r["Akurasi"]:.2f}%</span></div></td>'
                    f'<td class="ed-mono">{r["Precision"]:.2f}%</td>'
                    f'<td class="ed-mono">{r["Recall"]:.2f}%</td>'
                    f'<td><span class="ed-pill ed-pill-pine">{r["F1-Score"]:.2f}%</span></td>'
                    f'<td class="ed-mono ed-muted">{sup_fmt}</td>'
                    f'</tr>'
                )
            st.markdown(
                f'<div class="ed-table-wrap">'
                f'<table class="ed-table">'
                f'<thead><tr>'
                f'<th>Model</th><th>Dataset</th><th>Epoch</th><th>Akurasi Test</th>'
                f'<th>Precision</th><th>Recall</th><th>F1-Score</th><th>Data Uji</th>'
                f'</tr></thead>'
                f'<tbody>{"".join(eval_tr)}</tbody>'
                f'</table></div>',
                unsafe_allow_html=True,
            )
            eval_export_df = pd.DataFrame([
                {
                    "Model": r["Model"],
                    "Algoritma": r["Algoritma"],
                    "Dataset": r["Dataset"],
                    "Epoch": r["Epoch"],
                    "Akurasi_Test_%": round(r["Akurasi"], 2),
                    "Precision_Macro_%": round(r["Precision"], 2),
                    "Recall_Macro_%": round(r["Recall"], 2),
                    "F1_Score_Macro_%": round(r["F1-Score"], 2),
                    "Jumlah_Data_Uji": r["Data Uji"],
                }
                for r in eval_records
            ])
            c_ev_dl, _ = st.columns([1.3, 4.7])
            c_ev_dl.download_button(
                "Unduh tabel evaluasi (CSV)",
                eval_export_df.to_csv(index=False).encode(),
                "ringkasan_evaluasi_model.csv",
                "text/csv",
                type="secondary",
                width="stretch",
                key="dl_eval_table",
            )
        else:
            st.info("Data evaluasi (`info_*.json`) belum tersedia.")

    # Baris 5: Riwayat prediksi + Ringkasan Aktivitas Sesi (Real-Time)
    def _parse_pct(val) -> float:
        try:
            return max(0.0, min(100.0, float(str(val).replace("%", "").strip())))
        except (TypeError, ValueError):
            return 0.0

    with st.container(border=True, key="card_beranda_riwayat"):
        total_ses = len(riwayat_list)
        if total_ses > 0:
            model_counts: dict[str, int] = {}
            for r_item in riwayat_list:
                m_lbl = str(r_item.get("model", "-"))
                model_counts[m_lbl] = model_counts.get(m_lbl, 0) + 1
            top_m_name, top_m_cnt = max(model_counts.items(), key=lambda x: x[1])
            avg_ses_conf = sum(_parse_pct(r_item.get("keyakinan", 0)) for r_item in riwayat_list) / total_ses
            ses_badge_html = f'<span class="ed-pill ed-pill-pine">{total_ses} Prediksi</span>'
            live_tag_html = '<span class="b-ses-live"><span class="b-ses-live-dot"></span>Aktif</span>'
            ses_cnt_html = cnt_int_html(total_ses, 40)
            ses_cnt_sub = f"terakhir pukul {html.escape(str(riwayat_list[-1].get('waktu', '-'))[:5])}"
            ses_top_val = html.escape(top_m_name)
            ses_top_sub = f"diuji {top_m_cnt} kali pada sesi ini"
            ses_conf_html = f'{cnt_1d_html(avg_ses_conf, 90)}%'
            ses_conf_bar = avg_ses_conf
        else:
            ses_badge_html = '<span class="ed-pill ed-pill-slate">0 Prediksi</span>'
            live_tag_html = '<span style="font-size:10.5px;color:var(--text-3);text-transform:none;letter-spacing:0;">Menunggu uji</span>'
            ses_cnt_html = "0"
            ses_cnt_sub = "belum ada uji coba pada sesi ini"
            ses_top_val = "Belum ada"
            ses_top_sub = "pilih fitur model di sidebar kiri"
            ses_conf_html = "0.0%"
            ses_conf_bar = 0.0

        section_card("Riwayat prediksi & aktivitas sesi", "Statistik real-time dan lima prediksi terakhir pada sesi ini", right_html=ses_badge_html)
        st.markdown(
            f'<div class="b-session-grid">'
            f'  <div class="b-session-tile">'
            f'    <div class="b-ses-lbl"><span>Total prediksi sesi</span>{live_tag_html}</div>'
            f'    <div class="b-ses-val">{ses_cnt_html}</div>'
            f'    <div class="b-ses-sub">{ses_cnt_sub}</div>'
            f'  </div>'
            f'  <div class="b-session-tile">'
            f'    <div class="b-ses-lbl"><span>Model paling aktif</span></div>'
            f'    <div class="b-ses-val b-ses-val-text" title="{ses_top_val}">{ses_top_val}</div>'
            f'    <div class="b-ses-sub">{ses_top_sub}</div>'
            f'  </div>'
            f'  <div class="b-session-tile">'
            f'    <div class="b-ses-lbl"><span>Rata-rata keyakinan</span></div>'
            f'    <div class="b-ses-val">{ses_conf_html}</div>'
            f'    <div class="bar-track" style="margin-top:2px;"><div class="bar-fill" style="width:{ses_conf_bar:.1f}%;background:#2dd4bf;animation-delay:120ms;"></div></div>'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if not riwayat_list:
            st.markdown(
                '<div class="empty-box">Belum ada riwayat prediksi pada sesi ini. '
                'Pilih salah satu menu model di sidebar kiri untuk mulai menguji.</div>',
                unsafe_allow_html=True,
            )
        else:
            def _pill_cls(hasil_str: str) -> str:
                low = hasil_str.lower()
                if "neg" in low:
                    return "ed-pill-crimson"
                if "netral" in low or "neutral" in low or "<=" in low or "50k ke bawah" in low:
                    return "ed-pill-slate"
                return "ed-pill-pine"

            recent_rows = list(reversed(riwayat_list))[:5]
            tr_html = []
            for idx, r in enumerate(recent_rows):
                w_txt = html.escape(str(r.get("waktu", "-"))[:5])
                m_txt = html.escape(str(r.get("model", "-")))
                i_txt = html.escape(str(r.get("input", "-")))
                h_raw = str(r.get("hasil", "-"))
                h_txt = html.escape(h_raw)
                pct_val = _parse_pct(r.get("keyakinan", 0))
                p_cls = _pill_cls(h_raw)
                delay_ms = idx * 60
                tr_html.append(
                    f'<tr style="animation-delay:{delay_ms}ms;">'
                    f'<td class="ed-mono ed-muted">{w_txt}</td>'
                    f'<td style="font-weight:500;white-space:nowrap;">{m_txt}</td>'
                    f'<td class="ed-muted" style="max-width:320px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="{i_txt}">{i_txt}</td>'
                    f'<td><span class="ed-pill {p_cls}">{h_txt}</span></td>'
                    f'<td><div class="conf-row"><div class="bar-track"><div class="bar-fill" style="width:{pct_val:.1f}%;background:{T["accent_pine"]};animation-delay:{delay_ms + 80}ms;"></div></div>'
                    f'<span class="conf-pct">{pct_val:.1f}%</span></div></td>'
                    f'</tr>'
                )
            st.markdown(
                f'<div class="ed-table-wrap">'
                f'<table class="ed-table">'
                f'<thead><tr><th>Waktu</th><th>Model</th><th>Input</th><th>Hasil</th><th>Keyakinan</th></tr></thead>'
                f'<tbody>{"".join(tr_html)}</tbody>'
                f'</table></div>',
                unsafe_allow_html=True,
            )
            c_dl, c_clr, _ = st.columns([1.0, 1.0, 4.2], gap="small")
            c_dl.download_button(
                "Unduh CSV",
                hist_csv_bytes,
                "riwayat_prediksi.csv",
                "text/csv",
                type="primary",
                width="stretch",
                key="dl_riwayat",
            )
            if c_clr.button("Hapus riwayat", type="secondary", width="stretch", key="btn_hapus_riwayat"):
                st.session_state["riwayat"] = []
                st.rerun()


# ============================================================
# HALAMAN 2 — KLASIFIKASI CITRA
# ============================================================
elif page == PAGES[1]:
    info = get_info("citra")
    classes = info.get("class_names", ["paper", "rock", "scissors"])
    acc_txt = f"{float(info['test_accuracy']) * 100:.1f}%" if info.get("test_accuracy") is not None else "—"
    img_sz = info.get("img_size", [160, 160])

    page_header(
        "Dashboard / Klasifikasi Citra",
        "Klasifikasi citra",
        "Transfer learning MobileNetV2 untuk mengenali gestur batu, kertas, dan gunting dari foto.",
        pills=[("Model", "MobileNetV2"), ("Input", f"{img_sz[0]} × {img_sz[1]}"), ("Akurasi", acc_txt)],
    )
    active_tab = render_tab_bar(["Prediksi", "Performa model"], "tab_citra")

    if active_tab == "Prediksi":
        if not READY_MAP.get("citra", False):
            model_missing("citra")
        else:
            @st.fragment
            def _citra_pred_fragment():
                col_in, col_out = st.columns([1.05, 1.15], gap="medium")
                with col_in:
                    with st.container(border=True, key="card_citra_input"):
                        section_card("Input gambar", "Pilih sumber foto gestur tangan batu, kertas, atau gunting.")
                        sumber = st.radio(
                            "Sumber gambar",
                            ["Unggah", "Kamera", "Contoh dataset"],
                            horizontal=True,
                            key="citra_sumber",
                            label_visibility="collapsed",
                        )
                        img, nama = None, None
                        if sumber == "Unggah":
                            up = st.file_uploader("Unggah foto gestur tangan (JPG/PNG)", type=["jpg", "jpeg", "png"], key="citra_up")
                            if up:
                                img, nama = Image.open(up), up.name
                        elif sumber == "Kamera":
                            cam = st.camera_input("Arahkan gestur batu, kertas, atau gunting ke kamera", key="citra_cam")
                            if cam:
                                img, nama = Image.open(cam), "kamera"
                        else:
                            contoh_names = get_sample_citra_names()
                            if not contoh_names:
                                st.info("Folder `models/citra/contoh/` masih kosong.")
                            else:
                                if "citra_contoh_pick" not in st.session_state or st.session_state["citra_contoh_pick"] not in contoh_names:
                                    st.session_state["citra_contoh_pick"] = contoh_names[0]
                                pilih = st.session_state["citra_contoh_pick"]
                                img, nama = Image.open(P.MODEL_DIR / "citra" / "contoh" / pilih), pilih

                        if img is not None:
                            st.image(img, width="stretch")
                            st.markdown(
                                f'<div class="img-meta-bar">'
                                f'  <span>{html.escape(str(nama))}</span>'
                                f'  <span>{img.width} × {img.height} px · diubah ke {img_sz[0]} × {img_sz[1]} px</span>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

                        if sumber == "Contoh dataset":
                            contoh_names = get_sample_citra_names()
                            if contoh_names:
                                def _pick_citra(fname: str):
                                    st.session_state["citra_contoh_pick"] = fname

                                shown_thumbs = contoh_names[:6]
                                t_cols = st.columns(len(shown_thumbs), gap="small")
                                cur_pick = st.session_state.get("citra_contoh_pick", shown_thumbs[0])
                                for i_t, fname in enumerate(shown_thumbs):
                                    with t_cols[i_t]:
                                        st.image(str(P.MODEL_DIR / "citra" / "contoh" / fname), width="stretch")
                                        short_lbl = RPS.get(fname.split("_")[0], fname[:6])
                                        st.button(
                                            short_lbl,
                                            key=f"btn_cth_img_{i_t}",
                                            type="primary" if cur_pick == fname else "secondary",
                                            width="stretch",
                                            on_click=_pick_citra,
                                            args=(fname,),
                                        )
                                if len(contoh_names) > 6:
                                    def _pick_more():
                                        st.session_state["citra_contoh_pick"] = st.session_state["citra_contoh_more"]
                                    st.selectbox(
                                        "Atau pilih gambar lain",
                                        contoh_names,
                                        index=contoh_names.index(cur_pick),
                                        key="citra_contoh_more",
                                        on_change=_pick_more,
                                    )

                    st.markdown(
                        '<div class="ed-card d2" style="margin-top:14px;padding:13px 16px;">'
                        '  <div style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;color:var(--text-3);margin-bottom:4px;">Catatan</div>'
                        '  <p style="font-size:12.5px;color:var(--text-2);line-height:1.5;margin:0;">'
                        '    Model dilatih dengan citra tangan berlatar polos sehingga latar sederhana memberikan akurasi terbaik.'
                        '  </p>'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                with col_out:
                    if img is not None:
                        add_key = hashlib.md5(img.tobytes()).hexdigest()
                        pred_cache = st.session_state.setdefault("citra_pred_cache", {})
                        res_slot = st.empty()
                        if add_key in pred_cache:
                            probs = pred_cache[add_key]
                        else:
                            if not _is_model_warm("citra"):
                                res_slot.markdown(skeleton_card_html("Memuat model citra (MobileNetV2) dan memprediksi..."), unsafe_allow_html=True)
                            model = get_image_model()
                            probs = P.predict_image(model, img, info)
                            pred_cache[add_key] = probs

                        top = max(probs, key=probs.get)
                        indo = RPS.get(top, top)
                        if st.session_state.get("last_img") != add_key:
                            st.session_state["last_img"] = add_key
                            add_history("Klasifikasi Citra", nama, indo, probs[top])

                        bars = [
                            (RPS.get(k, k), probs[k] * 100.0, T["accent_blue"] if k == top else T["accent_slate"])
                            for k in sorted(probs, key=probs.get, reverse=True)
                        ]
                        with res_slot.container():
                            render_result_box(
                                indo,
                                f"Kelas: {top} · keyakinan {probs[top] * 100:.1f}%",
                                T["accent_blue"],
                                bars,
                            )
                        if probs[top] < 0.6:
                            st.warning("Keyakinan di bawah 60%. Gunakan foto berlatar polos dengan pencahayaan merata.")

                        with st.container(border=True, key="card_citra_sim"):
                            section_card("Simulasi permainan", "Hasil deteksi dipakai sebagai pilihan Anda melawan komputer.")
                            suit_stats = st.session_state.setdefault("suit_stats", {"win": 0, "draw": 0, "lose": 0})
                            if st.session_state.get("suit", (None,))[0] != add_key:
                                st.session_state["suit"] = (add_key, random.choice(classes))
                            comp = st.session_state["suit"][1]
                            menang = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
                            if comp == top:
                                box_cls, hasil_lbl = "", "Seri"
                            elif menang.get(top) == comp:
                                box_cls, hasil_lbl = "sim-box-win", "Menang"
                            else:
                                box_cls, hasil_lbl = "sim-box-lose", "Kalah"
                            st.markdown(
                                f'<div class="sim-grid-3">'
                                f'  <div class="sim-box"><div class="sim-box-k">Anda</div><div class="sim-box-v">{html.escape(RPS.get(top, top))}</div></div>'
                                f'  <div class="sim-box"><div class="sim-box-k">Komputer</div><div class="sim-box-v">{html.escape(RPS.get(comp, comp))}</div></div>'
                                f'  <div class="sim-box {box_cls}"><div class="sim-box-k">Hasil</div><div class="sim-box-v">{hasil_lbl}</div></div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                            s_btn1, s_btn2 = st.columns([0.9, 1.5], vertical_alignment="center")
                            with s_btn1:
                                def _roll_suit(k_img, user_top):
                                    new_comp = random.choice(classes)
                                    st.session_state["suit"] = (k_img, new_comp)
                                    stats = st.session_state.setdefault("suit_stats", {"win": 0, "draw": 0, "lose": 0})
                                    if new_comp == user_top:
                                        stats["draw"] += 1
                                    elif menang.get(user_top) == new_comp:
                                        stats["win"] += 1
                                    else:
                                        stats["lose"] += 1

                                st.button("Main lagi", key="btn_suit", type="primary", width="stretch", on_click=_roll_suit, args=(add_key, top))
                            with s_btn2:
                                st.markdown(
                                    f'<div style="font-size:12px;color:var(--text-3);padding-left:6px;">'
                                    f'Skor sesi: <strong>{suit_stats["win"]}</strong> menang · '
                                    f'<strong>{suit_stats["draw"]}</strong> seri · '
                                    f'<strong>{suit_stats["lose"]}</strong> kalah'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )

                        st.markdown(
                            f'<div class="ed-card d2" style="margin-top:14px;">'
                            f'  <div class="sec-title">Cara model memproses gambar</div>'
                            f'  <p class="sec-sub">Preprocessing sama persis dengan saat training.</p>'
                            f'  <div class="prep-grid-3">'
                            f'    <div class="prep-step"><div class="prep-step-k">Langkah 1</div><div class="prep-step-v">Resize ke {img_sz[0]} × {img_sz[1]}</div></div>'
                            f'    <div class="prep-step"><div class="prep-step-k">Langkah 2</div><div class="prep-step-v">Fitur MobileNetV2</div></div>'
                            f'    <div class="prep-step"><div class="prep-step-k">Langkah 3</div><div class="prep-step-v">Softmax 3 kelas</div></div>'
                            f'  </div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        with st.container(border=True, key="card_citra_empty"):
                            section_card("Hasil prediksi", "Pilih atau unggah gambar di panel kiri untuk memulai klasifikasi.")
                            st.markdown('<div class="empty-box">Menunggu masukan gambar gestur tangan.</div>', unsafe_allow_html=True)
                        st.markdown(
                            f'<div class="ed-card d2" style="margin-top:14px;">'
                            f'  <div class="sec-title">Cara model memproses gambar</div>'
                            f'  <p class="sec-sub">Preprocessing sama persis dengan saat training.</p>'
                            f'  <div class="prep-grid-3">'
                            f'    <div class="prep-step"><div class="prep-step-k">Langkah 1</div><div class="prep-step-v">Resize ke {img_sz[0]} × {img_sz[1]}</div></div>'
                            f'    <div class="prep-step"><div class="prep-step-k">Langkah 2</div><div class="prep-step-v">Fitur MobileNetV2</div></div>'
                            f'    <div class="prep-step"><div class="prep-step-k">Langkah 3</div><div class="prep-step-v">Softmax 3 kelas</div></div>'
                            f'  </div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

            _citra_pred_fragment()

    else:
        render_performance(info, classes, "citra", label_map=RPS)


# ============================================================
# HALAMAN 3 — ANALISIS SENTIMEN
# ============================================================
elif page == PAGES[2]:
    info = get_info("teks")
    labels = info.get("labels", ["negative", "neutral", "positive"])
    max_len = int(info.get("max_len", 128))
    acc_txt = f"{float(info['test_accuracy']) * 100:.1f}%" if info.get("test_accuracy") is not None else "—"

    page_header(
        "Dashboard / Analisis Sentimen",
        "Analisis sentimen",
        "Fine-tuning BERT untuk mengklasifikasikan ulasan produk menjadi negatif, netral, atau positif.",
        pills=[("Model", "BERT base"), ("Maks", f"{max_len} token"), ("Akurasi", acc_txt)],
    )
    active_tab = render_tab_bar(["Prediksi", "Prediksi massal (CSV)", "Performa model"], "tab_teks")

    CONTOH = {
        "positif": "this mouse is amazing, works perfectly and the battery lasts long",
        "netral": "the product arrived on tuesday in a brown box",
        "negatif": "it stopped working after two days, total waste of money",
    }

    def isi_contoh(t_val):
        st.session_state["teks_input"] = t_val

    if "teks_input" not in st.session_state:
        st.session_state["teks_input"] = CONTOH["negatif"]

    if active_tab == "Prediksi":
        if not READY_MAP.get("teks", False):
            st.warning(
                "**Model BERT (`models/teks/tf_model.h5`, ~418 MB) belum ada di server.** "
                "Upload `tf_model.h5` ke GitHub Release `v1.0` pada repositori `paulusleo/DEMO_MODUL-6`, "
                "lalu klik tombol di bawah untuk mengunduhnya otomatis."
            )
            if st.button("Unduh model BERT dari GitHub Release", type="primary", key="btn_dl_bert_cloud"):
                with st.spinner("Mengunduh tf_model.h5 (~418 MB) dari GitHub Release..."):
                    ok_dl, err_dl = ensure_bert_model_downloaded()
                if ok_dl:
                    st.success("Model BERT berhasil diunduh dan siap digunakan.")
                    st.rerun()
                else:
                    st.error(f"Gagal mengunduh model BERT: {err_dl}")
        else:
            @st.fragment
            def _teks_pred_fragment():
                col_in, col_out = st.columns([1.32, 1.0], gap="medium")
                with col_in:
                    with st.container(border=True, key="card_teks_input"):
                        section_card("Ulasan produk", "Tulis ulasan berbahasa Inggris atau gunakan contoh kalimat.")
                        b1, b2, b3 = st.columns(3, gap="small")
                        b1.button("Contoh positif", on_click=isi_contoh, args=(CONTOH["positif"],), width="stretch", key="btn_cth_pos")
                        b2.button("Contoh netral", on_click=isi_contoh, args=(CONTOH["netral"],), width="stretch", key="btn_cth_neu")
                        b3.button("Contoh negatif", on_click=isi_contoh, args=(CONTOH["negatif"],), width="stretch", key="btn_cth_neg")

                        teks = st.text_area(
                            "Teks ulasan",
                            key="teks_input",
                            height=125,
                            placeholder="Contoh: the keyboard feels great but the cable is too short",
                            label_visibility="collapsed",
                        )

                        has_real_toks = (
                            st.session_state.get("last_bert_tokens_text") == teks
                            and "last_bert_tokens" in st.session_state
                        )
                        n_words = len(teks.split()) if teks.strip() else 0
                        approx_toks = (
                            len(st.session_state["last_bert_tokens"]) + 2
                            if has_real_toks
                            else (len(re.findall(r"[A-Za-z0-9]+|[^\w\s]", teks)) + 2 if teks.strip() else 0)
                        )

                        f_left, f_right = st.columns([1.7, 1.0], vertical_alignment="center")
                        with f_left:
                            st.markdown(
                                f'<div style="font-size:12px;color:var(--text-3);">'
                                f'{n_words} kata · {min(approx_toks, max_len)} token dari maksimal {max_len}'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                        with f_right:
                            analisis = st.button("Analisis sentimen", type="primary", key="btn_analisis_teks", width="stretch")

                        tok_placeholder = st.empty()

                        def _render_tok_box(toks_list):
                            shown = toks_list[: max_len - 2]
                            chips = ['<span class="tok-chip tok-chip-special" style="animation-delay:0ms;">[CLS]</span>']
                            for i_tk, tk in enumerate(shown[:42]):
                                d_ms = min((i_tk + 1) * 28, 420)
                                chips.append(f'<span class="tok-chip" style="animation-delay:{d_ms}ms;">{html.escape(tk)}</span>')
                            if len(shown) > 42:
                                chips.append(f'<span class="tok-chip">+{len(shown) - 42}</span>')
                            chips.append(f'<span class="tok-chip tok-chip-special" style="animation-delay:{min((len(shown[:42]) + 1) * 28, 450)}ms;">[SEP]</span>')
                            tok_placeholder.markdown(
                                f'<div class="tok-box">'
                                f'  <div class="tok-title">Token yang dibaca BERT</div>'
                                f'  <div class="tok-wrap">{"".join(chips)}</div>'
                                f'  <p class="tok-note">[CLS] menandai awal kalimat dan dipakai untuk klasifikasi, [SEP] menandai akhir kalimat.</p>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

                        # Token hanya muncul SETELAH tombol Analisis sentimen ditekan untuk teks ini (persis video 00:18–00:21)
                        if has_real_toks and not analisis:
                            _render_tok_box(st.session_state["last_bert_tokens"])

                with col_out:
                    res_slot = st.empty()
                    if analisis and teks.strip():
                        res_slot.markdown(skeleton_card_html("Menganalisis ulasan dengan model BERT..."), unsafe_allow_html=True)
                        try:
                            tokenizer, model = get_text_model()
                        except MemoryError:
                            res_slot.error(
                                "Memori (RAM / virtual memory) Windows saat ini penuh sehingga model BERT (~440 MB) gagal dimuat. "
                                "Tutup sementara aplikasi berat lain (mis. Premiere Pro atau tab browser yang tidak dipakai), lalu klik Analisis sentimen lagi."
                            )
                            st.stop()
                        real_toks = tokenizer.tokenize(teks)[: max_len - 2]
                        st.session_state["last_bert_tokens_text"] = teks
                        st.session_state["last_bert_tokens"] = real_toks
                        _render_tok_box(real_toks)
                        hasil = P.predict_texts(tokenizer, model, [teks], info).iloc[0]
                        probs = {l: float(hasil[f"prob_{l}"]) for l in labels}
                        top = hasil["prediksi"]
                        indo = SENTIMEN.get(top, top)
                        add_history("Analisis Sentimen", f'"{teks[:42]}..."' if len(teks) > 42 else f'"{teks}"', indo, probs[top])
                        st.session_state["last_teks_result"] = (indo, top, probs)

                    if "last_teks_result" in st.session_state:
                        indo, top, probs = st.session_state["last_teks_result"]
                        top_color = COLORS.get(top, T["accent_blue"])
                        ordered_keys = ["negative", "neutral", "positive"]
                        bars = [
                            (SENTIMEN.get(k, k), probs.get(k, 0.0) * 100.0, COLORS.get(k, T["accent_slate"]))
                            for k in ordered_keys
                            if k in probs
                        ]
                        with res_slot.container():
                            render_result_box(
                                indo,
                                f"Keyakinan {probs[top] * 100:.1f}% · {len(labels)} kelas sentimen",
                                top_color,
                                bars,
                            )
                    else:
                        with res_slot.container(border=True, key="card_teks_empty"):
                            section_card("Hasil prediksi", "Tekan tombol Analisis sentimen di sebelah kiri untuk melihat hasil.")
                            st.markdown('<div class="empty-box">Belum ada ulasan yang dianalisis pada sesi ini.</div>', unsafe_allow_html=True)

                    with st.container(border=True, key="card_teks_quick_csv"):
                        section_card("Prediksi massal", "Unggah CSV berisi banyak ulasan sekaligus.")
                        st.file_uploader(
                            "Tarik file CSV ke sini atau pilih file",
                            type="csv",
                            key="quick_csv_teks",
                            label_visibility="collapsed",
                        )
                        st.markdown(
                            '<div style="font-size:12px;color:var(--text-3);margin-top:4px;">'
                            'Contoh tersedia: <code>contoh_teks.csv</code> (20 ulasan data test) di tab <strong>Prediksi massal (CSV)</strong>.'
                            '</div>',
                            unsafe_allow_html=True,
                        )

                    rep = info.get("report") or {}
                    f1_specs = [
                        ("Positif", float(rep.get("positive", {}).get("f1-score", 0.0)), T["accent_green"]),
                        ("Netral", float(rep.get("neutral", {}).get("f1-score", 0.0)), T["accent_slate"]),
                        ("Negatif", float(rep.get("negative", {}).get("f1-score", 0.0)), T["accent_crimson"]),
                    ]
                    f1_rows_html = []
                    for idx, (lbl_f1, sc_f1, col_f1) in enumerate(f1_specs):
                        f1_rows_html.append(
                            f'<div class="prob-row">'
                            f'  <span class="prob-name">{lbl_f1}</span>'
                            f'  <div class="bar-track"><div class="bar-fill" style="width:{sc_f1 * 100:.1f}%;background:{col_f1};animation-delay:{idx * 90}ms;"></div></div>'
                            f'  <span class="prob-val">{sc_f1:.3f}</span>'
                            f'</div>'
                        )
                    st.markdown(
                        f'<div class="ed-card d3">'
                        f'  <div class="sec-head" style="margin-bottom:10px;">'
                        f'    <div><div class="sec-title">F1-score per kelas</div>'
                        f'    <p class="sec-sub">Negatif paling sulit: datanya paling sedikit dan sering tertukar dengan netral.</p></div>'
                        f'  </div>'
                        f'  <div class="prob-list">{"".join(f1_rows_html)}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            _teks_pred_fragment()

    elif active_tab == "Prediksi massal (CSV)":
        if not READY_MAP.get("teks", False):
            model_missing("teks")
        else:
            with st.container(border=True, key="card_teks_csv_up"):
                section_card("Unggah data CSV", "Klasifikasikan banyak ulasan sekaligus dan unduh hasilnya.")
                up = st.file_uploader("Unggah file CSV yang memuat kolom teks ulasan", type="csv", key="csv_teks")
                quick_up = st.session_state.get("quick_csv_teks")
                active_up = up or quick_up
                contoh_path = P.MODEL_DIR / "teks" / "contoh_teks.csv"
                pakai_contoh = st.checkbox(
                    "Gunakan file contoh (20 ulasan dari data test)",
                    value=active_up is None,
                    disabled=not contoh_path.exists(),
                    key="chk_contoh_teks",
                )
                df_in = pd.read_csv(active_up) if active_up else (read_sample_csv(str(contoh_path)) if pakai_contoh and contoh_path.exists() else None)
                if df_in is not None:
                    text_cols = [c for c in df_in.columns if df_in[c].dtype == object] or list(df_in.columns)
                    c_a, c_b = st.columns(2)
                    with c_a:
                        kolom = st.selectbox("Pilih kolom teks", text_cols, key="sel_kolom_teks")
                    with c_b:
                        maks = st.slider(
                            "Jumlah baris yang diproses",
                            1,
                            min(len(df_in), 1000),
                            min(len(df_in), 100),
                            key="sld_maks_teks",
                        )
                    proses = st.button("Proses semua", type="primary", key="btn_proses_csv_teks")
                else:
                    proses = False

            if df_in is not None and proses:
                tokenizer, model = get_text_model()
                with st.spinner(f"Menganalisis {maks} ulasan..."):
                    out = P.predict_texts(tokenizer, model, df_in[kolom].head(maks).tolist(), info)
                top_mode = SENTIMEN.get(out["prediksi"].mode()[0], out["prediksi"].mode()[0])
                add_history("Analisis Sentimen (CSV)", f"{maks} baris", top_mode, out["keyakinan"].mean())

                total_u = len(out)
                pct_pos = (out["prediksi"] == "positive").mean() * 100
                pct_neu = (out["prediksi"] == "neutral").mean() * 100
                pct_neg = (out["prediksi"] == "negative").mean() * 100
                st.markdown(
                    f'<div class="perf-kpi-grid">'
                    f'  <div class="perf-kpi d1"><div class="perf-kpi-lbl">Total ulasan</div><div class="perf-kpi-val">{total_u}</div><div class="perf-kpi-sub">baris diproses</div></div>'
                    f'  <div class="perf-kpi d2"><div class="perf-kpi-lbl">Positif</div><div class="perf-kpi-val">{pct_pos:.1f}%</div><div class="perf-kpi-sub">{int((out["prediksi"] == "positive").sum())} ulasan</div></div>'
                    f'  <div class="perf-kpi d3"><div class="perf-kpi-lbl">Netral</div><div class="perf-kpi-val">{pct_neu:.1f}%</div><div class="perf-kpi-sub">{int((out["prediksi"] == "neutral").sum())} ulasan</div></div>'
                    f'  <div class="perf-kpi d4"><div class="perf-kpi-lbl">Negatif</div><div class="perf-kpi-val">{pct_neg:.1f}%</div><div class="perf-kpi-sub">{int((out["prediksi"] == "negative").sum())} ulasan</div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                c1, c2 = st.columns([1, 1.85], gap="medium")
                with c1:
                    with st.container(border=True, key="card_teks_csv_pie"):
                        section_card("Distribusi sentimen", f"Proporsi dari {total_u} ulasan.")
                        dist = out["prediksi"].value_counts().reindex(labels).fillna(0)
                        fig = px.pie(
                            names=[SENTIMEN.get(x, x) for x in dist.index],
                            values=dist.values,
                            hole=0.55,
                            color=dist.index,
                            color_discrete_map=COLORS,
                        )
                        style_plotly(fig, height=295, margin=dict(l=8, r=8, t=8, b=8), legend=dict(orientation="h", y=-0.14, x=0.5, xanchor="center"))
                        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                with c2:
                    with st.container(border=True, key="card_teks_csv_tbl"):
                        section_card("Tabel hasil prediksi", "Skor probabilitas per kelas untuk setiap ulasan.")
                        st.dataframe(out.round(3), width="stretch", hide_index=True, height=295)
                st.download_button(
                    "Unduh hasil CSV",
                    out.to_csv(index=False).encode(),
                    "hasil_sentimen.csv",
                    "text/csv",
                    type="primary",
                    key="dl_csv_teks",
                )

    else:
        render_performance(info, labels, "teks", label_map=SENTIMEN)


# ============================================================
# HALAMAN 4 — PREDIKSI PENDAPATAN
# ============================================================
elif page == PAGES[3]:
    info = get_info("tabular")
    acc_txt = f"{float(info['test_accuracy']) * 100:.1f}%" if info.get("test_accuracy") is not None else "—"
    n_feat = len(info.get("feature_importance", {})) or 14

    page_header(
        "Dashboard / Prediksi Pendapatan",
        "Prediksi pendapatan",
        "TabNet dengan self-supervised pretraining untuk memprediksi pendapatan tahunan di atas 50K.",
        pills=[("Model", "TabNet"), ("Fitur", f"{n_feat} kolom"), ("Akurasi", acc_txt)],
    )
    active_tab = render_tab_bar(["Prediksi", "Prediksi massal (CSV)", "Performa model"], "tab_tabular")

    if active_tab == "Prediksi":
        if not READY_MAP.get("tabular", False):
            model_missing("tabular")
        else:
            @st.fragment
            def _tabular_pred_fragment():
                opts = info.get("category_options") or {}
                if not opts:
                    _, prep_opts = get_tabular_model()
                    opts = {
                        c: [x for x in prep_opts["encoders"][c].classes_ if x != "Unknown"]
                        for c in prep_opts["cat_cols"]
                    }
                stats = info.get("numeric_stats", {})
                edu_map = info.get("education_to_num", {})

                def opt(col, label_disp, default):
                    o = opts.get(col, [default])
                    return st.selectbox(label_disp, o, index=o.index(default) if default in o else 0, key=f"tab_sel_{col}")

                def med(col, d):
                    return int(stats.get(col, {}).get("median", d))

                default_fnlwgt = med("fnlwgt", 178100)
                default_race = "White" if "White" in opts.get("race", ["White"]) else opts.get("race", ["White"])[0]

                with st.form("form_tabular"):
                    with st.container(key="tab_row_form"):
                        c1, c2, c3 = st.columns(3, gap="medium")
                        with c1:
                            with st.container(border=True, height="stretch", key="card_tab_diri"):
                                section_card("Data diri", "Usia dan demografi.")
                                age = st.slider("Umur (tahun)", 17, 90, med("age", 37), key="tab_age")
                                gender = opt("gender", "Jenis kelamin", "Male")
                                marital = opt("marital-status", "Status pernikahan", "Married-civ-spouse")
                                relationship = opt("relationship", "Hubungan keluarga", "Husband")
                        with c2:
                            with st.container(border=True, height="stretch", key="card_tab_kerja"):
                                section_card("Pendidikan dan pekerjaan", "Latar pendidikan dan jam kerja.")
                                education = opt("education", "Pendidikan", "Bachelors")
                                workclass = opt("workclass", "Kelas pekerjaan", "Private")
                                occupation = opt("occupation", "Pekerjaan", "Prof-specialty")
                                hours = st.slider("Jam kerja per minggu", 1, 99, med("hours-per-week", 40), key="tab_hours")
                        with c3:
                            with st.container(border=True, height="stretch", key="card_tab_uang"):
                                section_card("Keuangan dan lainnya", "Modal dan data sensus.")
                                gain = st.number_input("Capital gain", 0, 100000, 0, step=500, key="tab_gain")
                                loss = st.number_input("Capital loss", 0, 5000, 0, step=100, key="tab_loss")
                                native = opt("native-country", "Negara asal", "United-States")
                                edu_num = edu_map.get(education, 13)
                                st.markdown(
                                    f'<div class="tab-auto-box">'
                                    f'  <div class="tab-auto-lbl">Nilai default sensus</div>'
                                    f'  <div class="tab-auto-val">'
                                    f'    <span class="tab-auto-item">Ras: <strong>{html.escape(default_race)}</strong></span>'
                                    f'    <span class="tab-auto-item">fnlwgt: <strong>{_format_int_id(default_fnlwgt)}</strong></span>'
                                    f'    <span class="tab-auto-item">educational-num: <strong>{edu_num}</strong></span>'
                                    f'  </div>'
                                    f'  <div class="tab-auto-note">Diisi otomatis mengikuti nilai median &amp; mayoritas dataset Adult Income.</div>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )

                    with st.container(key="tab_submit_wrap"):
                        kirim = st.form_submit_button("Prediksi pendapatan", type="primary")

                with st.container(key="tab_row_res"):
                    r1, r2, r3 = st.columns(3, gap="medium")
                    with r1:
                        gauge_slot = st.empty()
                    with r2:
                        res_slot = st.empty()
                    with r3:
                        fi_dict = info.get("feature_importance") or {}
                        top_fi = sorted(fi_dict.items(), key=lambda x: float(x[1]), reverse=True)[:6]
                        max_fi = max((float(v) for _, v in top_fi), default=1.0) or 1.0
                        fi_rows = []
                        for idx, (fname, fval) in enumerate(top_fi):
                            w_pct = max(4.0, (float(fval) / max_fi) * 100.0)
                            fi_rows.append(
                                f'<div class="prob-row prob-row-wide">'
                                f'  <span class="prob-name">{html.escape(str(fname))}</span>'
                                f'  <div class="bar-track"><div class="bar-fill" style="width:{w_pct:.1f}%;background:{T["accent_blue"]};animation-delay:{idx * 70}ms;"></div></div>'
                                f'  <span class="prob-val">{float(fval):.2f}</span>'
                                f'</div>'
                            )
                        st.markdown(
                            f'<div class="ed-card d3 tab-eq-card">'
                            f'  <div class="sec-head" style="margin-bottom:12px;">'
                            f'    <div><div class="sec-title">Fitur paling berpengaruh</div>'
                            f'    <p class="sec-sub">Feature importance TabNet (attention).</p></div>'
                            f'  </div>'
                            f'  <div class="prob-list">{"".join(fi_rows)}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                    def _gauge_card_html(inner_html: str) -> str:
                        return (
                            f'<div class="ed-card d1 tab-eq-card">'
                            f'  <div class="sec-head" style="margin-bottom:8px;">'
                            f'    <div><div class="sec-title">Peluang pendapatan</div>'
                            f'    <p class="sec-sub">Garis tegak menandai batas keputusan 50%.</p></div>'
                            f'  </div>'
                            f'  <div class="tab-eq-body">{inner_html}</div>'
                            f'</div>'
                        )

                    if kirim:
                        res_slot.markdown(
                            skeleton_card_html("Menghitung probabilitas dengan model TabNet...", extra_cls="tab-eq-card"),
                            unsafe_allow_html=True,
                        )
                        row = pd.DataFrame([{
                            "age": age, "workclass": workclass, "fnlwgt": default_fnlwgt, "education": education,
                            "educational-num": edu_num, "marital-status": marital, "occupation": occupation,
                            "relationship": relationship, "race": default_race, "gender": gender, "capital-gain": gain,
                            "capital-loss": loss, "hours-per-week": hours, "native-country": native,
                        }])
                        clf, prep = get_tabular_model()
                        p_val = float(P.predict_tabular(clf, prep, row)[0])
                        lbl_short = ">50K" if p_val >= 0.5 else "<=50K"
                        add_history("Prediksi Pendapatan", f"{age} th, {education}, {occupation}", lbl_short, max(p_val, 1.0 - p_val))
                        st.session_state["last_tab_prob"] = p_val
                        st.session_state["last_tab_profile"] = {
                            "age": age,
                            "education": education,
                            "occupation": occupation,
                            "hours": hours,
                            "marital": marital,
                        }

                    last_p = st.session_state.get("last_tab_prob")
                    if last_p is not None:
                        gauge_slot.markdown(_gauge_card_html(svg_gauge_html(last_p)), unsafe_allow_html=True)
                        is_hi = last_p >= 0.5
                        res_lbl = "Di atas 50K" if is_hi else "50K ke bawah"
                        conf = last_p if is_hi else (1.0 - last_p)
                        top_col = T["accent_green"] if is_hi else T["accent_slate"]

                        margin_pp = (last_p - 0.5) * 100.0
                        margin_lbl = (
                            f"+{margin_pp:.1f}% di atas batas 50%"
                            if margin_pp >= 0
                            else f"{margin_pp:.1f}% di bawah batas 50%"
                        )
                        if conf >= 0.80:
                            tier_cls, tier_lbl = "res-tier-high", "Keyakinan tinggi"
                        elif conf >= 0.60:
                            tier_cls, tier_lbl = "res-tier-mid", "Keyakinan sedang"
                        else:
                            tier_cls, tier_lbl = "res-tier-low", "Keyakinan tipis"

                        prof = st.session_state.get("last_tab_profile") or {
                            "age": age,
                            "education": education,
                            "occupation": occupation,
                            "hours": hours,
                            "marital": marital,
                        }
                        prof_items = [
                            f"{prof['age']} th",
                            str(prof["education"]),
                            str(prof["occupation"]),
                            f"{prof['hours']} jam/mgg",
                        ]
                        chips_html = "".join(
                            f'<span class="res-prof-chip">{html.escape(item)}</span>'
                            for item in prof_items
                        )
                        mid_insight_html = (
                            f'<div class="res-insight-box">'
                            f'  <div class="res-insight-top">'
                            f'    <span class="res-tier-pill {tier_cls}">{tier_lbl}</span>'
                            f'    <span class="res-margin-txt">{html.escape(margin_lbl)}</span>'
                            f'  </div>'
                            f'  <div>'
                            f'    <div class="res-prof-lbl">Profil yang diuji</div>'
                            f'    <div class="res-prof-chips" style="margin-top:5px;">{chips_html}</div>'
                            f'  </div>'
                            f'</div>'
                        )
                        res_slot.markdown(
                            result_box_html(
                                res_lbl,
                                f"Keyakinan {conf * 100:.1f}% · klasifikasi biner",
                                top_col,
                                [
                                    ("> 50K", last_p * 100.0, T["accent_green"]),
                                    ("≤ 50K", (1.0 - last_p) * 100.0, T["accent_slate"]),
                                ],
                                extra_cls="tab-eq-card",
                                middle_html=mid_insight_html,
                            ),
                            unsafe_allow_html=True,
                        )
                    else:
                        gauge_slot.markdown(
                            _gauge_card_html('<div class="empty-box">Klik <strong>Prediksi pendapatan</strong> untuk melihat peluang.</div>'),
                            unsafe_allow_html=True,
                        )
                        res_slot.markdown(
                            '<div class="ed-card d2 tab-eq-card">'
                            '  <div class="sec-head" style="margin-bottom:8px;">'
                            '    <div><div class="sec-title">Hasil prediksi</div>'
                            '    <p class="sec-sub">Klasifikasi biner pendapatan tahunan.</p></div>'
                            '  </div>'
                            '  <div class="tab-eq-body"><div class="empty-box">Belum ada prediksi pada sesi ini.</div></div>'
                            '</div>',
                            unsafe_allow_html=True,
                        )

            _tabular_pred_fragment()

    elif active_tab == "Prediksi massal (CSV)":
        if not READY_MAP.get("tabular", False):
            model_missing("tabular")
        else:
            default_tab_features = [
                "age", "workclass", "fnlwgt", "education", "educational-num",
                "marital-status", "occupation", "relationship", "race", "gender",
                "capital-gain", "capital-loss", "hours-per-week", "native-country",
            ]
            req_features = list(info.get("feature_importance", {}).keys()) or default_tab_features
            with st.container(border=True, key="card_tab_csv_up"):
                section_card("Unggah data CSV tabular", "Kolom wajib: " + ", ".join(req_features))
                up = st.file_uploader("Unggah file CSV data tabular", type="csv", key="csv_tab")
                contoh_path = P.MODEL_DIR / "tabular" / "contoh_tabular.csv"
                pakai = st.checkbox(
                    "Gunakan file contoh (20 baris dari dataset)",
                    value=up is None,
                    disabled=not contoh_path.exists(),
                    key="chk_contoh_tab",
                )
                df_in = pd.read_csv(up) if up else (read_sample_csv(str(contoh_path)) if pakai and contoh_path.exists() else None)
                proses_tab = st.button("Proses semua", type="primary", disabled=df_in is None, key="btn_proses_csv_tab")

            if df_in is not None and proses_tab:
                clf, prep = get_tabular_model()
                try:
                    prob = P.predict_tabular(clf, prep, df_in)
                except ValueError as e:
                    st.error(str(e))
                else:
                    out = df_in.copy()
                    out["prob_>50K"] = prob.round(3)
                    out["prediksi"] = np.where(prob >= 0.5, ">50K", "<=50K")
                    n_hi = int((prob >= 0.5).sum())
                    st.markdown(
                        f'<div class="perf-kpi-grid" style="grid-template-columns:repeat(3,minmax(0,1fr));">'
                        f'  <div class="perf-kpi d1"><div class="perf-kpi-lbl">Jumlah data</div><div class="perf-kpi-val">{len(out)}</div><div class="perf-kpi-sub">baris diproses</div></div>'
                        f'  <div class="perf-kpi d2"><div class="perf-kpi-lbl">Diprediksi &gt; 50K</div><div class="perf-kpi-val">{n_hi}</div><div class="perf-kpi-sub">{(n_hi / max(len(out), 1)) * 100:.1f}% dari total</div></div>'
                        f'  <div class="perf-kpi d3"><div class="perf-kpi-lbl">Rata-rata peluang &gt; 50K</div><div class="perf-kpi-val">{prob.mean() * 100:.1f}%</div><div class="perf-kpi-sub">seluruh baris data</div></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    with st.container(border=True, key="card_tab_csv_hist"):
                        section_card("Distribusi probabilitas", "Sebaran nilai peluang kelas > 50K pada data uji.")
                        fig = px.histogram(
                            out, x="prob_>50K", nbins=20, color="prediksi",
                            color_discrete_map={">50K": T["accent_green"], "<=50K": T["accent_slate"]},
                            labels={"prob_>50K": "Probabilitas > 50K", "count": "Jumlah", "prediksi": "Prediksi"},
                        )
                        style_plotly(fig, height=270, margin=dict(l=8, r=8, t=8, b=8), legend=dict(orientation="h", y=-0.24, x=0.5, xanchor="center"))
                        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

                    with st.container(border=True, key="card_tab_csv_tbl"):
                        section_card("Tabel hasil prediksi", "Data lengkap beserta probabilitas dan label kelas.")
                        st.dataframe(out, width="stretch", hide_index=True)
                        st.download_button(
                            "Unduh hasil CSV",
                            out.to_csv(index=False).encode(),
                            "hasil_tabular.csv",
                            "text/csv",
                            type="primary",
                            key="dl_csv_tab",
                        )

    else:
        render_performance(info, info.get("target_names", ["<=50K", ">50K"]), "tabular")


# ============================================================
# HALAMAN 5 — MODEL EKSTRA: ANGKA
# ============================================================
elif page == PAGES[4]:
    info = get_info("digit")
    acc_txt = f"{float(info['test_accuracy']) * 100:.1f}%" if info.get("test_accuracy") is not None else "—"

    page_header(
        "Dashboard / Angka (ekstra)",
        "Pengenalan angka tulisan tangan",
        "Model ekstra di luar Modul 5: CNN dari nol dengan dataset MNIST, juga tersedia sebagai web Flask.",
        pills=[("Model", "CNN"), ("Dataset", "MNIST"), ("Akurasi", acc_txt)],
    )

    st.markdown(
        f'<div class="flask-bar">'
        f'  <div>'
        f'    <div class="flask-bar-t">Versi web Flask</div>'
        f'    <div class="flask-bar-d">Gambar angka langsung dengan mouse di kanvas. Jalankan <code>python -m pdm run flask</code> lalu buka <code>localhost:5000</code>.</div>'
        f'  </div>'
        f'  <a class="flask-btn" href="http://localhost:5000" target="_blank" rel="noopener noreferrer">'
        f'    {SVG_ICONS["ext"]}<span>Buka web Flask</span>'
        f'  </a>'
        f'</div>',
        unsafe_allow_html=True,
    )

    active_tab = render_tab_bar(["Prediksi", "Performa model"], "tab_digit")

    if active_tab == "Prediksi":
        if not READY_MAP.get("digit", False):
            model_missing("digit")
        else:
            @st.fragment
            def _digit_pred_fragment():
                with st.container(border=True, key="card_digit_up"):
                    section_card("Masukan citra angka", "Pilih contoh angka tulisan tangan (0–9) atau unggah foto angka Anda sendiri.")
                    sumber_digit = st.radio(
                        "Sumber citra angka",
                        ["Contoh angka (0–9)", "Unggah gambar"],
                        horizontal=True,
                        key="digit_sumber",
                        label_visibility="collapsed",
                    )
                    img, nama_digit = None, None
                    if sumber_digit == "Contoh angka (0–9)":
                        def _pick_digit(num_val: int):
                            st.session_state["digit_sample_pick"] = num_val

                        d_cols = st.columns(10, gap="small")
                        selected_d = st.session_state.get("digit_sample_pick")
                        for d_num in range(10):
                            with d_cols[d_num]:
                                st.button(
                                    str(d_num),
                                    key=f"btn_sample_digit_{d_num}",
                                    type="primary" if selected_d == d_num else "secondary",
                                    width="stretch",
                                    on_click=_pick_digit,
                                    args=(d_num,),
                                )
                        if selected_d is not None:
                            img = make_sample_digit_image(selected_d)
                            nama_digit = f"contoh_angka_{selected_d}.png"
                    else:
                        up = st.file_uploader(
                            "Unggah gambar satu angka tulisan tangan (PNG/JPG)",
                            type=["png", "jpg", "jpeg"],
                            key="digit_up",
                            label_visibility="collapsed",
                        )
                        if up:
                            img, nama_digit = Image.open(up), up.name

                with st.container(key="digit_row_main"):
                    c1, c2, c3 = st.columns([1.0, 1.0, 1.12], gap="medium")
                    if img is not None:
                        d_hash = hashlib.md5(img.tobytes()).hexdigest()
                        d_cache = st.session_state.setdefault("digit_pred_cache", {})
                        if d_hash in d_cache:
                            prob, arr = d_cache[d_hash]
                        else:
                            d_skel = st.empty()
                            if not _is_model_warm("digit"):
                                d_skel.markdown(skeleton_card_html("Memuat model CNN angka dan memprediksi..."), unsafe_allow_html=True)
                            model = get_digit_model()
                            prob, arr = P.predict_digit(model, img)
                            d_skel.empty()
                            d_cache[d_hash] = (prob, arr)
                        if prob is None:
                            st.warning("Gambar terdeteksi kosong. Silakan unggah gambar angka yang jelas.")
                        else:
                            top = int(prob.argmax())
                            add_key_d = f"{nama_digit}_{top}_{prob[top]:.4f}"
                            if st.session_state.get("last_digit_key") != add_key_d:
                                st.session_state["last_digit_key"] = add_key_d
                                add_history("Angka (ekstra)", nama_digit, f"Angka {top}", prob[top])
                            top3_idx = np.argsort(prob)[::-1][:3]
                            top3_bars = [
                                (f"Angka {int(i)}", float(prob[i]) * 100.0, T["accent_blue"] if int(i) == top else T["accent_slate"])
                                for i in top3_idx
                            ]
                            with c1:
                                with st.container(border=True, height="stretch", key="card_digit_orig"):
                                    section_card("Gambar asli", f"{nama_digit} · tulisan tangan")
                                    st.image(img, width="stretch")
                            with c2:
                                with st.container(border=True, height="stretch", key="card_digit_28"):
                                    section_card("Yang dilihat model", "Format 28 × 28 piksel (grayscale terpusat).")
                                    st.image(
                                        Image.fromarray((arr * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST),
                                        width="stretch",
                                    )
                            with c3:
                                render_result_box(
                                    f"Angka {top}",
                                    f"Keyakinan {float(prob[top]) * 100:.1f}% · tiga tebakan teratas",
                                    T["accent_blue"],
                                    top3_bars,
                                )
                                st.markdown(
                                    '<div class="ed-card d2" style="margin-top:14px;">'
                                    '  <div class="sec-title" style="margin-bottom:4px;">Tips agar akurat</div>'
                                    '  <p class="sec-sub" style="margin:0;">Tulis satu angka besar di tengah kertas putih dengan spidol tebal. Model hanya mengenal angka 0 sampai 9.</p>'
                                    '</div>',
                                    unsafe_allow_html=True,
                                )
                    else:
                        with c1:
                            with st.container(border=True, height="stretch", key="card_digit_orig_empty"):
                                section_card("Gambar asli", "Pratinjau citra masukan.")
                                st.markdown(
                                    f'<div class="digit-placeholder">'
                                    f'  <div class="digit-ph-icon">{SVG_ICONS["citra"]}</div>'
                                    f'  <div>Pilih salah satu tombol <strong>0–9</strong> di atas atau unggah foto angka.</div>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                        with c2:
                            with st.container(border=True, height="stretch", key="card_digit_28_empty"):
                                section_card("Yang dilihat model", "Format 28 × 28 piksel (grayscale terpusat).")
                                st.markdown(
                                    f'<div class="digit-placeholder digit-placeholder-dark">'
                                    f'  <div class="digit-ph-icon">{SVG_ICONS["digit"]}</div>'
                                    f'  <div>Pratinjau piksel <strong>28 × 28</strong> hasil preprocessing akan tampil di sini.</div>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                        with c3:
                            with st.container(border=True, height="stretch", key="card_digit_res_empty"):
                                section_card("Hasil prediksi", "Tiga tebakan teratas model CNN.")
                                st.markdown(
                                    '<div class="empty-box" style="margin:auto 0;">Klik salah satu contoh angka di atas untuk melihat hasil klasifikasi secara instan.</div>',
                                    unsafe_allow_html=True,
                                )
                            st.markdown(
                                '<div class="ed-card d2" style="margin-top:14px;">'
                                '  <div class="sec-title" style="margin-bottom:4px;">Tips agar akurat</div>'
                                '  <p class="sec-sub" style="margin:0;">Tulis satu angka besar di tengah kertas putih dengan spidol tebal. Model hanya mengenal angka 0 sampai 9.</p>'
                                '</div>',
                                unsafe_allow_html=True,
                            )

                prep_steps = [
                    ("Langkah 1", "Ubah ke grayscale"),
                    ("Langkah 2", "Balik warna latar"),
                    ("Langkah 3", "Potong ke kotak angka"),
                    ("Langkah 4", "Perkecil ke 20 × 20"),
                    ("Langkah 5", "Tengahkan di 28 × 28"),
                ]
                prep_html = "".join(
                    f'<div class="prep-step d{idx + 1}"><div class="prep-step-k">{k}</div><div class="prep-step-v">{v}</div></div>'
                    for idx, (k, v) in enumerate(prep_steps)
                )
                st.markdown(
                    f'<div class="ed-card prep-scroll-card" style="margin-top:14px;">'
                    f'  <div class="sec-head" style="margin-bottom:4px;">'
                    f'    <div><div class="sec-title">Alur preprocessing</div>'
                    f'    <p class="sec-sub">Disamakan dengan format data MNIST saat training.</p></div>'
                    f'  </div>'
                    f'  <div class="prep-grid">{prep_html}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            _digit_pred_fragment()

    else:
        render_performance(info, info.get("class_names", [str(i) for i in range(10)]), "digit")


# ============================================================
# HALAMAN 6 — TENTANG
# ============================================================
else:
    page_header(
        "Dashboard / Tentang",
        "Tentang dashboard",
        "Identitas pembuat, spesifikasi arsitektur, tumpukan teknologi, dan daftar keempat model terlatih Modul 5 & Modul 6.",
        pills=[("Praktikum", "Modul 6"), ("Runtime", "Python 3.10 · PDM"), ("Total", "4 Model")],
    )

    profile_b64 = _load_profile_photo_b64()
    photo_html = (
        f'<div class="profile-photo-wrap">'
        f'  <img class="profile-photo" src="data:image/jpeg;base64,{profile_b64}" alt="{html.escape(STUDENT_NAME)}">'
        f'</div>'
        if profile_b64
        else ""
    )
    nim_display = STUDENT_NIM.replace("NIM ", "").strip()
    gh_short = STUDENT_GITHUB.replace("https://github.com/", "")
    about_accs = [
        float(get_info(k)["test_accuracy"]) * 100.0
        for k in ("citra", "teks", "tabular", "digit")
        if get_info(k).get("test_accuracy") is not None
    ]
    avg_acc_val = (sum(about_accs) / len(about_accs)) if about_accs else 0.0
    ready_n = sum(1 for k in ("citra", "teks", "tabular", "digit") if READY_MAP.get(k, False))
    ico_campus = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>'
    ico_mail = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="4" width="20" height="16" rx="2"/><path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"/></svg>'
    ico_gh = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M15 22v-4a4.8 4.8 0 0 0-1-3.5c3 0 6-2 6-5.5.08-1.25-.27-2.48-1-3.5.28-1.15.28-2.35 0-3.5 0 0-1 0-3 1.5-2.64-.5-5.36-.5-8 0C6 2 5 2 5 2c-.3 1.15-.3 2.35 0 3.5A5.403 5.403 0 0 0 4 9c0 3.5 3 5.5 6 5.5-.39.49-.68 1.05-.85 1.65-.17.6-.22 1.23-.15 1.85v4"/><path d="M9 18c-4.51 2-5-2-7-2"/></svg>'
    st.markdown(
        f'<div class="profile-shell"><div class="ed-card profile-card">'
        f'  {photo_html}'
        f'  <div class="profile-info">'
        f'    <div class="profile-eyebrow"><span class="profile-eyebrow-dot"></span>Pengembang Dashboard · Praktikum Modul 6</div>'
        f'    <div class="profile-head-row">'
        f'      <h2 class="profile-name">{html.escape(STUDENT_NAME)}</h2>'
        f'      <span class="profile-nim-tag">NIM {html.escape(nim_display)}</span>'
        f'    </div>'
        f'    <p class="profile-bio">Mahasiswa Informatika {html.escape(STUDENT_INSTITUTION)} — merancang deployment tiga model Modul 5 (MobileNetV2, BERT, TabNet) dan satu model ekstra CNN MNIST dalam antarmuka Streamlit &amp; Flask.</p>'
        f'    <div class="profile-pill-row">'
        f'      <span class="profile-chip">{ico_campus}<span>{html.escape(STUDENT_INSTITUTION)}</span></span>'
        f'      <span class="profile-chip">{ico_mail}<span>{html.escape(STUDENT_EMAIL)}</span></span>'
        f'      <a class="profile-chip profile-chip-link" href="{html.escape(STUDENT_GITHUB)}" target="_blank" rel="noopener noreferrer">{ico_gh}<span>{html.escape(gh_short)}</span></a>'
        f'    </div>'
        f'  </div>'
        f'  <div class="profile-stats">'
        f'    <div class="profile-stat-box">'
        f'      <div class="profile-stat-val">{ready_n}<span>/4</span></div>'
        f'      <div class="profile-stat-lbl">Model siap</div>'
        f'      <div class="profile-stat-sub">Citra · Teks · Tabular · CNN</div>'
        f'    </div>'
        f'    <div class="profile-stat-box">'
        f'      <div class="profile-stat-val">{avg_acc_val:.1f}<span>%</span></div>'
        f'      <div class="profile-stat-lbl">Rata-rata akurasi</div>'
        f'      <div class="profile-stat-sub">Evaluasi 4 data test</div>'
        f'    </div>'
        f'    <div class="profile-stat-box">'
        f'      <div class="profile-stat-val">2<span> app</span></div>'
        f'      <div class="profile-stat-lbl">Antarmuka</div>'
        f'      <div class="profile-stat-sub">Streamlit &amp; Flask API</div>'
        f'    </div>'
        f'  </div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    tech_items = [
        ("Streamlit", "Antarmuka dashboard interaktif untuk inferensi & evaluasi model."),
        ("Flask", "Server web ringan dan REST API /api/predict untuk kanvas angka."),
        ("TensorFlow / Keras", "Inferensi klasifikasi citra MobileNetV2 dan CNN MNIST."),
        ("Transformers", "Tokenizer dan model fine-tuning BERT analisis sentimen."),
        ("PyTorch TabNet", "Arsitektur deep learning tabular dengan pretraining self-supervised."),
        ("scikit-learn", "Preprocessing fitur (LabelEncoder, StandardScaler) & metrik evaluasi."),
        ("Plotly", "Visualisasi kurva pelatihan per epoch & distribusi probabilitas."),
        ("PDM", "Manajemen dependensi proyek Python 3.10 yang terisolasi."),
    ]
    tech_html = "".join(
        f'<div class="tech-card" style="animation-delay:{idx * 22}ms;"><div class="tech-name">{html.escape(n)}</div><p class="tech-desc">{html.escape(d)}</p></div>'
        for idx, (n, d) in enumerate(tech_items)
    )
    st.markdown(f'<div class="tech-grid">{tech_html}</div>', unsafe_allow_html=True)

    with st.container(border=True, key="card_about_models"):
        section_card("Daftar model terintegrasi", "Empat model yang dilatih di Google Colab dan dimuat tanpa training ulang.")
        st.markdown(
            '<div class="ed-table-wrap"><table class="ed-table">'
            '<thead><tr><th>Model</th><th>Dataset</th><th>Algoritma</th><th>Artefak dimuat</th></tr></thead>'
            '<tbody>'
            '<tr><td style="font-weight:500;">Klasifikasi Citra</td><td class="ed-muted">Rock-Paper-Scissors</td><td>MobileNetV2 transfer learning</td><td class="ed-mono">model_citra.keras</td></tr>'
            '<tr><td style="font-weight:500;">Analisis Sentimen</td><td class="ed-muted">Ulasan Produk (EN)</td><td>BERT fine-tuning</td><td class="ed-mono">tf_model.h5 + tokenizer</td></tr>'
            '<tr><td style="font-weight:500;">Prediksi Pendapatan</td><td class="ed-muted">Adult Income Census</td><td>TabNet + pretraining</td><td class="ed-mono">model_tabular.zip + .pkl</td></tr>'
            '<tr><td style="font-weight:500;">Angka (ekstra)</td><td class="ed-muted">MNIST (70.000 citra)</td><td>CNN dari nol</td><td class="ed-mono">model_digit.keras</td></tr>'
            '</tbody></table></div>',
            unsafe_allow_html=True,
        )

    with st.container(border=True, key="card_about_tree"):
        section_card("Struktur direktori proyek", "Susunan berkas utama pada repositori dashboard-modul6.")
        st.code(
            """dashboard-modul6/
├── pyproject.toml           <- daftar dependensi proyek (PDM)
├── .streamlit/
│   └── config.toml          <- konfigurasi tema Obsidian Dark Streamlit
├── src/
│   ├── app.py               <- tampilan dashboard Streamlit (Obsidian + Light Mode)
│   └── predictors.py        <- pemuatan model, preprocessing, dan inferensi
├── flask_app/
│   ├── app.py               <- server Flask dan REST API /api/predict
│   └── templates/index.html <- antarmuka web kanvas gambar angka
├── models/
│   └── citra/  teks/  tabular/  digit/   <- model hasil ekspor Colab
└── notebooks/               <- notebook pelatihan (Modul 5 + model ekstra)""",
            language="text",
        )

# Footer sidebar
st.sidebar.markdown(
    f'<div class="sb-footer">'
    f'  <div class="sb-footer-name">{html.escape(STUDENT_NAME)}</div>'
    f'  <div>{html.escape(STUDENT_NIM)}</div>'
    f'</div>',
    unsafe_allow_html=True,
)
