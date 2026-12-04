"""
Generate a 1st-grader-friendly HD Vietnamese Explainer Video for LiemWhisper
=============================================================================
Produces ``Liem/LiemWhisper/paper/LiemWhisper_ELI6_Explainer_VN.mp4`` (1280x720,
24 fps, H.264 + AAC 48kHz stereo) covering the entire LiemWhisper architecture,
Stage 1-3 pipeline, benchmarks, tools, and Q3 journal upgrades in playful
storytelling Vietnamese suitable for a 6-7 year old while staying 100% faithful
to verified project metrics.
"""

import asyncio
import math
import os
import shutil
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import av
import edge_tts
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Paths & Typography
# ---------------------------------------------------------------------------
THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parent.parent
ASSET_DIR = THIS_FILE.parent / "video_assets"
AUDIO_CACHE_DIR = ASSET_DIR / "audio"
OUT_VIDEO_REPO = REPO_ROOT / "paper" / "LiemWhisper_ELI6_Explainer_VN.mp4"
OUT_VIDEO_ARTIFACT = Path(
    r"C:\Users\ACER\.gemini\antigravity\brain\e6b9cf3f-bc53-4023-9a88-8420f2b77c3f\LiemWhisper_ELI6_Explainer_VN.mp4"
)

WIDTH, HEIGHT = 1280, 720
FPS = 24
SAMPLE_RATE = 48000
CROSSFADE_FRAMES = 10  # 0.42s smooth transition

FONT_BOLD_PATH = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_REG_PATH = r"C:\Windows\Fonts\segoeui.ttf"
if not os.path.exists(FONT_BOLD_PATH):
    FONT_BOLD_PATH = r"C:\Windows\Fonts\arialbd.ttf"
if not os.path.exists(FONT_REG_PATH):
    FONT_REG_PATH = r"C:\Windows\Fonts\arial.ttf"


def get_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD_PATH if bold else FONT_REG_PATH
    return ImageFont.truetype(path, size)


# Color Palette (Okabe-Ito + Warm Daylight Picture Book)
C_BG = (255, 253, 246)
C_BG_ACCENT = (239, 246, 255)
C_BG_WARM = (254, 243, 199)
C_HEADER_DARK = (30, 64, 175)
C_HEADER_LIGHT = (37, 99, 235)
C_INK = (15, 23, 42)
C_MUTED = (71, 85, 105)
C_WHITE = (255, 255, 255)
C_CARD_BORDER = (203, 213, 225)
C_BLUE = (37, 99, 235)
C_BLUE_SOFT = (219, 234, 254)
C_EMERALD = (5, 150, 105)
C_EMERALD_SOFT = (209, 250, 229)
C_AMBER = (217, 119, 6)
C_AMBER_GOLD = (245, 158, 11)
C_AMBER_SOFT = (254, 243, 199)
C_RED = (220, 38, 38)
C_RED_SOFT = (254, 226, 226)
C_PURPLE = (124, 58, 237)
C_PURPLE_SOFT = (237, 233, 254)
C_TEAL = (13, 148, 136)
C_TEAL_SOFT = (204, 251, 241)
C_SUB_BG = (15, 23, 42)


# ---------------------------------------------------------------------------
# Easing & Drawing Utilities
# ---------------------------------------------------------------------------
def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def ease_out(t: float) -> float:
    u = 1.0 - clamp01(t)
    return 1.0 - u * u * u


def smooth_step(t: float, start: float, end: float) -> float:
    if end <= start:
        return 1.0
    return ease_out((t - start) / (end - start))


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> List[str]:
    words = text.split()
    if not words:
        return [""]
    lines: List[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bbox = draw.textbbox((0, 0), cand, font=font)
        if (bbox[2] - bbox[0]) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def draw_text_block(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
    max_w: int,
    line_gap: int = 4,
    align: str = "left",
    center_w: int = 0,
) -> int:
    lines = wrap_text(draw, text, font, max_w)
    x0, y = xy
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        lw = bb[2] - bb[0]
        lh = bb[3] - bb[1]
        if align == "center" and center_w > 0:
            dx = x0 + (center_w - lw) // 2
        else:
            dx = x0
        draw.text((dx, y), ln, font=font, fill=fill)
        y += lh + line_gap
    return y


def draw_round_card(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    fill: Tuple[int, int, int] = C_WHITE,
    outline: Optional[Tuple[int, int, int]] = C_CARD_BORDER,
    width: int = 2,
    radius: int = 20,
    shadow_offset: int = 5,
) -> None:
    x0, y0, x1, y1 = box
    if shadow_offset > 0:
        draw.rounded_rectangle(
            (x0 + shadow_offset, y0 + shadow_offset, x1 + shadow_offset, y1 + shadow_offset),
            radius=radius,
            fill=(226, 232, 240),
        )
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def make_base_canvas() -> Image.Image:
    base = Image.new("RGB", (WIDTH, HEIGHT), C_BG)
    d = ImageDraw.Draw(base)
    # Gentle pastel storybook circles
    d.ellipse((-90, 90, 290, 470), fill=(241, 247, 255))
    d.ellipse((1010, 260, 1390, 640), fill=(254, 249, 231))
    d.ellipse((520, 480, 860, 740), fill=(236, 253, 245))
    # Header gradient band
    for y in range(62):
        r = int(C_HEADER_DARK[0] + (C_HEADER_LIGHT[0] - C_HEADER_DARK[0]) * (y / 61))
        g = int(C_HEADER_DARK[1] + (C_HEADER_LIGHT[1] - C_HEADER_DARK[1]) * (y / 61))
        b = int(C_HEADER_DARK[2] + (C_HEADER_LIGHT[2] - C_HEADER_DARK[2]) * (y / 61))
        d.line((0, y, WIDTH, y), fill=(r, g, b))
    return base


BASE_CANVAS = make_base_canvas()


def load_rounded_illustration(name: str, target_w: int, target_h: int, radius: int = 24) -> Image.Image:
    p = ASSET_DIR / f"{name}.png"
    im = Image.open(p).convert("RGB")
    # Center-crop 16:9 slightly to exact target aspect ratio
    src_w, src_h = im.size
    tgt_ratio = target_w / target_h
    src_ratio = src_w / src_h
    if src_ratio > tgt_ratio:
        new_w = int(round(src_h * tgt_ratio))
        left = (src_w - new_w) // 2
        im = im.crop((left, 0, left + new_w, src_h))
    else:
        new_h = int(round(src_w / tgt_ratio))
        top = (src_h - new_h) // 2
        im = im.crop((0, top, src_w, top + new_h))
    return im


def paste_ken_burns(
    canvas: Image.Image,
    raw_im: Image.Image,
    box: Tuple[int, int, int, int],
    t_norm: float,
    radius: int = 24,
    border_color: Tuple[int, int, int] = C_WHITE,
) -> None:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    zoom = 1.0 + 0.05 * clamp01(t_norm)
    cw = int(round(raw_im.width / zoom))
    ch = int(round(raw_im.height / zoom))
    dx = (raw_im.width - cw) // 2
    dy = (raw_im.height - ch) // 2
    cropped = raw_im.crop((dx, dy, dx + cw, dy + ch)).resize((w, h), Image.Resampling.BILINEAR)

    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=255)

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((x0 + 6, y0 + 8, x1 + 6, y1 + 8), radius=radius, fill=(216, 224, 234))
    canvas.paste(cropped, (x0, y0), mask)
    draw.rounded_rectangle(box, radius=radius, outline=border_color, width=4)


# ---------------------------------------------------------------------------
# Preload Story Assets & Fonts
# ---------------------------------------------------------------------------
F_HDR_TITLE = get_font(23, bold=True)
F_HDR_BADGE = get_font(17, bold=True)
F_H1 = get_font(31, bold=True)
F_H2 = get_font(23, bold=True)
F_H3 = get_font(19, bold=True)
F_BODY = get_font(18, bold=False)
F_BODY_B = get_font(18, bold=True)
F_SM = get_font(15, bold=False)
F_SM_B = get_font(15, bold=True)
F_BIG_NUM = get_font(42, bold=True)
F_SUB = get_font(22, bold=True)


# ---------------------------------------------------------------------------
# 11 Kid-Friendly Scene Renderers
# ---------------------------------------------------------------------------
def draw_left_story_panel(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    t: float,
    raw_im: Image.Image,
    border_col: Tuple[int, int, int],
    card_bg: Tuple[int, int, int],
    card_title: str,
    card_body: str,
) -> None:
    """Places a clean zero-crop 16:9 illustration (560x315) plus a playful caption card below."""
    paste_ken_burns(canvas, raw_im, (44, 98, 604, 413), t, border_color=border_col)
    draw_round_card(draw, (44, 430, 604, 580), fill=card_bg, outline=border_col, width=3, radius=20)
    draw.text((66, 444), card_title, font=F_H3, fill=border_col)
    draw_text_block(draw, (66, 478), card_body, F_BODY, C_INK, max_w=516, line_gap=4)


def render_scene_1(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float, imgs: Dict[str, Image.Image]) -> None:
    draw_left_story_panel(
        canvas,
        draw,
        t,
        imgs["hero"],
        C_BLUE,
        C_BLUE_SOFT,
        "Bạn Rô-bốt Thám Tử Âm Thanh",
        "Đeo tai nghe xanh, cầm kính lúp đi bắt đúng các từ tiếng Anh công nghệ!",
    )

    a0 = smooth_step(t, 0.0, 0.20)
    ox = int((1.0 - a0) * 40)
    draw_round_card(draw, (634 + ox, 98, 1236 + ox, 250), fill=C_WHITE, outline=C_BLUE, width=3, radius=24)
    draw.text((662 + ox, 116), "LiemWhisper là gì thế nhỉ?", font=F_H1, fill=C_HEADER_DARK)
    draw_text_block(
        draw,
        (662 + ox, 164),
        "Rô-bốt Liêm giúp máy tính nghe hiểu tiếng Việt pha tiếng Anh công nghệ siêu chuẩn!",
        F_BODY_B,
        C_INK,
        max_w=548,
        line_gap=5,
    )

    pills = [
        ("1. Nghe tiếng Việt + tiếng Anh", "Không bị lẫn lộn khi hai thứ tiếng đi chung", C_EMERALD_SOFT, C_EMERALD, 0.18),
        ("2. Bắt đúng từ bị nghe nhầm", "Tìm chuẩn thuật ngữ công nghệ ẩn trong giọng nói", C_AMBER_SOFT, C_AMBER, 0.36),
        ("3. An toàn: Không đoán bừa!", "Chưa chắc chắn thì giữ nguyên câu nói ban đầu", C_PURPLE_SOFT, C_PURPLE, 0.54),
    ]
    for i, (ttl, desc, bg, fg, delay) in enumerate(pills):
        p = smooth_step(t, delay, delay + 0.18)
        if p <= 0.02:
            continue
        py = 276 + i * 106 + int((1.0 - p) * 24)
        draw_round_card(draw, (634, py, 1236, py + 88), fill=bg, outline=fg, width=2, radius=18)
        draw.text((658, py + 12), ttl, font=F_H3, fill=fg)
        draw.text((658, py + 44), desc, font=F_BODY, fill=C_INK)


def render_scene_2(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float, imgs: Dict[str, Image.Image]) -> None:
    draw_left_story_panel(
        canvas,
        draw,
        t,
        imgs["mixup"],
        C_AMBER,
        C_AMBER_SOFT,
        "Ủa? Cành cây hay con bọ rùa đây?!",
        "Trong câu nói pha tiếng Anh, máy thường nghe nhầm gần 4 trên 5 từ công nghệ!",
    )

    draw.text((626, 94), "Khi máy nghe nhầm trông buồn cười lắm:", font=F_H2, fill=C_INK)
    examples = [
        ('"tét cây"', "Test Case", "Bài kiểm thử (không phải cái cây!)", 0.12),
        ('"bớt rì pọt"', "Bug Report", "Phiếu báo lỗi phần mềm", 0.30),
        ('"code code gray"', "Code Coverage", "Độ phủ kiểm tra dòng lệnh", 0.48),
        ('"bao đa ri"', "Boundary Value Analysis", "Kiểm thử giá trị ở vùng biên", 0.66),
    ]
    for i, (heard, real_term, meaning, delay) in enumerate(examples):
        p = smooth_step(t, delay, delay + 0.16)
        if p <= 0.02:
            continue
        y = 138 + i * 112 + int((1.0 - p) * 18)
        draw_round_card(draw, (626, y, 1238, y + 94), fill=C_WHITE, outline=C_CARD_BORDER, radius=18)
        draw.rounded_rectangle((640, y + 14, 816, y + 78), radius=14, fill=C_RED_SOFT, outline=C_RED, width=2)
        draw.text((652, y + 32), heard, font=F_BODY_B, fill=C_RED)
        draw.text((826, y + 30), "->", font=F_H2, fill=C_AMBER)
        draw.rounded_rectangle((860, y + 10, 1222, y + 84), radius=14, fill=C_EMERALD_SOFT, outline=C_EMERALD, width=2)
        draw.text((874, y + 14), real_term, font=F_H3, fill=C_EMERALD)
        draw.text((874, y + 48), meaning, font=F_SM, fill=C_INK)


def render_scene_3(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float, imgs: Dict[str, Image.Image]) -> None:
    draw.text((52, 88), "Vì sao các Rô-bốt khác vẫn dễ mắc lỗi? (Kiểm thử sạch N = 235)", font=F_H2, fill=C_INK)

    cards = [
        (
            "1. Whisper Thường (B0)",
            "43.9% đúng",
            "Ghi tiếng Việt rất hay, nhưng gặp từ tiếng Anh hay bị biến âm và sót hơn một nửa!",
            C_BLUE_SOFT,
            C_BLUE,
            0.05,
        ),
        (
            "2. PhoWhisper (Chỉ Tiếng Việt)",
            "1.8% đúng!",
            "Vì chỉ học tiếng Việt thuần, nên gặp từ tiếng Anh là bị viết lệch mất gần sạch!",
            C_RED_SOFT,
            C_RED,
            0.22,
        ),
        (
            "3. T5-LoRA Tự Viết Lại (B3)",
            "78.8% lỗi chữ!",
            "Đoán mò và tự viết thêm chữ lung tung theo trí tưởng tượng, làm hỏng nghĩa cả câu!",
            C_AMBER_SOFT,
            C_AMBER,
            0.40,
        ),
        (
            "4. Nhắc Bài Trước (B1)",
            "74.6% (nhầm 6.7%)",
            "Được xem danh sách từ vựng nên khá hơn nhiều, nhưng thỉnh thoảng tự bịa từ không hề nói!",
            C_PURPLE_SOFT,
            C_PURPLE,
            0.58,
        ),
    ]
    positions = [(52, 138, 616, 354), (664, 138, 1228, 354), (52, 376, 616, 592), (664, 376, 1228, 592)]
    for (ttl, stat, desc, bg, col, delay), box in zip(cards, positions):
        p = smooth_step(t, delay, delay + 0.18)
        if p <= 0.02:
            continue
        x0, y0, x1, y1 = box
        dy = int((1.0 - p) * 20)
        draw_round_card(draw, (x0, y0 + dy, x1, y1 + dy), fill=C_WHITE, outline=col, width=3, radius=22)
        draw.rounded_rectangle((x0 + 18, y0 + 16 + dy, x1 - 18, y0 + 62 + dy), radius=12, fill=bg)
        draw.text((x0 + 30, y0 + 26 + dy), ttl, font=F_H3, fill=col)
        draw.text((x0 + 24, y0 + 74 + dy), stat, font=F_H1, fill=col)
        draw_text_block(draw, (x0 + 24, y0 + 122 + dy), desc, F_BODY, C_INK, max_w=(x1 - x0 - 48), line_gap=4)


def render_scene_4(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float, imgs: Dict[str, Image.Image]) -> None:
    draw.text((54, 88), "Bước 1: Đóng băng Whisper gốc — Giữ nguyên vở nháp an toàn!", font=F_H2, fill=C_INK)

    # Animated waveform bar left
    p1 = smooth_step(t, 0.05, 0.25)
    draw_round_card(draw, (54, 152, 370, 560), fill=C_BLUE_SOFT, outline=C_BLUE, width=3, radius=22)
    draw.text((86, 174), "Giọng Nói Gốc (16 kHz)", font=F_H3, fill=C_HEADER_DARK)
    # Animated mini audio bars
    for k in range(18):
        bx = 82 + k * 14
        amp = int((28 + 52 * abs(math.sin(t * 9.0 + k * 0.55))) * p1)
        draw.rounded_rectangle((bx, 340 - amp, bx + 9, 340 + amp), radius=4, fill=C_BLUE)
    draw_text_block(
        draw,
        (78, 444),
        '"Trong kiểm thử ta dùng bao đa ri..."',
        F_BODY_B,
        C_INK,
        max_w=268,
        line_gap=4,
    )

    # Center frozen shield box
    p2 = smooth_step(t, 0.25, 0.50)
    if p2 > 0.05:
        draw.text((386, 336), "->", font=F_H1, fill=C_BLUE)
        draw_round_card(draw, (434, 180, 796, 532), fill=C_WHITE, outline=C_TEAL, width=3, radius=24)
        draw.rounded_rectangle((454, 198, 776, 250), radius=14, fill=C_TEAL_SOFT)
        draw.text((488, 212), "Stage 1: Whisper-Small", font=F_H3, fill=C_TEAL)
        draw.rounded_rectangle((480, 274, 750, 344), radius=16, fill=C_BLUE_SOFT, outline=C_BLUE, width=2)
        draw.text((514, 294), "ĐÓNG BĂNG MÔ HÌNH", font=F_H3, fill=C_BLUE)
        draw_text_block(
            draw,
            (458, 372),
            "Không tự sửa trọng số gốc để lời tiếng Việt luôn tự nhiên và không bị quên chữ!",
            F_BODY,
            C_INK,
            max_w=314,
            line_gap=5,
        )

    # Right two notebooks
    p3 = smooth_step(t, 0.50, 0.78)
    if p3 > 0.05:
        draw.text((810, 336), "->", font=F_H1, fill=C_EMERALD)
        draw_round_card(draw, (854, 152, 1226, 340), fill=C_EMERALD_SOFT, outline=C_EMERALD, width=3, radius=20)
        draw.text((878, 172), "Vở Nháp Gốc (B0)", font=F_H3, fill=C_EMERALD)
        draw_text_block(draw, (878, 212), "Bản ghi trung thực nhất những gì tai nghe thấy. Dùng làm gốc đối chiếu!", F_BODY, C_INK, 326, 4)

        draw_round_card(draw, (854, 372, 1226, 560), fill=C_AMBER_SOFT, outline=C_AMBER, width=3, radius=20)
        draw.text((878, 392), "Vở Gợi Ý (B1 Tùy Chọn)", font=F_H3, fill=C_AMBER)
        draw_text_block(draw, (878, 432), "Thử nhắc danh sách từ khóa cho Whisper — nhưng sẽ bị kiểm tra lại kỹ càng!", F_BODY, C_INK, 326, 4)


def render_scene_5(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float, imgs: Dict[str, Image.Image]) -> None:
    draw_left_story_panel(
        canvas,
        draw,
        t,
        imgs["magic_glasses"],
        C_AMBER_GOLD,
        C_PURPLE_SOFT,
        "Đôi Kính Chú Ý Cross-Attention",
        "Tai nghe Whisper-Tiny (384 chiều) nhìn sóng âm khớp cùng mắt đọc T5-Small (512 chiều)!",
    )

    draw_round_card(draw, (634, 98, 1236, 294), fill=C_WHITE, outline=C_PURPLE, width=3, radius=22)
    draw.text((660, 114), "Bước 2: Đôi Kính Tìm Từ Hoàn Toàn Mới", font=F_H2, fill=C_PURPLE)
    draw_text_block(
        draw,
        (660, 154),
        "Kho từ FAISS 256 chiều lưu hàng trăm thuật ngữ chưa từng nghe, giúp tìm ra cả 12 từ mới hoàn toàn!",
        F_BODY,
        C_INK,
        max_w=548,
        line_gap=4,
    )
    draw.rounded_rectangle((660, 232, 1210, 276), radius=12, fill=C_EMERALD_SOFT, outline=C_EMERALD, width=2)
    draw.text((676, 244), "Đã sửa bug nhiệt độ logit_scale & Prototype Loss!", font=F_BODY_B, fill=C_EMERALD)

    p2 = smooth_step(t, 0.32, 0.58)
    if p2 > 0.04:
        draw_round_card(draw, (634, 316, 1236, 452), fill=C_BLUE_SOFT, outline=C_BLUE, width=3, radius=20)
        draw.text((660, 332), "Tìm đúng từ mới chưa từng học (12 Unseen Terms):", font=F_H3, fill=C_HEADER_DARK)
        draw.text((660, 366), "52.5% Top-5", font=F_BIG_NUM, fill=C_BLUE)
        draw.text((924, 378), "MRR = 31.5% (38 speakers)", font=F_H3, fill=C_INK)
        draw.text((924, 408), "Tách sạch người nói & từ mới!", font=F_SM_B, fill=C_EMERALD)

    p3 = smooth_step(t, 0.55, 0.80)
    if p3 > 0.04:
        draw_round_card(draw, (634, 472, 1236, 580), fill=C_AMBER_SOFT, outline=C_AMBER, width=2, radius=18)
        draw.text((660, 486), "Vì sao vẫn cần Bước 3?", font=F_H3, fill=C_AMBER)
        draw_text_block(
            draw,
            (660, 518),
            "Nhìn cả câu dài chỉ trúng 2.4% ở Top-1 toàn bảng -> Đôi kính gửi gợi ý để Bước 3 kiểm tra kỹ!",
            F_BODY,
            C_INK,
            max_w=548,
            line_gap=3,
        )


def render_scene_6(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float, imgs: Dict[str, Image.Image]) -> None:
    draw_left_story_panel(
        canvas,
        draw,
        t,
        imgs["five_guards"],
        C_EMERALD,
        C_EMERALD_SOFT,
        "Cánh Cổng Vàng 5 Ngọn Đèn Xanh",
        "Đủ 5 chìa khóa cùng gật đầu thì ngôi sao từ vựng mới được bước qua cổng an toàn!",
    )
    draw.text((626, 92), "Bước 3: 5 Chìa Khóa Thám Tử cùng chấm điểm!", font=F_H2, fill=C_INK)

    keys = [
        ("1. Sổ Tra Siêu Nhanh", "PhoneticInvertedIndex: tìm 2.000 từ dưới 50 ms", C_BLUE_SOFT, C_BLUE, 0.08),
        ("2. Đọc Nhẩm Anh -> Việt", "G2P + Weighted Phonetics: không học tủ 82.5%", C_EMERALD_SOFT, C_EMERALD, 0.24),
        ("3. Đọc Hiểu Cả Câu", "Context TF-IDF (+8.63) qua 8 nhóm, 253 từ sạch", C_AMBER_SOFT, C_AMBER, 0.40),
        ("4. Nghe Lại Băng Ghi Âm", "Whisper-Tiny 39M chấm xác suất 99.86% số câu", C_PURPLE_SOFT, C_PURPLE, 0.56),
        ("5. Điểm Gợi Ý Đôi Kính", "Cross-Attention Stage 2 (+2.99) cứu từ khó", C_TEAL_SOFT, C_TEAL, 0.72),
    ]
    for i, (ttl, desc, bg, col, delay) in enumerate(keys):
        p = smooth_step(t, delay, delay + 0.16)
        if p <= 0.02:
            continue
        y = 136 + i * 90 + int((1.0 - p) * 16)
        draw_round_card(draw, (626, y, 1238, y + 76), fill=C_WHITE, outline=col, width=2, radius=16)
        draw.rounded_rectangle((638, y + 10, 892, y + 66), radius=12, fill=bg)
        draw.text((650, y + 25), ttl, font=F_BODY_B, fill=col)
        draw_text_block(draw, (904, y + 14), desc, F_SM_B, C_INK, max_w=322, line_gap=3)


def render_scene_7(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float, imgs: Dict[str, Image.Image]) -> None:
    draw.text((54, 88), "Cánh Cửa An Toàn: Thà Bỏ Qua Còn Hơn Đoán Bừa!", font=F_H2, fill=C_INK)

    # 3 Pipeline Gate Boxes
    boxes = [
        ("1. Hybrid B1 Gate", "So khớp B1 với băng gốc B0. Thấy từ bịa không khớp âm? GẠCH BỎ NGAY!", C_BLUE_SOFT, C_BLUE, 0.06),
        ("2. EvidenceRanker (Val 304)", "Tự học trọng số cân bằng trên 304 bài riêng. Đủ 0.45 mới cho qua!", C_AMBER_SOFT, C_AMBER, 0.28),
        ("3. MWIS Chọn Tối Ưu", "Chọn cụm chữ điểm cao nhất mà không chồng chéo lên nhau trong câu.", C_PURPLE_SOFT, C_PURPLE, 0.50),
    ]
    for i, (ttl, desc, bg, col, delay) in enumerate(boxes):
        p = smooth_step(t, delay, delay + 0.18)
        if p <= 0.02:
            continue
        x0 = 54 + i * 402
        dy = int((1.0 - p) * 20)
        draw_round_card(draw, (x0, 144 + dy, x0 + 368, 350 + dy), fill=C_WHITE, outline=col, width=3, radius=20)
        draw.rounded_rectangle((x0 + 14, 158 + dy, x0 + 354, 206 + dy), radius=12, fill=bg)
        draw.text((x0 + 28, 170 + dy), ttl, font=F_H3, fill=col)
        draw_text_block(draw, (x0 + 22, 224 + dy), desc, F_BODY, C_INK, max_w=324, line_gap=5)
        if i < 2:
            draw.text((x0 + 374, 232 + dy), "->", font=F_H2, fill=C_EMERALD)

    # Big golden green shield banner
    p4 = smooth_step(t, 0.65, 0.90)
    if p4 > 0.04:
        dy = int((1.0 - p4) * 24)
        draw_round_card(draw, (54, 384 + dy, 1226, 586 + dy), fill=C_EMERALD_SOFT, outline=C_EMERALD, width=4, radius=24)
        draw.text((92, 404 + dy), "KẾT QUẢ KHI NGHE 100 CÂU TIẾNG VIỆT BÌNH THƯỜNG (No-Term 100):", font=F_H3, fill=C_EMERALD)
        draw.text((92, 444 + dy), "0.0% BỊA ĐẶT (0 / 100 câu!)", font=F_BIG_NUM, fill=C_EMERALD)
        draw_text_block(
            draw,
            (92, 506 + dy),
            "Cả 3 mô hình Liêm đã hiệu chỉnh (Zero-Alias, Hợp Nhất, Hybrid Gate) đều KHÔNG bịa nhầm dù chỉ 1 từ — trong khi T5-LoRA bịa 2.0% và lỗi 119.98% WER!",
            F_BODY_B,
            C_INK,
            max_w=1096,
            line_gap=4,
        )


def render_scene_8(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float, imgs: Dict[str, Image.Image]) -> None:
    draw.text((48, 86), "Bảng Vàng Thành Tích Thật trên 235 Bài Kiểm Tra Sạch (clean_gold)", font=F_H2, fill=C_INK)

    rows = [
        ("PhoWhisper-Small (B0-Pho)", 1.75, "HCR 100% (mất từ Anh)", C_RED),
        ("T5-LoRA (B3-T5)", 41.32, "WER 78.8% (viết ẩu)", (239, 68, 68)),
        ("Whisper Thường (B0)", 43.92, "HCR 0.0% (sót nhiều)", (100, 116, 139)),
        ("Đoán Gần Đúng (B2)", 67.58, "HCR 3.3% (Net +56)", (14, 165, 233)),
        ("Nhắc Bài (B1 Prompt)", 74.57, "HCR 6.7% (Net +65)", C_AMBER_GOLD),
        ("Liêm Không Học Tủ (Zero-Alias)", 81.72, "HCR 3.3% (Net +100)", C_TEAL),
        ("Liêm Hợp Nhất (P Stage 2+3)", 82.50, "HCR 3.3% (Net +104)", C_BLUE),
        ("SIÊU LIÊM (Hybrid B1 + Gate)", 87.23, "HCR 3.3% • WER 28.5% • p=0.0045", C_EMERALD),
    ]
    bar_left = 376
    bar_max_w = 420
    for i, (label, val, note, col) in enumerate(rows):
        p = smooth_step(t, i * 0.06, i * 0.06 + 0.35)
        y = 130 + i * 58
        is_best = i == len(rows) - 1
        if is_best:
            draw.rounded_rectangle((44, y - 4, 1236, y + 48), radius=12, fill=C_EMERALD_SOFT, outline=C_EMERALD, width=2)
        draw.text((54, y + 10), label, font=F_BODY_B if is_best else F_BODY, fill=C_EMERALD if is_best else C_INK)

        # Track & animated growing bar
        draw.rounded_rectangle((bar_left, y + 8, bar_left + bar_max_w, y + 36), radius=10, fill=(226, 232, 240))
        bw = max(8, int(round(bar_max_w * (val / 100.0) * p)))
        draw.rounded_rectangle((bar_left, y + 8, bar_left + bw, y + 36), radius=10, fill=col)

        pct_str = f"{val * p:.1f}%"
        draw.text((bar_left + bar_max_w + 14, y + 8), pct_str, font=F_BODY_B, fill=col)
        draw.text((bar_left + bar_max_w + 88, y + 10), note, font=F_SM_B if is_best else F_SM, fill=C_EMERALD if is_best else C_MUTED)


def render_scene_9(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float, imgs: Dict[str, Image.Image]) -> None:
    draw_left_story_panel(
        canvas,
        draw,
        t,
        imgs["toolbox"],
        C_TEAL,
        C_TEAL_SOFT,
        "Xưởng Đồ Nghề & Cô Cú Giáo Viên",
        "Từ cắt bài giảng dài nhiều phút đến ôn bài cùng thầy cô và bảo vệ bí mật sinh viên!",
    )
    draw.text((626, 92), "Biệt Đội Công Cụ & Khiên Bảo Mật Ngoài Đời Thật!", font=F_H2, fill=C_INK)

    tools = [
        ("1. Kéo Cắt Bài Giảng Dài", "LongFormLectureProcessor + VAD chia đoạn 8-25s, xuất phụ đề WebVTT & Mục Lục (236s trong 39.7s, RTF 0.168).", C_BLUE_SOFT, C_BLUE, 0.08),
        ("2. Băng Chuyền Xếp Hàng", "AsyncInferenceQueue (SQLite-WAL): nhận bài trả mã ngay 202, xử lý ngầm không bao giờ treo web.", C_AMBER_SOFT, C_AMBER, 0.26),
        ("3. Sổ Ôn Bài Cùng Thầy Cô", "ActiveLearningQueue gom câu còn phân vân (0.35-0.65) để thầy cô chấm và lưu JSONL dạy lại.", C_PURPLE_SOFT, C_PURPLE, 0.44),
        ("4. Khiên Giấu Bí Mật PII", "Mã hóa SPK_, lọc MSSV & dữ liệu cá nhân khi xuất, khóa Google auth, chạy thật trên HF Docker Space.", C_EMERALD_SOFT, C_EMERALD, 0.62),
    ]
    for i, (ttl, desc, bg, col, delay) in enumerate(tools):
        p = smooth_step(t, delay, delay + 0.18)
        if p <= 0.02:
            continue
        y = 136 + i * 112 + int((1.0 - p) * 18)
        draw_round_card(draw, (626, y, 1236, y + 96), fill=C_WHITE, outline=col, width=2, radius=16)
        draw.rounded_rectangle((638, y + 10, 910, y + 44), radius=10, fill=bg)
        draw.text((650, y + 14), ttl, font=F_BODY_B, fill=col)
        draw_text_block(draw, (646, y + 50), desc, F_SM, C_INK, max_w=574, line_gap=2)


def render_scene_10(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float, imgs: Dict[str, Image.Image]) -> None:
    draw.text((54, 88), "Hành Trình Tự Sửa Lỗi Để Đạt Chuẩn Tạp Chí Quốc Tế Q3!", font=F_H2, fill=C_INK)

    # Left big animated score meter
    draw_round_card(draw, (54, 144, 540, 580), fill=C_WHITE, outline=C_BLUE, width=3, radius=24)
    draw.text((92, 168), "Điểm Sẵn Sàng Tạp Chí Q3", font=F_H2, fill=C_HEADER_DARK)

    # Progress bar meter 0..10
    p_score = smooth_step(t, 0.10, 0.65)
    cur_score = 3.34 + (7.70 - 3.34) * p_score
    draw.text((92, 218), f"{cur_score:.2f} / 10", font=get_font(64, bold=True), fill=C_EMERALD if p_score > 0.6 else C_AMBER)

    draw.rounded_rectangle((92, 314, 500, 356), radius=16, fill=(226, 232, 240))
    fill_w = int(408 * (cur_score / 10.0))
    draw.rounded_rectangle((92, 314, 92 + fill_w, 356), radius=16, fill=C_EMERALD if p_score > 0.6 else C_AMBER_GOLD)
    draw.text((92, 372), "Trước: 3.34 (Desk Reject)  ->  Sau: 7.70 / 10", font=F_BODY_B, fill=C_INK)
    draw_text_block(
        draw,
        (92, 416),
        "Sửa hết lỗi toán học, rò rỉ dữ liệu, 6 nhãn test hỏng, hình vẽ AI sai, bổ sung PhoWhisper/T5-LoRA và viết bản thảo Journal 14-18 trang!",
        F_BODY,
        C_MUTED,
        max_w=412,
        line_gap=4,
    )

    # Right 4 verified proof cards
    checks = [
        ("62 + 93 Bài Kiểm Tra Đều ĐẬU", "Research pytest (62/62) & Backend pytest (93 pass, 1 Postgres skip) không rác Data.", C_EMERALD_SOFT, C_EMERALD, 0.18),
        ("54 / 54 Tài Liệu Kiểm Chứng Thật", "bib_lint = 0 lỗi & verify_citations = 54/54 bài hợp lệ, khớp 1:1 literature matrix.", C_BLUE_SOFT, C_BLUE, 0.34),
        ("5 Biểu Đồ Sạch Đẹp & Đồng Nhất", "Thay 3 hình lỗi cũ bằng 5 hình vector mới khớp 100% số liệu JSON trên đĩa.", C_AMBER_SOFT, C_AMBER, 0.50),
        ("43 / 43 Dấu Vân Tay SHA-256", "Đầy đủ bảng mã băm tái lập, CITATION.cff, bản đồ dữ liệu sạch 253 từ (8 nhóm).", C_PURPLE_SOFT, C_PURPLE, 0.66),
    ]
    for i, (ttl, desc, bg, col, delay) in enumerate(checks):
        p = smooth_step(t, delay, delay + 0.16)
        if p <= 0.02:
            continue
        y = 144 + i * 112 + int((1.0 - p) * 18)
        draw_round_card(draw, (576, y, 1230, y + 96), fill=bg, outline=col, width=2, radius=18)
        draw.text((600, y + 14), ttl, font=F_H3, fill=col)
        draw_text_block(draw, (600, y + 48), desc, F_SM_B, C_INK, max_w=604, line_gap=2)


def render_scene_11(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float, imgs: Dict[str, Image.Image]) -> None:
    draw_left_story_panel(
        canvas,
        draw,
        t,
        imgs["trophy"],
        C_AMBER_GOLD,
        C_AMBER_SOFT,
        "Chúc Mừng Bé Đã Hiểu Hết LiemWhisper!",
        "Từ chiếc máy hay nghe nhầm trở thành Thám Tử Âm Thanh đạt cúp vàng chuẩn Q3!",
    )
    draw.text((634, 94), "3 Bí Kíp Vàng Bé Nhớ Nhé!", font=F_H1, fill=C_HEADER_DARK)

    tips = [
        ("Bí Kíp 1: Nghe thật kỹ lời gốc!", "Luôn giữ vở nháp tiếng Việt nguyên vẹn, không xóa hỏng mô hình nền.", C_BLUE_SOFT, C_BLUE, 0.10),
        ("Bí Kíp 2: Hỏi đủ 5 bằng chứng!", "Kết hợp đọc âm Anh-Việt, nghĩa cả câu, băng ghi âm & đôi kính AI.", C_AMBER_SOFT, C_AMBER, 0.32),
        ("Bí Kíp 3: Không chắc thì giữ nguyên!", "Thà giữ nguyên chứ không bao giờ bịa đặt (0.0% bịa trên 100 câu sạch!).", C_EMERALD_SOFT, C_EMERALD, 0.54),
    ]
    for i, (ttl, desc, bg, col, delay) in enumerate(tips):
        p = smooth_step(t, delay, delay + 0.18)
        if p <= 0.02:
            continue
        y = 152 + i * 124 + int((1.0 - p) * 20)
        draw_round_card(draw, (636, y, 1236, y + 104), fill=bg, outline=col, width=3, radius=20)
        draw.text((662, y + 14), ttl, font=F_H2, fill=col)
        draw_text_block(draw, (662, y + 50), desc, F_BODY, C_INK, max_w=548, line_gap=3)

    p_end = smooth_step(t, 0.70, 0.90)
    if p_end > 0.05:
        draw_round_card(draw, (636, 526, 1236, 580), fill=C_HEADER_DARK, outline=C_HEADER_DARK, radius=16, shadow_offset=0)
        draw.text((674, 540), "LiemWhisper • FPT University HCMC • Cảm ơn bé!", font=F_H3, fill=C_WHITE)


# ---------------------------------------------------------------------------
# Scene Definitions (11 Chapters Covering Everything Accurately)
# ---------------------------------------------------------------------------
SCENES: List[Dict[str, Any]] = [
    {
        "id": 1,
        "title": "Cảnh 1: Xin chào bé! Gặp gỡ Rô-bốt Thám Tử Liêm",
        "renderer": render_scene_1,
        "lines": [
            "Xin chào bé! Hôm nay chúng mình cùng làm quen với bạn Rô-bốt Thám Tử Liêm, gọi là Liêm Whisper nhé!",
            "Bạn Liêm có một siêu năng lực rất đặc biệt: giúp máy tính nghe hiểu khi người Việt nói xen lẫn các từ tiếng Anh công nghệ đấy!",
        ],
    },
    {
        "id": 2,
        "title": "Cảnh 2: Chuyện gì xảy ra khi nói tiếng Việt pha tiếng Anh?",
        "renderer": render_scene_2,
        "lines": [
            "Bé biết không, khi nghe tiếng Việt pha tiếng Anh, máy tính bình thường hay bị lú lắm!",
            "Chữ Test Case thì máy ghi nhầm thành tét cây! Chữ Bug Report lại nghe thành bớt rì pọt! Còn Code Coverage biến thành code code gray!",
            "Hầu như cứ năm từ công nghệ thì máy tính nghe sai mất gần bốn từ rồi!",
        ],
    },
    {
        "id": 3,
        "title": "Cảnh 3: Vì sao các Rô-bốt khác vẫn sai?",
        "renderer": render_scene_3,
        "lines": [
            "Thế các bạn rô-bốt khác làm việc ra sao? Bạn Whisper thường đọc tiếng Việt rất hay nhưng gặp từ tiếng Anh lại sót hơn một nửa.",
            "Bạn PhoWhisper chỉ học tiếng Việt nên làm rơi gần hết từ tiếng Anh, chỉ đúng có một phẩy tám phần trăm!",
            "Bạn T5-LoRA thì sửa ẩu làm sai nghĩa câu tới bảy mươi tám phẩy tám phần trăm lỗi chữ! Còn cách nhắc bài B1 tuy giỏi hơn nhưng thỉnh thoảng lại đoán mò cả từ người ta chưa hề nói!",
        ],
    },
    {
        "id": 4,
        "title": "Cảnh 4: Bước 1 — Giữ nguyên cuốn vở nháp an toàn",
        "renderer": render_scene_4,
        "lines": [
            "Vì vậy, bạn Rô-bốt Liêm chia công việc làm ba bước cực kỳ cẩn thận!",
            "Ở Bước một, bạn Liêm đóng băng mô hình gốc, không bao giờ xóa hỏng giọng tiếng Việt chuẩn sẵn của máy.",
            "Bạn ấy giữ nguyên một cuốn vở nháp an toàn để nhớ chính xác mọi âm thanh vừa nghe thấy!",
        ],
    },
    {
        "id": 5,
        "title": "Cảnh 5: Bước 2 — Đôi kính tìm từ hoàn toàn mới!",
        "renderer": render_scene_5,
        "lines": [
            "Sang Bước hai, bạn Liêm đeo đôi kính thần kỳ ghép tai nghe Whisper-Tiny với mắt đọc T5-Small qua Cross-Attention và kho từ FAISS.",
            "Nhờ sửa xong lỗi công thức nhiệt độ bị chia ngược trước đây, đôi kính có thể tìm ra cả mười hai từ mới chưa từng học, đạt năm mươi hai phẩy năm phần trăm trong Top năm!",
            "Nhưng khi nhìn cả câu dài, đôi kính không tự sửa ngay mà gửi gợi ý sang Bước ba để kiểm tra thật kỹ!",
        ],
    },
    {
        "id": 6,
        "title": "Cảnh 6: Bước 3 — Năm Chìa Khóa Thám Tử kiểm tra kỹ",
        "renderer": render_scene_6,
        "lines": [
            "Ở Bước ba, muốn sửa một chữ, bạn Liêm phải hỏi đủ năm chìa khóa thám tử!",
            "Một là tra sổ siêu nhanh dưới năm mươi phần nghìn giây trên hai nghìn từ. Hai là tự đọc nhẩm tiếng Anh sang kiểu Việt Nam để không cần học tủ vẫn đúng tám mươi hai phẩy năm phần trăm!",
            "Ba là đọc hiểu nghĩa cả câu qua tám nhóm kiến thức sạch. Bốn là nghe lại chính băng ghi âm để kiểm tra ở chín mươi chín phẩy chín phần trăm câu nói. Và năm là xem điểm gợi ý từ đôi kính!",
        ],
    },
    {
        "id": 7,
        "title": "Cảnh 7: Cánh Cửa An Toàn — Không chắc thì GIỮ NGUYÊN!",
        "renderer": render_scene_7,
        "lines": [
            "Mọi bằng chứng đều phải đi qua bộ lọc Hybrid B1 và cánh cửa thông minh tự học tên là EvidenceRanker!",
            "Nếu ai đó nhắc bài sai không khớp âm thanh, bạn Liêm sẽ thẳng tay gạch bỏ ngay, rồi dùng thuật toán chọn chuỗi tối ưu để các từ không đè lên nhau.",
            "Nhờ quy tắc vàng chưa chắc thì giữ nguyên, khi nghe một trăm câu tiếng Việt bình thường không có từ công nghệ, bạn Liêm đạt không phần trăm bịa đặt!",
        ],
    },
    {
        "id": 8,
        "title": "Cảnh 8: Bảng Vàng Kết Quả Thật trên 235 Bài Kiểm Tra",
        "renderer": render_scene_8,
        "lines": [
            "Và đây là bảng điểm thật trên hai trăm ba mươi lăm bài kiểm tra sạch!",
            "Bạn Liêm không cần học tủ đã vọt lên tám mươi mốt phẩy bảy phần trăm! Bản hợp nhất đạt tám mươi hai phẩy năm phần trăm!",
            "Đặc biệt, Siêu Liêm Kết Hợp đạt kỷ lục tám mươi bảy phẩy hai phần trăm, ít lỗi chữ nhất và giảm một nửa lỗi sửa nhầm so với cách nhắc bài!",
        ],
    },
    {
        "id": 9,
        "title": "Cảnh 9: Biệt Đội Công Cụ & Khiên Bảo Mật PII",
        "renderer": render_scene_9,
        "lines": [
            "Bạn Liêm còn có cả một xưởng đồ nghề ngoài đời thật nữa nhé!",
            "Có kéo thông minh cắt bài giảng dài nhiều phút thành phụ đề WebVTT và mục lục. Có hàng đợi SQLite giúp máy không bị kẹt xe!",
            "Có sổ ghi lại câu còn phân vân để nhờ thầy cô chấm thêm, và có chiếc khiên bảo mật giấu kín mọi tên thật, mã số sinh viên của các bạn!",
        ],
    },
    {
        "id": 10,
        "title": "Cảnh 10: Hành Trình Nâng Cấp Chuẩn Tạp Chí Quốc Tế Q3",
        "renderer": render_scene_10,
        "lines": [
            "Để gửi bài lên tạp chí khoa học quốc tế Q3, cả đội đã tự kiểm toán mọi thứ từ đầu tới cuối!",
            "Đã bỏ sáu nhãn lỗi trong bài thi, dọn sạch hai trăm năm mươi ba từ vựng, thay mới năm biểu đồ chuẩn xác, và kiểm chứng năm mươi bốn tài liệu tham khảo thật!",
            "Nhờ thế, cả sáu mươi hai bài kiểm thử nghiên cứu cùng chín mươi ba bài backend đều đậu, đưa điểm sẵn sàng nhảy vọt từ ba phẩy ba tư lên bảy phẩy bảy trên mười!",
        ],
    },
    {
        "id": 11,
        "title": "Cảnh 11: 3 Bí Kíp Dễ Nhớ & Tạm Biệt Bé!",
        "renderer": render_scene_11,
        "lines": [
            "Câu chuyện về bạn Rô-bốt Thám Tử Liêm đến đây là hết rồi! Bé chỉ cần nhớ ba bí kíp siêu dễ thôi:",
            "Một là giữ nguyên vở nháp tiếng Việt! Hai là hỏi đủ năm bằng chứng từ âm thanh đến nghĩa câu! Và Ba là chưa chắc chắn thì không đoán bừa!",
            "Chúc bé học thật giỏi, hẹn gặp lại bé ở những bài học thú vị lần sau nhé!",
        ],
    },
]


# ---------------------------------------------------------------------------
# Voice Synthesis (Edge-TTS Neural Vietnamese) + Procedural Background Music
# ---------------------------------------------------------------------------
async def _synth_line_edge_tts(text: str, out_mp3: Path) -> None:
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            comm = edge_tts.Communicate(text, "vi-VN-HoaiMyNeural", rate="-4%")
            await asyncio.wait_for(comm.save(str(out_mp3)), timeout=18.0)
            if out_mp3.exists() and out_mp3.stat().st_size > 200:
                return
        except Exception as exc:
            last_err = exc
            if out_mp3.exists():
                try:
                    out_mp3.unlink()
                except OSError:
                    pass
            await asyncio.sleep(1.0)
            print(f"    [edge_tts retry {attempt + 1}] {out_mp3.name}: {exc}", flush=True)

    # Clean gTTS fallback if Edge-TTS stalls or fails
    try:
        from gtts import gTTS

        def _run_gtts() -> None:
            gTTS(text=text, lang="vi").save(str(out_mp3))

        await asyncio.wait_for(asyncio.to_thread(_run_gtts), timeout=20.0)
        if out_mp3.exists() and out_mp3.stat().st_size > 200:
            print(f"    [gTTS fallback ok] {out_mp3.name}", flush=True)
            return
    except Exception as exc_g:
        last_err = exc_g
        if out_mp3.exists():
            try:
                out_mp3.unlink()
            except OSError:
                pass
    raise RuntimeError(f"Both edge_tts and gTTS failed for '{text[:40]}...': {last_err}")


def decode_mp3_to_float48k(mp3_path: Path) -> np.ndarray:
    chunks: List[np.ndarray] = []
    container = av.open(str(mp3_path))
    try:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                if len(arr) > 0:
                    chunks.append(arr)
        for rf in resampler.resample(None):
            arr = rf.to_ndarray().reshape(-1).astype(np.float32)
            if len(arr) > 0:
                chunks.append(arr)
    finally:
        container.close()
    if not chunks:
        return np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate(chunks)


async def prepare_all_scene_audio() -> Tuple[List[Dict[str, Any]], np.ndarray]:
    AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    scene_timings: List[Dict[str, Any]] = []
    audio_pieces: List[np.ndarray] = []
    cursor_samples = 0
    lead_samples = int(0.45 * SAMPLE_RATE)
    gap_samples = int(0.28 * SAMPLE_RATE)
    tail_samples = int(0.65 * SAMPLE_RATE)

    for sc in SCENES:
        sid = sc["id"]
        scene_start_sec = cursor_samples / SAMPLE_RATE
        audio_pieces.append(np.zeros(lead_samples, dtype=np.float32))
        cursor_samples += lead_samples

        sub_events: List[Tuple[float, float, str]] = []
        for j, line in enumerate(sc["lines"]):
            mp3_p = AUDIO_CACHE_DIR / f"scene_{sid:02d}_line_{j:02d}.mp3"
            if not mp3_p.exists() or mp3_p.stat().st_size < 200:
                print(f"    Synthesizing audio: {mp3_p.name}...", flush=True)
                await _synth_line_edge_tts(line, mp3_p)
            pcm = decode_mp3_to_float48k(mp3_p)
            # Peak normalize line gently to consistent ~0.78
            peak = float(np.max(np.abs(pcm))) if len(pcm) else 0.0
            if peak > 1e-4:
                pcm = pcm * (0.78 / peak)

            line_start_sec = cursor_samples / SAMPLE_RATE
            audio_pieces.append(pcm)
            cursor_samples += len(pcm)
            line_end_sec = cursor_samples / SAMPLE_RATE
            sub_events.append((line_start_sec, line_end_sec + 0.18, line))

            if j < len(sc["lines"]) - 1:
                audio_pieces.append(np.zeros(gap_samples, dtype=np.float32))
                cursor_samples += gap_samples

        audio_pieces.append(np.zeros(tail_samples, dtype=np.float32))
        cursor_samples += tail_samples
        scene_end_sec = cursor_samples / SAMPLE_RATE

        scene_timings.append({
            "scene": sc,
            "start_sec": scene_start_sec,
            "end_sec": scene_end_sec,
            "sub_events": sub_events,
        })

    voice_mono = np.concatenate(audio_pieces).astype(np.float32)
    return scene_timings, voice_mono


def generate_music_box_bed(n_samples: int) -> np.ndarray:
    """Generates a gentle, cheerful C-major pentatonic music-box underscore."""
    t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE
    # Warm C-major pentatonic notes (C5, E5, G5, A5, D5, G4) every 0.55s
    notes = [523.25, 659.25, 783.99, 659.25, 880.00, 783.99, 587.33, 659.25]
    note_dur = 0.55
    idx = np.floor(t / note_dur).astype(np.int32)
    local_t = t - idx * note_dur
    freqs = np.take(np.array(notes, dtype=np.float32), idx % len(notes))

    # Soft bell envelope with quick attack and gentle exponential decay
    env = np.minimum(1.0, local_t / 0.025) * np.exp(-3.6 * local_t)
    melody = env * (0.75 * np.sin(2.0 * np.pi * freqs * t) + 0.25 * np.sin(4.0 * np.pi * freqs * t))

    # Gentle warm pad chord underneath (C4 + G4 breathing slowly)
    pad = 0.25 * (np.sin(2.0 * np.pi * 261.63 * t) + np.sin(2.0 * np.pi * 392.00 * t)) * (0.7 + 0.3 * np.sin(0.5 * t))

    bed = (0.048 * melody + 0.018 * pad).astype(np.float32)
    # 1.5s fade-in and fade-out
    fade = int(1.5 * SAMPLE_RATE)
    if n_samples > 2 * fade:
        bed[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        bed[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return bed


# ---------------------------------------------------------------------------
# Frame Composition (Header + Scene + Subtitle Pill)
# ---------------------------------------------------------------------------
def compose_frame(
    scene_entry: Dict[str, Any],
    t_local_sec: float,
    t_global_sec: float,
    total_dur_sec: float,
    imgs: Dict[str, Image.Image],
) -> Image.Image:
    sc = scene_entry["scene"]
    dur = max(0.1, scene_entry["end_sec"] - scene_entry["start_sec"])
    t_norm = clamp01(t_local_sec / dur)

    frame = BASE_CANVAS.copy()
    draw = ImageDraw.Draw(frame)

    # Render scene visual body
    sc["renderer"](frame, draw, t_norm, imgs)

    # Draw Top Header Overlay
    draw.text((28, 15), sc["title"], font=F_HDR_TITLE, fill=C_WHITE)
    badge = f"Cảnh {sc['id']} / {len(SCENES)}"
    bb = draw.textbbox((0, 0), badge, font=F_HDR_BADGE)
    bw = bb[2] - bb[0]
    bx0 = WIDTH - 28 - bw - 28
    draw.rounded_rectangle((bx0, 14, WIDTH - 28, 46), radius=14, fill=C_AMBER_GOLD)
    draw.text((bx0 + 14, 18), badge, font=F_HDR_BADGE, fill=C_INK)

    # Overall video progress strip under header
    prog_w = int(WIDTH * clamp01(t_global_sec / max(1.0, total_dur_sec)))
    draw.rectangle((0, 58, WIDTH, 63), fill=(30, 58, 138))
    if prog_w > 0:
        draw.rectangle((0, 58, prog_w, 63), fill=C_AMBER_GOLD)

    # Active subtitle lookup
    active_sub = ""
    for s0, s1, txt in scene_entry["sub_events"]:
        if s0 <= t_global_sec <= s1:
            active_sub = txt
            break
    if not active_sub and scene_entry["sub_events"]:
        # Display nearest gentle intro/outro subtitle inside scene
        if t_global_sec < scene_entry["sub_events"][0][0]:
            active_sub = scene_entry["sub_events"][0][2]
        else:
            active_sub = scene_entry["sub_events"][-1][2]

    if active_sub:
        draw.rounded_rectangle((48, 620, WIDTH - 48, 706), radius=20, fill=C_SUB_BG, outline=C_BLUE_SOFT, width=2)
        lines = wrap_text(draw, active_sub, F_SUB, max_w=WIDTH - 140)
        if len(lines) > 2:
            # Keep compact readable 2-line fit with smaller font if extra long
            f_use = get_font(19, bold=True)
            lines = wrap_text(draw, active_sub, f_use, max_w=WIDTH - 140)[:3]
        else:
            f_use = F_SUB
        total_h = sum((draw.textbbox((0, 0), ln, font=f_use)[3] - draw.textbbox((0, 0), ln, font=f_use)[1]) for ln in lines) + max(0, len(lines) - 1) * 5
        cur_y = 620 + max(8, (86 - total_h) // 2)
        for ln in lines:
            bb = draw.textbbox((0, 0), ln, font=f_use)
            lw = bb[2] - bb[0]
            lh = bb[3] - bb[1]
            draw.text(((WIDTH - lw) // 2, cur_y), ln, font=f_use, fill=C_WHITE)
            cur_y += lh + 5

    return frame


# ---------------------------------------------------------------------------
# Mux Video + Audio via PyAV
# ---------------------------------------------------------------------------
def build_video() -> None:
    print("[1/4] Preparing Vietnamese neural voiceover & timing...")
    scene_timings, voice_mono = asyncio.run(prepare_all_scene_audio())
    total_audio_samples = len(voice_mono)
    total_dur_sec = total_audio_samples / SAMPLE_RATE
    total_frames = int(math.ceil(total_dur_sec * FPS))
    print(f"    -> {len(SCENES)} scenes, exact audio duration: {total_dur_sec:.2f}s ({total_frames} frames @ {FPS}fps)")

    print("[2/4] Generating gentle music-box underscore...")
    bed = generate_music_box_bed(total_audio_samples)
    mixed_mono = np.clip(voice_mono + bed, -0.98, 0.98).astype(np.float32)
    stereo = np.stack([mixed_mono, mixed_mono], axis=0)  # shape (2, N)

    print("[3/4] Loading storybook illustrations...")
    imgs = {
        name: load_rounded_illustration(name, 560, 315)
        for name in ("hero", "mixup", "magic_glasses", "five_guards", "toolbox", "trophy")
    }

    OUT_VIDEO_REPO.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = OUT_VIDEO_REPO.with_suffix(".tmp.mp4")

    print(f"[4/4] Rendering & encoding H.264 + AAC to {OUT_VIDEO_REPO}...")
    container = av.open(str(tmp_out), "w")
    vstream = container.add_stream("libx264", rate=FPS)
    vstream.width = WIDTH
    vstream.height = HEIGHT
    vstream.pix_fmt = "yuv420p"
    vstream.options = {"crf": "20", "preset": "medium"}

    astream = container.add_stream("aac", rate=SAMPLE_RATE)
    astream.layout = "stereo"
    astream.bit_rate = 192000

    v_tb = Fraction(1, FPS)
    a_tb = Fraction(1, SAMPLE_RATE)

    def find_scene_index(t_sec: float) -> int:
        for idx, se in enumerate(scene_timings):
            if t_sec < se["end_sec"]:
                return idx
        return len(scene_timings) - 1

    try:
        for f_idx in range(total_frames):
            t_glob = f_idx / FPS
            s_idx = find_scene_index(t_glob)
            se = scene_timings[s_idx]
            t_loc = t_glob - se["start_sec"]

            pil_img = compose_frame(se, t_loc, t_glob, total_dur_sec, imgs)

            # Smooth 0.42s crossfade from previous scene at scene entry
            if s_idx > 0 and t_loc < (CROSSFADE_FRAMES / FPS):
                alpha = clamp01(t_loc / (CROSSFADE_FRAMES / FPS))
                prev_se = scene_timings[s_idx - 1]
                prev_loc = t_glob - prev_se["start_sec"]
                prev_img = compose_frame(prev_se, prev_loc, t_glob, total_dur_sec, imgs)
                pil_img = Image.blend(prev_img, pil_img, alpha)

            arr = np.asarray(pil_img, dtype=np.uint8)
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
            vf.pts = f_idx
            vf.time_base = v_tb
            for pkt in vstream.encode(vf):
                container.mux(pkt)

            if (f_idx + 1) % 240 == 0 or (f_idx + 1) == total_frames:
                print(f"    Encoded video frames: {f_idx + 1}/{total_frames}", flush=True)

        # Encode stereo AAC audio in clean 1024-sample frames
        chunk = 1024
        for offset in range(0, stereo.shape[1], chunk):
            seg = stereo[:, offset: offset + chunk]
            if seg.shape[1] < chunk:
                pad = np.zeros((2, chunk - seg.shape[1]), dtype=np.float32)
                seg = np.concatenate([seg, pad], axis=1)
            af = av.AudioFrame.from_ndarray(np.ascontiguousarray(seg), format="fltp", layout="stereo")
            af.sample_rate = SAMPLE_RATE
            af.pts = offset
            af.time_base = a_tb
            for pkt in astream.encode(af):
                container.mux(pkt)

        for pkt in vstream.encode():
            container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)
    finally:
        container.close()

    shutil.move(str(tmp_out), str(OUT_VIDEO_REPO))
    OUT_VIDEO_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(OUT_VIDEO_REPO), str(OUT_VIDEO_ARTIFACT))
    mb = OUT_VIDEO_REPO.stat().st_size / (1024 * 1024)
    print(f"DONE! Saved {OUT_VIDEO_REPO} ({mb:.2f} MB) & copied to {OUT_VIDEO_ARTIFACT}")


if __name__ == "__main__":
    build_video()
