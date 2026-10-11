#!/usr/bin/env python3
"""
generate_related_work_slide.py
==============================
Generates a 16:9 dark-themed Related Work & Benchmark slide graphic
based on docs/SG_PROJECT_DAY_KNOWLEDGE_BASE.md:
  - Benchmark Matrix: CCTV vs Wearables vs mmWave Radar vs Our Wi-Fi CSI (ESP32-S3)
  - Landmark Literature Citations: WiFall (IEEE TMC), FallDeFi (ACM IMWUT), Long Lie (BMJ)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "assets" / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG_DARK = "#14151a"
PANEL_BG = "#1d202b"
PANEL_BORDER = "#2f3547"
TEXT_WHITE = "#ffffff"
TEXT_MUTED = "#9ba3b8"

COLOR_CCTV = "#ff5252"       # Red
COLOR_WEAR = "#ffb74d"       # Amber / Orange
COLOR_RADAR = "#b388ff"      # Purple
COLOR_OURS = "#00e676"       # Bright Emerald Green


def create_related_work_slide():
    fig, ax = plt.subplots(figsize=(16, 9), facecolor=BG_DARK, dpi=150)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.88, bottom=0.08)

    ax.set_facecolor(PANEL_BG)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)

    # Title & Subtitle
    fig.suptitle("Related Work & Technology Comparison Matrix",
                 fontsize=24, fontweight="bold", color=TEXT_WHITE, y=0.95)
    ax.text(50, 45.8, "State of the Art in Elderly Fall Detection vs. Our Wi-Fi CSI Solution",
            ha="center", va="center", fontsize=13.5, color=TEXT_MUTED)

    # 4 Comparative Cards
    cards = [
        {
            "x": 3, "w": 22, "h": 33, "y": 8.5,
            "title": "CCTV / Vision",
            "tag": "Computer Vision",
            "color": COLOR_CCTV,
            "pros": "High spatial accuracy\nClear gesture recognition",
            "cons": "Severe privacy violation\nBlind in bathrooms/dark\nHigh compute cost",
            "price": "3,000 - 15,000 THB",
            "badge": "Privacy Flaw"
        },
        {
            "x": 27.5, "w": 22, "h": 33, "y": 8.5,
            "title": "Wearables",
            "tag": "Smartwatch / IMU",
            "color": COLOR_WEAR,
            "pros": "Direct acceleration data\nBuilt-in GPS & SOS call",
            "cons": "Low user compliance\nForgotten during bath/sleep\nBattery recharges needed",
            "price": "5,000 - 18,000 THB",
            "badge": "Compliance Flaw"
        },
        {
            "x": 52, "w": 22, "h": 33, "y": 8.5,
            "title": "mmWave Radar",
            "tag": "Vayyar / 60 GHz",
            "color": COLOR_RADAR,
            "pros": "Device-free sensing\nHigh range resolution",
            "cons": "Extremely high cost\nBlocked by thick blankets\nProprietary hardware",
            "price": "30,000 - 95,000 THB",
            "badge": "Cost Barrier"
        },
        {
            "x": 76.5, "w": 20.5, "h": 33, "y": 8.5,
            "title": "Our Wi-Fi CSI",
            "tag": "ESP32-S3 + AI",
            "color": COLOR_OURS,
            "pros": "100% Zero-vision privacy\n100% Device-free (No wear)\nPenetrates blankets/curtains\nWorks in complete darkness",
            "cons": "Requires multipath in room\nMultipath calibration",
            "price": "< 1,000 THB (Pair)",
            "badge": "Frugal Innovation"
        }
    ]

    for c in cards:
        # Card body
        rect = patches.FancyBboxPatch(
            (c["x"], c["y"]), c["w"], c["h"],
            boxstyle="round,pad=0.6",
            fc="#171a23" if c["color"] != COLOR_OURS else "#102318",
            ec=c["color"], lw=2.8 if c["color"] == COLOR_OURS else 1.8
        )
        ax.add_patch(rect)

        # Header Tag
        tag_w = len(c["tag"]) * 0.72 + 2.5
        rect_tag = patches.FancyBboxPatch(
            (c["x"] + c["w"]/2 - tag_w/2, c["y"] + c["h"] - 1.8), tag_w, 2.4,
            boxstyle="round,pad=0.3",
            fc=c["color"], ec=c["color"], lw=1
        )
        ax.add_patch(rect_tag)
        ax.text(c["x"] + c["w"]/2, c["y"] + c["h"] - 0.6, c["tag"],
                ha="center", va="center", fontsize=10, fontweight="bold", color="#0b0f19")

        # Title
        ax.text(c["x"] + c["w"]/2, c["y"] + c["h"] - 5.5, c["title"],
                ha="center", va="center", fontsize=16, fontweight="bold", color=TEXT_WHITE)

        # Cost Badge
        rect_cost = patches.FancyBboxPatch(
            (c["x"] + 2.0, c["y"] + c["h"] - 9.2), c["w"] - 4.0, 2.8,
            boxstyle="round,pad=0.2",
            fc="#202433", ec=PANEL_BORDER, lw=1
        )
        ax.add_patch(rect_cost)
        ax.text(c["x"] + c["w"]/2, c["y"] + c["h"] - 7.8, f"Cost: {c['price']}",
                ha="center", va="center", fontsize=11.5, fontweight="bold", color=c["color"])

        # Divider
        ax.plot([c["x"] + 1.5, c["x"] + c["w"] - 1.5], [c["y"] + c["h"] - 11.0, c["y"] + c["h"] - 11.0],
                color=PANEL_BORDER, lw=1.2, ls="--")

        # Pros
        ax.text(c["x"] + 2.0, c["y"] + 20.0, "ADVANTAGES:",
                fontsize=11, fontweight="bold", color="#a7f3d0" if c["color"] == COLOR_OURS else "#94a3b8")
        ax.text(c["x"] + 2.0, c["y"] + 14.5, c["pros"],
                fontsize=11, color="#f1f5f9", linespacing=1.35)

        # Cons / Pain point
        ax.text(c["x"] + 2.0, c["y"] + 7.5, "LIMITATION:" if c["color"] == COLOR_OURS else "FATAL FLAW:",
                fontsize=11, fontweight="bold", color=COLOR_OURS if c["color"] == COLOR_OURS else "#f87171")
        ax.text(c["x"] + 2.0, c["y"] + 3.5, c["cons"],
                fontsize=11, color="#cbd5e1", linespacing=1.35)

    # Bottom Citations Bar (Academic Rigor from Knowledge Base)
    rect_cite = patches.FancyBboxPatch(
        (3, 1.0), 94, 5.5,
        boxstyle="round,pad=0.4",
        fc="#1a1d29", ec=PANEL_BORDER, lw=1.5
    )
    ax.add_patch(rect_cite)

    ax.text(5, 4.8, "FOUNDATIONAL LITERATURE CITED:",
            fontsize=11, fontweight="bold", color=COLOR_OURS)
    ax.text(5, 2.4, "• WiFall (Wang et al., IEEE TMC 2016): Device-free Wi-Fi sensing   • FallDeFi (Palipana et al., ACM IMWUT 2018): CSI time-frequency\n"
                    "• The Long Lie (Wild et al., BMJ 1981; Fleming et al., BMJ 2008): Clinical hazard of >1h post-fall immobility on floor",
            fontsize=10.5, color="#94a3b8", linespacing=1.35)

    save_path = OUT_DIR / "step_related_work.png"
    plt.savefig(str(save_path), facecolor=BG_DARK, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    create_related_work_slide()
