"""Colors, display names and small plotting helpers shared by the figure and table scripts.

Commercial models are garnet circles and open-weight models are teal squares with a dark edge, so
the two groups differ in shape as well as color and stay distinct with color-vision deficiency.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import FULLY, PARTIALLY, UNSUBSTANTIATED  # noqa: E402

GARNET, GOLD, NIGHT, WATER = "#782F40", "#CEB888", "#101820", "#5CB8B2"
BRICK, SAND, BLUE = "#572932", "#DFD1A7", "#425563"
GRID, MUTED = "#E6E6E6", "#6B6F73"
LEVEL_COLORS = {FULLY: GARNET, PARTIALLY: GOLD, UNSUBSTANTIATED: BLUE}
DASHED, DOTTED = (0, (3, 2)), (0, (2, 2))

MODEL_NAMES = {
    "claude-fable-5-2": "Claude Fable 5.2",
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-opus-5": "Claude Opus 5",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "gemini-4-carbon": "Gemini 4 Carbon",
    "gemini-4-neon": "Gemini 4 Neon",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "gpt-6.3-astra": "GPT-6.3 Astra",
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "gpt-6-luna": "GPT-6 Luna",
    "deepseek-r1-32b": "DeepSeek-R1 32B",
    "gemma4-31b": "Gemma 4 31B",
    "gpt-oss-120b": "gpt-oss-120b",
    "gpt-oss-20b": "gpt-oss-20b",
    "llama3.1-8b": "Llama 3.1 8B",
    "llama3.3-70b": "Llama 3.3 70B",
    "mistral-small-24b": "Mistral Small 24B",
    "muse-glimmer-30b": "Muse Glimmer 30B",
    "qwen3-next-80b-a3b-instruct-q4-K-M": "Qwen3-Next 80B",
    "qwen3.6-27b": "Qwen 3.6 27B",
    "qwen3.6-35b": "Qwen 3.6 35B",
    "qwen3.8-27b": "Qwen 3.8 27B",
}
REASONING_NAMES = {
    "think": "reasoning on", "nothink": "reasoning off", "native": "always reasons",
    "direct": "direct answer", "cot": "step-by-step prompt", "low": "low effort",
    "medium": "medium effort", "high": "high effort",
}
PROMPT_NAMES = {"zeroshot": "zero-shot", "fewshot": "few-shot"}


def set_style():
    """Apply the figure defaults."""
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8, "text.color": NIGHT,
        "axes.edgecolor": NIGHT, "axes.labelcolor": NIGHT, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": NIGHT, "ytick.color": NIGHT,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.facecolor": "white", "pdf.fonttype": 42,
    })


def panel_letter(ax, letter, y=1.04):
    ax.text(-0.02, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            ha="right", va="bottom")


def grid(ax, axis="both"):
    """Draw a light grid behind the data."""
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def category_axis(ax, positions, labels, fontsize=7.5):
    """Label a categorical y axis and hide its tick marks."""
    ax.set_yticks(list(positions))
    ax.set_yticklabels(labels, fontsize=fontsize)
    ax.tick_params(axis="y", length=0)


def level_legend(ax):
    """Legend of the three verdict colors, above the axes."""
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in LEVEL_COLORS.values()]
    ax.legend(handles, ["Fully", "Partially", "Unsubstantiated"], ncol=3, fontsize=6.5,
              loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1)


def save(fig, out, name):
    """Write a figure as PNG and PDF, then close it."""
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(out / "figures" / f"{name}.{extension}")
    plt.close(fig)
