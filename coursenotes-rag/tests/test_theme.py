"""Text must stay readable in light and dark mode (WCAG AA: contrast of at least 4.5)."""
import tomllib
from pathlib import Path

import pytest

THEME = tomllib.loads(
    (Path(__file__).parent.parent / ".streamlit" / "config.toml").read_text("utf-8")
)["theme"]


def luminance(colour):
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = [p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    light, dark = sorted((luminance(a), luminance(b)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_text_is_readable_on_every_background(mode):
    theme = THEME[mode]
    for area in (theme, theme["sidebar"]):
        for name in ("backgroundColor", "secondaryBackgroundColor"):
            assert contrast(theme["textColor"], area[name]) >= 4.5


def test_white_is_readable_on_primary_buttons():
    assert contrast("#ffffff", THEME["primaryColor"]) >= 4.5
