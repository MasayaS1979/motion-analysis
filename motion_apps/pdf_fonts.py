"""
pdf_fonts.py
---------------------------------------------------------------
PDFレポート用の日本語フォントを登録する。

fonts/ にある TrueType フォント（ipaexg.ttf / ipag.ttf など）を埋め込みで登録する。
埋め込むと、閲覧する端末に日本語フォントが無くても文字化けしない。
見つからない場合だけ、従来の非埋め込み CID フォント（HeiseiKakuGo-W5）を使う。
"""

from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont

APP_DIR = Path(__file__).parent
FONT_DIR = APP_DIR / "fonts"

# 上から順に探す（最初に見つかったものを使う）
TTF_CANDIDATES = [
    ("IPAexGothic", FONT_DIR / "ipaexg.ttf"),
    ("IPAGothic", FONT_DIR / "ipag.ttf"),
    ("IPAexGothic", Path("/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf")),
    ("IPAGothic", Path("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf")),
]
CID_FALLBACK = "HeiseiKakuGo-W5"

_registered = None


def _register_family(name):
    pdfmetrics.registerFontFamily(
        name, normal=name, bold=name, italic=name, boldItalic=name
    )


def register_jp_font():
    """日本語フォントを登録し、その名前を返す（何度呼んでも1回だけ登録）。"""
    global _registered
    if _registered:
        return _registered

    for name, path in TTF_CANDIDATES:
        if path.exists():
            try:
                pdfmetrics.registerFont(TTFont(name, str(path)))
                _register_family(name)
                _registered = name
                return name
            except Exception:
                continue

    pdfmetrics.registerFont(UnicodeCIDFont(CID_FALLBACK))
    _register_family(CID_FALLBACK)
    _registered = CID_FALLBACK
    return CID_FALLBACK
