"""Colors, sizes and spacing for all UI code (dark theme).

A font size change must be fast. ``app_qss`` and ``card_qss`` have no font and no size of a
font, so the window and the cards keep their style sheet. ``font_qss`` has the fonts of the
bars: only small parts of the window get it again. The cards get a QFont.
"""
from PySide6.QtGui import QFont

from app.core.settings import FONT_SIZE_DEFAULT

BG = "#16181d"
CARD_BG = "#1f2229"
USER_BG = "#252b38"
CODE_BG = "#14161b"
BORDER = "#383d49"
TEXT = "#e4e6eb"
MUTED = "#a4abb8"
LINK = "#8ab4f8"
FOCUS = "#8ab4f8"
WARNING = "#f2c14e"
ERROR = "#ff8f87"

SPACE = 8
PAD = 12
FONT_FAMILY = "Segoe UI"
MONO_FAMILY = "Consolas"
FONT_PT = FONT_SIZE_DEFAULT  # the pixel sizes below belong to this font size
PYGMENTS_STYLE = "github-dark"

_font_pt = FONT_PT


def font_pt() -> int:
    return _font_pt


def small_pt() -> int:
    return _font_pt - 1


def heading_pt() -> int:
    return round(_font_pt * 1.2)


def line_px() -> int:
    """Return the height of the text in a button or a field. A layout cannot make it smaller."""
    return max(20, round(_font_pt * 1.8))


def window_min_width() -> int:
    """With a large font, the settings of two chats need this width for two rows."""
    return WINDOW_MIN_WIDTH + max(0, _font_pt - FONT_PT) * 32


def set_font_pt(size: int) -> None:
    """Change the size for new widgets. MainWindow.show_font changes the open ones."""
    global _font_pt
    _font_pt = size


def px(pixels: int) -> int:
    """Return a pixel size that belongs to text, for the present font size."""
    return round(pixels * _font_pt / FONT_PT)


def text_font(bold: bool = False) -> QFont:
    font = QFont(FONT_FAMILY, _font_pt)
    if bold:
        font.setWeight(QFont.Weight.DemiBold)
    return font


def small_font() -> QFont:
    return QFont(FONT_FAMILY, small_pt())


def mono_font() -> QFont:
    return QFont(MONO_FAMILY, _font_pt)


def card_qss() -> str:
    """Return the style of a card. The fonts come from MessageCard.apply_font."""
    return f"""
#messageCard {{ background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 6px; }}
#messageCard[role="user"] {{ background: {USER_BG}; }}
#messageCard QLabel {{ color: {TEXT}; }}
#messageCard QLabel#muted {{ color: {MUTED}; }}
#messageCard QLabel#state {{ color: {MUTED}; }}
#messageCard QLabel#state[level="warning"],
#messageCard QLabel#detail[level="warning"] {{ color: {WARNING}; }}
#messageCard QLabel#state[level="error"],
#messageCard QLabel#detail[level="error"] {{ color: {ERROR}; }}
#messageCard QTextBrowser {{ background: transparent; color: {TEXT};
    border: 1px solid transparent; selection-background-color: #33548a; }}
#messageCard QTextBrowser:focus {{ border-color: {FOCUS}; }}
#messageCard #codeBlock {{ background: {CODE_BG}; border: 1px solid {BORDER}; border-radius: 4px; }}
#messageCard #thinkingBody {{ border: none; border-left: 2px solid {BORDER}; }}
#messageCard QToolButton {{ color: {MUTED}; background: transparent;
    border: 1px solid transparent; border-radius: 3px; padding: 2px 8px; }}
#messageCard QToolButton:hover {{ color: {TEXT}; background: {BORDER}; }}
#messageCard QToolButton:focus {{ border-color: {FOCUS}; }}
#messageCard QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
#messageCard QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 30px; }}
#messageCard QScrollBar::add-page, #messageCard QScrollBar::sub-page {{ background: none; }}
#messageCard QScrollBar::add-line, #messageCard QScrollBar::sub-line {{ width: 0; }}
"""


DOC_CSS = f"""
a {{ color: {LINK}; }}
code {{ font-family: {MONO_FAMILY}; background-color: {CODE_BG}; }}
pre {{ font-family: {MONO_FAMILY}; margin: 0; }}
p {{ margin-top: 4px; margin-bottom: 4px; }}
h1 {{ font-size: 16pt; margin-top: 8px; margin-bottom: 4px; }}
h2 {{ font-size: 14pt; margin-top: 8px; margin-bottom: 4px; }}
h3, h4, h5, h6 {{ font-size: 12pt; margin-top: 8px; margin-bottom: 4px; }}
blockquote {{ color: {MUTED}; margin-left: 16px; }}
th {{ font-weight: 600; }}
"""

WINDOW_MIN_WIDTH = 772
SIDEBAR_WIDTH = 200
SIDEBAR_MIN_WIDTH = 140
SIDEBAR_MAX_WIDTH = 480
TAB_MIN_WIDTH = 110
TAB_MAX_WIDTH = 200
COMPOSER_LINES = 4
COMPOSER_MIN_LINES = 3
PROMPT_HEIGHT = 96
PROMPT_MIN_HEIGHT = 40
NOTICES_HEIGHT = 180  # more text scrolls
NOTICES_MIN_HEIGHT = 28
BLOCKED_MIN_HEIGHT = 24
FEED_MIN_HEIGHT = 40
TRAY_ROWS = 2  # more rows of chips scroll
CHIP_WIDTH = 200
CHIP_ICON = 40
METER_WIDTH = 120
METER_MIN_WIDTH = 24
MODEL_MIN_WIDTH = 140  # a longer model name is cut with an ellipsis
MODEL_MAX_WIDTH = 320

# The app shell. Object names limit the rules, so cards and dialogs keep their own style.

def app_qss() -> str:
    """Return the style of the window. It does not change with the font size."""
    return f"""
#mainWindow, #shell, #chatTab, #feed, #feedBody {{ background: {BG}; }}
#scrollText, #noticesBody, #trayBody {{ background: {BG}; }}
#topBar, #chatBar {{ background: {CARD_BG}; border: none; border-bottom: 1px solid {BORDER}; }}
#sidebar {{ background: {CARD_BG}; border: none; border-right: 1px solid {BORDER}; }}
#shell QLabel {{ color: {TEXT}; background: transparent; }}
#shell QLabel#hint, #shell QLabel#badge {{ color: {MUTED}; }}
#shell QLabel#feedCover {{ color: {MUTED}; background: {BG}; }}
#shell QLabel#noReply, #shell QLabel#blocked {{ color: {WARNING}; }}
#shell QLabel#meterState[level="warning"] {{ color: {WARNING}; }}
#notice {{ background: {CARD_BG}; border: 1px solid {WARNING}; border-radius: 4px; }}
#chip {{ background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 4px; }}
#shell QLabel#chipKind {{ color: {MUTED}; background: {CODE_BG}; border-radius: 3px; }}
#shell QPushButton#removeFile {{ padding: 0; background: transparent; }}
#shell QPushButton#removeFile:hover {{ background: {BORDER}; }}
#shell QLabel#dropHint {{ background: rgba(22, 24, 29, 225); border: 2px dashed {FOCUS};
    border-radius: 6px; }}
#notice[level="ok"] {{ border-color: {BORDER}; }}
#shell QPushButton {{ color: {TEXT}; background: {USER_BG}; border: 1px solid {BORDER};
    border-radius: 4px; padding: 4px 12px; }}
#shell QPushButton:hover {{ background: {BORDER}; }}
#shell QPushButton#send {{ background: {LINK}; color: {BG}; }}
#shell QPushButton:disabled, #shell QPushButton#send:disabled {{ color: {MUTED};
    background: transparent; }}
#shell QComboBox {{ color: {TEXT}; background: {CODE_BG}; border: 1px solid {BORDER};
    border-radius: 4px; padding: 4px 8px; }}
#shell #chatBar QComboBox {{ padding: 4px; }}
#shell #chatBar QPushButton {{ padding: 4px 8px; }}
#shell QComboBox:disabled {{ color: {MUTED}; }}
#shell QComboBox QAbstractItemView {{ background: {CODE_BG}; color: {TEXT};
    selection-background-color: {BORDER}; }}
#shell QPlainTextEdit {{ color: {TEXT}; background: {CODE_BG}; border: 1px solid {BORDER};
    border-radius: 4px; padding: 4px; selection-background-color: #33548a; }}
#shell QPlainTextEdit:disabled {{ color: {MUTED}; }}
#shell QLineEdit {{ color: {TEXT}; background: {CODE_BG}; border: 1px solid {BORDER};
    border-radius: 4px; padding: 4px; selection-background-color: #33548a; }}
#shell QLabel#activeMark {{ color: {LINK}; }}
#shell QSplitter::handle {{ background: {BORDER}; }}
#shell QSplitter::handle:hover {{ background: {FOCUS}; }}
#pane::pane {{ border: none; border-top: 2px solid {BORDER}; }}
#pane[active="true"]::pane {{ border: none; border-top: 2px solid {FOCUS}; }}
#shell QTabBar::tab {{ color: {MUTED}; background: {BG}; border: 1px solid {BORDER};
    border-bottom: none; padding: 4px 8px; }}
#shell QTabBar::tab:selected {{ color: {TEXT}; background: {USER_BG};
    border-top: 2px solid {MUTED}; }}
#shell QToolButton#closeTab {{ color: {MUTED}; background: transparent; border: none;
    border-radius: 3px; padding: 0 4px; }}
#shell QToolButton#closeTab:hover {{ color: {TEXT}; background: {BORDER}; }}
#shell QTabBar[active="true"]::tab:selected {{ border-top: 2px solid {FOCUS}; }}
#shell QTabBar::tab:hover {{ color: {TEXT}; }}
#shell QTabBar::tab:selected:focus {{ border: 1px solid {FOCUS}; }}
#chatList {{ background: transparent; border: none; outline: none; }}
#batchList {{ background: transparent; border: none; outline: none; }}
#shell QLabel#hint[level="warning"] {{ color: {WARNING}; }}
#chatMenu {{ color: {TEXT}; background: {CARD_BG}; border: 1px solid {BORDER}; padding: 4px; }}
#chatMenu::item {{ padding: 4px 16px; }}
#chatMenu::item:selected {{ background: {BORDER}; }}
#chatMenu::item:disabled {{ color: {MUTED}; background: transparent; }}
#chatMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 0; }}
#shell QPushButton:focus, #shell QComboBox:focus, #shell QPlainTextEdit:focus,
#shell QLineEdit:focus {{
    border-color: {FOCUS}; }}
#shell QPushButton#mode {{ background: transparent; color: {MUTED}; padding: 1px 8px; }}
#shell QPushButton#mode:hover {{ background: {BORDER}; }}
#shell QPushButton#mode:checked {{ background: {BORDER}; color: {TEXT}; }}
#shell QPushButton#mode:disabled {{ color: {MUTED}; }}
#shell QPushButton#send:focus {{ border: 2px solid {TEXT}; padding: 3px 11px; }}
#meterBar {{ background: {CODE_BG}; border: 1px solid {BORDER}; border-radius: 4px; }}
#meterBar::chunk {{ background: {LINK}; }}
#meterBar[level="warning"]::chunk {{ background: {WARNING}; }}
#shell QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
#shell QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
#shell QScrollBar::add-line:vertical, #shell QScrollBar::sub-line:vertical {{ height: 0; }}
QToolTip {{ color: {TEXT}; background: {CARD_BG}; border: 1px solid {BORDER}; }}
"""



def dialog_qss() -> str:
    """Return the style of the choices in a dialog. The default frame is too dark to see."""
    size = px(14)
    return f"""
QRadioButton::indicator, QCheckBox::indicator {{ width: {size}px; height: {size}px;
    background: {CODE_BG}; border: 1px solid {MUTED}; }}
QRadioButton::indicator {{ border-radius: {size // 2}px; }}
QRadioButton::indicator:checked, QCheckBox::indicator:checked {{ background: {LINK};
    border: 1px solid {TEXT}; }}
QRadioButton::indicator:disabled, QCheckBox::indicator:disabled {{ border-color: {BORDER}; }}
QRadioButton:focus, QCheckBox:focus {{ color: {FOCUS}; }}
"""


def font_qss() -> str:
    """Return the fonts and the sizes that belong to the font size.

    A part of the window with text gets this sheet: a bar, the sidebar, the composer. The
    selectors and their sequence are those of ``app_qss``. The feed must not get it: a new
    style sheet polishes each widget below it, and a long chat has thousands of widgets.
    """
    font = f'font: {_font_pt}pt "{FONT_FAMILY}";'
    return f"""
#shell QLabel {{ {font} }}
#shell QLabel#hint, #shell QLabel#badge, #shell QLabel#chipKind {{
    font-size: {small_pt()}pt; }}
#shell QPushButton {{ min-height: {line_px()}px; {font} }}
#shell QPushButton#removeFile {{ min-height: 0; }}
#shell QLabel#dropHint {{ font-size: {heading_pt()}pt; font-weight: 600; }}
#shell QPushButton#send {{ font-weight: 600; }}
#shell QComboBox {{ min-height: {line_px()}px; {font} }}
#shell QPlainTextEdit {{ {font} }}
#shell QLineEdit {{ min-height: {line_px()}px; {font} }}
#shell QLabel#activeMark {{ font-size: {small_pt()}pt; font-weight: 600; }}
#shell QTabBar {{ {font} }}
#shell QTabBar::tab {{ min-height: {line_px()}px;
    min-width: {px(TAB_MIN_WIDTH)}px; max-width: {px(TAB_MAX_WIDTH)}px; }}
#shell QToolButton#closeTab {{ {font} }}
#chatList {{ {font} }}
#chatMenu {{ {font} }}
"""
