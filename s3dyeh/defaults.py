"""Shared library defaults. Public call arguments override these values."""

from dataclasses import dataclass
from typing import Literal, get_args

NativeTier = Literal["basic", "flash"]
NATIVE_TIERS: tuple[NativeTier, ...] = get_args(NativeTier)
ParsingTier = Literal["auto", NativeTier, "standard", "advanced"]
PARSING_TIERS: tuple[ParsingTier, ...] = get_args(ParsingTier)
DEFAULT_TIER: ParsingTier = "auto"


# A document can contain pages that stop at different stages.
AUTO_STEPS = ("flash", "basic", "standard", "advanced")


def initial_tier(tier: str) -> str:
    return AUTO_STEPS[0] if tier == "auto" else tier


# Evidence and retrieval
PASSAGE_CHARACTERS = 1500
EVIDENCE_TOKENS = 256
RAG_TOKENS = 1024
RAG_SEPARATOR = "%%%%%%%%%%%%%%"
TOKEN_COUNT_CACHE_SIZE = 256
TOKENIZER_CACHE_SIZE = 2
UNIT_CACHE_SIZE = 1024
DECIMAL_PRECISION = 100
MAX_LITERAL_CHARACTERS = 40
NORMALIZATION_PRECISION = MAX_LITERAL_CHARACTERS + 20
PERCENT = 100
MAX_RECONCILIATION_PERCENT = 1
REVIEW_SEARCH_NODES = 10_000
REVIEW_COMPONENT_LIMIT = 256
PIE_TOLERANCE = 0.51
MIN_IDENTITY_PERIODS = 3
IDENTITY_SERIES = 4  # two operands, their sum and their difference
MIN_INITIALISM_WORDS = 3
MIN_CONTEXT_WORDS = 5
MIN_CONTEXT_OVERLAP = 2
MIN_SYMBOL_MARKER_LENGTH = 3
NAVIGATION_BUDGET_DIVISOR = 3
MIN_RANKED_COLUMNS = 3
CONTEXT_PADDING = 4
REFERENCE_PADDING = 12
COMPARISON_PADDING = 30
EXACT_PASSAGE_SCORE = 1000
EXACT_CELL_SCORE = 100
MATCHED_TERM_SCORE = 3

# Parsing and rendering
PARSER_BATCH_SIZE = 20
PDF_POINTS_PER_INCH = 72
DEFAULT_IMAGE_DPI = 96
CROP_DPI = 144
MIN_CROP_DPI = 36
MAX_CROP_DPI = 600
MAX_CROP_PIXELS = 40_000_000
MAX_ARCHIVE_ENTRIES = 20_000
MAX_ARCHIVE_BYTES = 1024**3
MAX_LAYOUT_EDGE = 4096
MAX_LAYOUT_LABELS = 4096
MIN_LAYOUT_LABELS = 6

# Reader, HTTP client and local service
READ_CHARACTERS = 12_000
SEARCH_RESULTS = 30
SERVICE_PORT = 8765
UI_PORT = 7860
LOCAL_ENDPOINT = f"http://127.0.0.1:{SERVICE_PORT}"
MAX_UPLOAD_BYTES = 128 * 1024 * 1024
MAX_JOBS = 4
TASK_ID_BYTES = 20
CLIENT_TIMEOUT_SECONDS = 300
DB_TIMEOUT_SECONDS = 30
POLL_SECONDS = 0.5
ERROR_BODY_BYTES = 1024
VIEWER_PAGE_CHARACTERS = 4500
VIEWER_POLL_MS = 900
UI_PROGRESS_SECONDS = 0.8
UI_CACHE_CLEANUP_SECONDS = 3600
UI_CACHE_RETENTION_SECONDS = 86400


# Coordinate systems and recognition models
COORDINATE_SCALE = 1000
BYTE_MAX = 255
BBOX_COORDINATE_COUNT = 4  # x0, y0, x1, y1
RGB_CHANNEL_COUNT = 3  # red, green, blue
RGB_WHITE = 0xFFFFFF  # packed 8-bit RGB
PDF_ROTATION_QUARTER_TURN = 90
PDF_ROTATION_THREE_QUARTER_TURN = 270
UNICODE_REPLACEMENT_CODE_POINT = 0xFFFD
DEFAULT_OCR_DPI = 200
FINE_OCR_DPI = 280
MIN_OCR_DPI = 36

# Shared recognition geometry and document representation
AXIS_ALIGNMENT = 0.99
GLYPH_HASH_LENGTH = 32
CELL_EDGE_EPSILON = 0.01
MAX_EMBEDDED_IMAGE_PIXELS = 40_000_000
MAX_OFFICE_ARCHIVE_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True)
class ContextBudget:
    """Space reserved for optional metadata within an evidence passage."""

    preview: int
    labels: int
    caption: int
    quote: int
    codes: int
    figure: int

    @classmethod
    def from_tokens(cls, tokens: int) -> "ContextBudget":
        return cls(
            preview=tokens // 10,
            labels=tokens // 5,
            caption=tokens // 6,
            quote=tokens // 4,
            codes=tokens // 20,
            figure=tokens // 3,
        )
