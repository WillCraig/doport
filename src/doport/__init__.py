"""doport: translate Stata do-files to Python and verify against Stata logs."""

from .check import CheckReport, check_package, extract_numbers, match_numbers
from .translator import Translator, TranslationResult, translate_file, translate_text

__version__ = "0.1.0"

__all__ = [
    "CheckReport",
    "Translator",
    "TranslationResult",
    "__version__",
    "check_package",
    "extract_numbers",
    "match_numbers",
    "translate_file",
    "translate_text",
]
