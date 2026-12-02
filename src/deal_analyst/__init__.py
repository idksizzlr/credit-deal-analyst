"""An AI credit analyst for private lending deals."""
from deal_analyst.analyst import AnalysisFailed, analyze
from deal_analyst.book import Book
from deal_analyst.deal import load_deal
from deal_analyst.mandate import DEFAULT_MANDATE, Mandate, load_mandate
from deal_analyst.metrics import compute_deal_metrics

__all__ = ["AnalysisFailed", "Book", "DEFAULT_MANDATE", "Mandate", "analyze",
           "compute_deal_metrics", "load_deal", "load_mandate"]
__version__ = "0.1.0"
