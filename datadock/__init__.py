"""DataDock: self-service onboarding for messy CSV data."""
from .ops import load_csv
from .profiler import profile_dataframe, DatasetProfile, ColumnProfile
from .suggest import suggest_fixes, Suggestion, STAGES
from .recipe import Recipe
from .report import comparison_table, html_report, key_columns

__version__ = "1.0.0"


def auto_clean(df, source: str = ""):
    """Profile, accept every default-on suggestion, clean. Returns (clean_df, recipe, before, after, log)."""
    before = profile_dataframe(df)
    suggestions = suggest_fixes(before, df)
    recipe = Recipe.from_suggestions(suggestions, {s.id for s in suggestions if s.default_on}, source)
    clean, log = recipe.apply(df)
    after = profile_dataframe(clean)
    return clean, recipe, before, after, log


__all__ = [
    "load_csv", "profile_dataframe", "DatasetProfile", "ColumnProfile", "suggest_fixes", "Suggestion",
    "STAGES", "Recipe", "comparison_table", "html_report", "key_columns", "auto_clean",
]
