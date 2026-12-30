from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import plotly.graph_objects as go
import streamlit as st


@dataclass(frozen=True)
class ChartPalette:
    """Theme-aware colors and dash/marker styles for accessible Plotly charts."""

    series_colors: tuple[str, ...]
    series_dashes: tuple[str, ...]
    series_symbols: tuple[str, ...]
    text_color: str
    muted_text: str
    grid_color: str
    zero_line_color: str
    plot_bg: str


LIGHT_PALETTE = ChartPalette(
    series_colors=("#176B60", "#3B5B7E", "#9A6B2F", "#6B5B95", "#525252"),
    series_dashes=("solid", "dash", "dot", "dashdot", "longdash"),
    series_symbols=("circle", "square", "diamond", "triangle-up", "cross"),
    text_color="#171717",
    muted_text="#525252",
    grid_color="rgba(23, 23, 23, 0.09)",
    zero_line_color="rgba(23, 23, 23, 0.25)",
    plot_bg="rgba(0, 0, 0, 0)",
)

DARK_PALETTE = ChartPalette(
    series_colors=("#80CBB9", "#7FA6D1", "#F5C36B", "#C4B5FD", "#B8B8B8"),
    series_dashes=("solid", "dash", "dot", "dashdot", "longdash"),
    series_symbols=("circle", "square", "diamond", "triangle-up", "cross"),
    text_color="#F2F2F2",
    muted_text="#B8B8B8",
    grid_color="rgba(242, 242, 242, 0.12)",
    zero_line_color="rgba(242, 242, 242, 0.30)",
    plot_bg="rgba(0, 0, 0, 0)",
)


def is_dark_theme() -> bool:
    """Detect whether the active Streamlit theme is dark without raising in headless tests."""
    try:
        theme_info = st.context.theme
        return getattr(theme_info, "type", "light") == "dark"
    except Exception:
        return False


def get_chart_palette() -> ChartPalette:
    """Return color-blind-friendly chart styling matched to the active UI theme."""
    return DARK_PALETTE if is_dark_theme() else LIGHT_PALETTE


def apply_geoecon_chart_layout(
    fig: go.Figure,
    *,
    yaxis_title: str = "",
    xaxis_title: str = "",
    height: int = 300,
) -> go.Figure:
    """Apply consistent spacing and hover layout while letting Streamlit live-theme text/grid colors."""
    fig.update_layout(
        title=None,
        height=height,
        margin=dict(l=10, r=10, t=42, b=28),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            size=12,
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            title_text="",
            font=dict(size=12),
        ),
        xaxis=dict(
            title=xaxis_title,
            showgrid=False,
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            zeroline=True,
            zerolinewidth=1,
        ),
    )
    return fig


def inject_global_styles() -> None:
    """Inject minimal theme-safe CSS for reading measure, composer rhythm, focus rings, and mobile safety."""
    dark = is_dark_theme()
    accent_text = "#80CBB9" if dark else "#176B60"
    warn_text = "#F5C36B" if dark else "#8A5100"
    err_text = "#FCA5A5" if dark else "#B42318"
    subtle_border = "#404040" if dark else "#E3E3E3"
    subtle_surface = "#2D2D2D" if dark else "#F2F2F2"

    st.markdown(
        f"""
        <style>
          :root {{
            --geoecon-font: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            --geoecon-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            --geoecon-reading-max: 780px;
            --geoecon-wide-max: 1120px;
            --geoecon-radius-sm: 8px;
            --geoecon-radius-md: 12px;
            --geoecon-radius-lg: 18px;
            --geoecon-radius-composer: 22px;
            --geoecon-transition: 150ms ease;
            --geoecon-accent-text: {accent_text};
            --geoecon-warn: {warn_text};
            --geoecon-err: {err_text};
            --geoecon-border: {subtle_border};
            --geoecon-subtle: {subtle_surface};
          }}

          html, body, [class*="stApp"] {{
            font-family: var(--geoecon-font);
          }}

          /* Keep main viewport tidy without hardcoding light/dark canvas */
          [data-testid="stMain"] .block-container {{
            padding-top: 3.75rem;
            padding-bottom: 3rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: var(--geoecon-wide-max);
          }}

          /* Centered reading column for Research Assistant workspace & composer */
          .st-key-geoecon_reading_shell,
          .st-key-geoecon_empty_shell,
          .st-key-geoecon_composer_shell {{
            max-width: var(--geoecon-reading-max);
            margin-left: auto;
            margin-right: auto;
          }}

          /* ChatGPT-inspired rounded composer surface */
          .st-key-geoecon_composer_box {{
            border-radius: var(--geoecon-radius-composer);
            padding: 0.35rem 0.5rem 0.45rem 0.5rem;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04);
            transition: border-color var(--geoecon-transition), box-shadow var(--geoecon-transition);
          }}

          .st-key-geoecon_composer_box:focus-within {{
            border-color: var(--geoecon-accent-text);
            box-shadow: 0 0 0 2px color-mix(in srgb, var(--geoecon-accent-text) 22%, transparent);
          }}

          .st-key-geoecon_composer_box textarea {{
            font-size: 0.98rem;
            line-height: 1.55;
          }}

          /* Comfortable prose measure inside chat messages */
          div[data-testid="stChatMessage"] {{
            padding-top: 0.65rem;
            padding-bottom: 0.65rem;
            border-radius: var(--geoecon-radius-lg);
          }}

          div[data-testid="stChatMessage"] p,
          div[data-testid="stChatMessage"] li {{
            font-size: 0.98rem;
            line-height: 1.65;
          }}

          div[data-testid="stChatMessage"] h1,
          div[data-testid="stChatMessage"] h2 {{
            margin-top: 1.25rem;
            margin-bottom: 0.55rem;
            line-height: 1.32;
          }}

          div[data-testid="stChatMessage"] h3 {{
            margin-top: 1rem;
            margin-bottom: 0.4rem;
            line-height: 1.35;
          }}

          /* Compact sidebar sizing and typography */
          [data-testid="stSidebar"] {{
            min-width: 240px;
            max-width: 268px;
          }}

          [data-testid="stSidebar"] .block-container {{
            padding-top: 1rem;
            padding-bottom: 1.25rem;
          }}

          [data-testid="stSidebar"] button[data-testid^="stBaseButton"] {{
            justify-content: flex-start !important;
            text-align: left;
            font-size: 0.9rem;
            padding-left: 0.75rem;
            padding-right: 0.75rem;
            border-radius: var(--geoecon-radius-sm);
            transition: background-color var(--geoecon-transition);
          }}

          [data-testid="stSidebar"] button[data-testid^="stBaseButton"] > div {{
            justify-content: flex-start !important;
            width: 100%;
          }}

          /* Empty state greeting */
          .geoecon-greeting {{
            text-align: center;
            margin: 2.2rem auto 1.35rem auto;
          }}

          .geoecon-greeting h1 {{
            font-size: 1.95rem;
            font-weight: 600;
            line-height: 1.25;
            letter-spacing: -0.02em;
            margin: 0 0 0.45rem 0;
          }}

          .geoecon-greeting p {{
            font-size: 0.95rem;
            line-height: 1.5;
            opacity: 0.78;
            margin: 0;
          }}

          /* Subtle inline metadata line under reports */
          .geoecon-meta-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem 1.1rem;
            font-size: 0.82rem;
            line-height: 1.45;
            opacity: 0.88;
            padding: 0.55rem 0.1rem 0.3rem 0.1rem;
            border-top: 1px solid var(--geoecon-border);
            margin-top: 0.9rem;
          }}

          .geoecon-meta-item strong {{
            font-weight: 600;
          }}

          /* Honest status tags pairing text with semantic color */
          .geoecon-status-tag {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.18rem 0.55rem;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid var(--geoecon-border);
            background: var(--geoecon-subtle);
          }}

          .geoecon-status-pass {{
            color: var(--geoecon-accent-text);
          }}

          .geoecon-status-warn {{
            color: var(--geoecon-warn);
          }}

          .geoecon-status-err {{
            color: var(--geoecon-err);
          }}

          .geoecon-disclaimer {{
            text-align: center;
            font-size: 0.78rem;
            line-height: 1.45;
            opacity: 0.75;
            margin-top: 0.65rem;
          }}

          .geoecon-sidebar-section-label {{
            font-size: 0.76rem;
            font-weight: 600;
            opacity: 0.72;
            margin: 0.85rem 0 0.3rem 0.25rem;
          }}

          .geoecon-brand-header {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
            padding: 0.15rem 0.25rem 0.6rem 0.25rem;
          }}

          .geoecon-brand-mark {{
            width: 28px;
            height: 28px;
            border-radius: 7px;
            background: #176B60;
            color: #FFFFFF;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            flex-shrink: 0;
          }}

          .geoecon-brand-name {{
            font-size: 1.12rem;
            font-weight: 600;
            line-height: 1.2;
          }}

          .geoecon-brand-sub {{
            font-size: 0.76rem;
            opacity: 0.75;
            line-height: 1.25;
          }}

          /* Visible keyboard focus ring on interactive controls */
          button:focus-visible,
          a:focus-visible,
          textarea:focus-visible,
          input:focus-visible,
          select:focus-visible,
          summary:focus-visible,
          [role="tab"]:focus-visible {{
            outline: 2px solid var(--geoecon-accent-text) !important;
            outline-offset: 2px !important;
          }}

          /* Responsive adjustments for tablets & mobile (390x844) */
          @media (max-width: 768px) {{
            [data-testid="stMain"] .block-container {{
              padding-left: 1rem;
              padding-right: 1rem;
              padding-top: 3.5rem;
              padding-bottom: 2.25rem;
            }}

            .geoecon-greeting {{
              margin: 1rem auto 1rem auto;
            }}

            .geoecon-greeting h1 {{
              font-size: 1.5rem;
            }}

            [data-testid="stMain"] button[data-testid^="stBaseButton"],
            [data-testid="stSidebar"] button[data-testid^="stBaseButton"],
            [data-testid="stMain"] [role="tab"],
            [data-testid="stMain"] [data-baseweb="tab"],
            [data-testid="stMain"] [data-testid="stSelectbox"] div:has(> [role="combobox"]),
            [data-testid="stSidebar"] [data-testid="stSelectbox"] div:has(> [role="combobox"]),
            [data-testid="stMain"] [data-testid="stSelectbox"] [role="combobox"],
            [data-testid="stSidebar"] [data-testid="stSelectbox"] [role="combobox"],
            [data-testid="stMain"] summary {{
              min-height: 44px !important;
              align-items: center;
            }}

            [data-testid="stMain"] {{
              overflow-x: clip;
            }}
          }}

          /* Respect reduced motion preference */
          @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
              animation-duration: 0.01ms !important;
              animation-iteration-count: 1 !important;
              transition-duration: 0.01ms !important;
            }}
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )
