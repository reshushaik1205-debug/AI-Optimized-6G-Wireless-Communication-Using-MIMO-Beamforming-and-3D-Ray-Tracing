"""Interactive Plotly visualizations for AI Training, Optimization, and Research Comparison."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def plot_mlp_training_curves(train_loss: list[float], val_loss: list[float]) -> go.Figure:
    """Plot MLP training and validation MSE loss curves over epochs."""
    fig = go.Figure()
    epochs = list(range(1, len(train_loss) + 1))
    fig.add_trace(go.Scatter(x=epochs, y=train_loss, mode="lines", name="Training Loss (MSE)", line=dict(width=2.5)))
    if val_loss:
        fig.add_trace(go.Scatter(x=epochs, y=val_loss, mode="lines", name="Validation Loss (MSE)", line=dict(width=2.5, dash="dash")))
    fig.update_layout(
        title="MLP Neural Network Training & Validation Loss",
        xaxis_title="Epoch",
        yaxis_title="Normalized MSE Loss",
        template="plotly_white",
        height=370,
        margin=dict(l=55, r=25, t=55, b=50),
    )
    return fig


def plot_ai_model_metrics(metrics_df: pd.DataFrame) -> go.Figure:
    """Compare MAE, RMSE, and R^2 across Random Forest, Gradient Boosting, and MLP."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=metrics_df["model"], y=metrics_df["mae"], name="MAE"))
    fig.add_trace(go.Bar(x=metrics_df["model"], y=metrics_df["rmse"], name="RMSE"))
    fig.add_trace(go.Bar(x=metrics_df["model"], y=metrics_df["r2_score"], name="R² Score"))
    fig.update_layout(
        title="AI Regression Model Evaluation on Held-Out Test Split",
        xaxis_title="Model Architecture",
        yaxis_title="Metric Value",
        barmode="group",
        template="plotly_white",
        height=370,
        margin=dict(l=55, r=25, t=55, b=50),
    )
    return fig


def plot_ai_optimization_comparison(comp_df: pd.DataFrame) -> go.Figure:
    """Compare Default, Conventional BF, Numerical DE, and AI-Assisted Optimization."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=comp_df["method"], y=comp_df["spectral_efficiency_bps_hz"], name="Spectral Efficiency (bps/Hz)"))
    fig.add_trace(go.Bar(x=comp_df["method"], y=comp_df["sinr_db"], name="SINR (dB)"))
    fig.update_layout(
        title="Optimization Benchmark (Spectral Efficiency & SINR)",
        xaxis_title="Optimization Method",
        yaxis_title="Value",
        barmode="group",
        template="plotly_white",
        height=380,
        margin=dict(l=55, r=25, t=55, b=65),
    )
    return fig


def plot_research_stage_comparison(summary_df: pd.DataFrame, metric_col: str, title: str, y_title: str) -> go.Figure:
    """Generic bar chart with optional 95% CI error bars across the 6 research stages."""
    error_y = dict(type="data", array=summary_df["se_ci95_half_width"]) if metric_col == "se_mean_bps_hz" else None
    fig = go.Figure(
        data=go.Bar(
            x=summary_df["stage"],
            y=summary_df[metric_col],
            error_y=error_y,
            marker_color="#1f77b4",
            text=[f"{v:.2f}" for v in summary_df[metric_col]],
            textposition="auto",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Wireless Architecture Stage",
        yaxis_title=y_title,
        template="plotly_white",
        height=380,
        margin=dict(l=55, r=25, t=55, b=75),
    )
    return fig


def plot_research_los_nlos(los_nlos_df: pd.DataFrame) -> go.Figure:
    """Compare LoS vs. NLoS spectral efficiency across the 6 architecture stages."""
    fig = go.Figure()
    for cond in ("LoS", "NLoS"):
        sub = los_nlos_df[los_nlos_df["condition"] == cond]
        if not sub.empty:
            fig.add_trace(
                go.Bar(
                    x=sub["stage"],
                    y=sub["spectral_efficiency_bps_hz"],
                    name=cond,
                )
            )
    fig.update_layout(
        title="Performance Under LoS vs. NLoS Conditions",
        xaxis_title="Wireless Architecture Stage",
        yaxis_title="Mean Spectral Efficiency (bits/s/Hz)",
        barmode="group",
        template="plotly_white",
        height=390,
        margin=dict(l=55, r=25, t=55, b=75),
    )
    return fig
