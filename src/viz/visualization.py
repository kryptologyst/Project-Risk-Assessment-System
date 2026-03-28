"""
Visualization utilities for project risk assessment.

This module provides comprehensive visualization capabilities including
risk dashboards, Monte Carlo plots, and interactive charts.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

logger = logging.getLogger(__name__)


class RiskVisualizer:
    """
    Comprehensive visualization class for project risk assessment.
    
    Provides various chart types including risk matrices, Monte Carlo plots,
    trend analysis, and interactive dashboards.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)) -> None:
        """
        Initialize the visualizer.
        
        Args:
            figsize: Default figure size for matplotlib plots
        """
        self.figsize = figsize
        
    def plot_risk_matrix(
        self, 
        risk_data: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Create a risk matrix plot showing probability vs impact.
        
        Args:
            risk_data: DataFrame with risk information
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create scatter plot
        scatter = ax.scatter(
            risk_data['Probability'], 
            risk_data['Impact'],
            c=risk_data['Risk Score'],
            s=100,
            alpha=0.7,
            cmap='RdYlBu_r'
        )
        
        # Add colorbar
        cbar = plt.colorbar(scatter)
        cbar.set_label('Risk Score')
        
        # Add risk names as annotations
        for i, row in risk_data.iterrows():
            ax.annotate(
                row['Risk'], 
                (row['Probability'], row['Impact']),
                xytext=(5, 5), 
                textcoords='offset points',
                fontsize=8,
                alpha=0.8
            )
            
        # Add risk zones
        ax.axhline(y=0.6, color='red', linestyle='--', alpha=0.5, label='High Impact')
        ax.axvline(x=0.6, color='red', linestyle='--', alpha=0.5, label='High Probability')
        
        ax.set_xlabel('Probability')
        ax.set_ylabel('Impact')
        ax.set_title('Project Risk Matrix')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
        
    def plot_risk_distribution(
        self, 
        risk_data: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot risk score distribution by category.
        
        Args:
            risk_data: DataFrame with risk information
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Risk score distribution
        ax1.hist(risk_data['Risk Score'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_xlabel('Risk Score')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Risk Score Distribution')
        ax1.grid(True, alpha=0.3)
        
        # Risk scores by category
        category_data = risk_data.groupby('Category')['Risk Score'].agg(['mean', 'std', 'count'])
        
        bars = ax2.bar(category_data.index, category_data['mean'], 
                      yerr=category_data['std'], capsize=5, alpha=0.7)
        ax2.set_xlabel('Risk Category')
        ax2.set_ylabel('Average Risk Score')
        ax2.set_title('Average Risk Score by Category')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # Add count labels on bars
        for i, (bar, count) in enumerate(zip(bars, category_data['count'])):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'n={count}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
        
    def plot_monte_carlo_results(
        self, 
        simulation_results: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot Monte Carlo simulation results.
        
        Args:
            simulation_results: Results from Monte Carlo simulation
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Total risk distribution
        total_risks = simulation_results['simulation_data']['total_risks']
        ax1.hist(total_risks, bins=50, alpha=0.7, color='lightblue', edgecolor='black')
        ax1.axvline(np.mean(total_risks), color='red', linestyle='--', label=f'Mean: {np.mean(total_risks):.3f}')
        ax1.axvline(np.percentile(total_risks, 95), color='orange', linestyle='--', label=f'95th percentile: {np.percentile(total_risks, 95):.3f}')
        ax1.set_xlabel('Total Project Risk')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Monte Carlo Simulation: Total Risk Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Risk factor contributions
        contributions = simulation_results['risk_factor_contributions']
        risk_names = list(contributions.keys())
        mean_contributions = [contrib['mean_contribution'] for contrib in contributions.values()]
        
        bars = ax2.bar(range(len(risk_names)), mean_contributions, alpha=0.7, color='lightcoral')
        ax2.set_xlabel('Risk Factors')
        ax2.set_ylabel('Mean Contribution')
        ax2.set_title('Risk Factor Contributions')
        ax2.set_xticks(range(len(risk_names)))
        ax2.set_xticklabels(risk_names, rotation=45, ha='right')
        ax2.grid(True, alpha=0.3)
        
        # Cumulative probability
        sorted_risks = np.sort(total_risks)
        cumulative_prob = np.arange(1, len(sorted_risks) + 1) / len(sorted_risks)
        ax3.plot(sorted_risks, cumulative_prob, linewidth=2, color='green')
        ax3.set_xlabel('Total Project Risk')
        ax3.set_ylabel('Cumulative Probability')
        ax3.set_title('Cumulative Risk Distribution')
        ax3.grid(True, alpha=0.3)
        
        # Risk scenario analysis
        percentiles = [5, 25, 50, 75, 95]
        percentile_values = [np.percentile(total_risks, p) for p in percentiles]
        
        ax4.bar([f'{p}th' for p in percentiles], percentile_values, alpha=0.7, color='purple')
        ax4.set_xlabel('Percentile')
        ax4.set_ylabel('Risk Value')
        ax4.set_title('Risk Percentiles')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
        
    def plot_mitigation_analysis(
        self, 
        risk_data: pd.DataFrame,
        optimization_results: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot risk mitigation analysis.
        
        Args:
            risk_data: DataFrame with risk information
            optimization_results: Results from mitigation optimization
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Cost-effectiveness scatter plot
        mitigatable_risks = risk_data.dropna(subset=['Mitigation Cost', 'Mitigation Effectiveness'])
        
        if not mitigatable_risks.empty:
            scatter = ax1.scatter(
                mitigatable_risks['Mitigation Cost'],
                mitigatable_risks['Mitigation Effectiveness'],
                c=mitigatable_risks['Risk Score'],
                s=100,
                alpha=0.7,
                cmap='RdYlBu_r'
            )
            
            # Highlight selected risks
            selected_risks = optimization_results.get('selected_risks', [])
            for i, row in mitigatable_risks.iterrows():
                if row['Risk'] in selected_risks:
                    ax1.scatter(row['Mitigation Cost'], row['Mitigation Effectiveness'],
                              s=150, c='red', marker='*', alpha=0.8)
                    
            ax1.set_xlabel('Mitigation Cost')
            ax1.set_ylabel('Mitigation Effectiveness')
            ax1.set_title('Risk Mitigation Cost-Effectiveness')
            ax1.grid(True, alpha=0.3)
            
            # Add colorbar
            cbar = plt.colorbar(scatter)
            cbar.set_label('Risk Score')
            
        # Budget allocation pie chart
        if 'selected_risks' in optimization_results:
            selected_data = mitigatable_risks[mitigatable_risks['Risk'].isin(selected_risks)]
            
            if not selected_data.empty:
                ax2.pie(selected_data['Mitigation Cost'], 
                       labels=selected_data['Risk'],
                       autopct='%1.1f%%',
                       startangle=90)
                ax2.set_title('Budget Allocation for Selected Mitigations')
                
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
        
    def plot_sensitivity_analysis(
        self, 
        sensitivity_data: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot sensitivity analysis results.
        
        Args:
            sensitivity_data: DataFrame with sensitivity metrics
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Sensitivity tornado chart
        top_risks = sensitivity_data.head(10)
        
        y_pos = np.arange(len(top_risks))
        ax1.barh(y_pos, top_risks['Total_Sensitivity'], alpha=0.7, color='lightblue')
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(top_risks['Risk'])
        ax1.set_xlabel('Total Sensitivity')
        ax1.set_title('Risk Sensitivity Analysis (Top 10)')
        ax1.grid(True, alpha=0.3)
        
        # Probability vs Impact sensitivity
        scatter = ax2.scatter(
            top_risks['Probability_Sensitivity'],
            top_risks['Impact_Sensitivity'],
            c=top_risks['Total_Sensitivity'],
            s=100,
            alpha=0.7,
            cmap='viridis'
        )
        
        ax2.set_xlabel('Probability Sensitivity')
        ax2.set_ylabel('Impact Sensitivity')
        ax2.set_title('Sensitivity Comparison')
        ax2.grid(True, alpha=0.3)
        
        # Add risk names as annotations
        for i, row in top_risks.iterrows():
            ax2.annotate(
                row['Risk'], 
                (row['Probability_Sensitivity'], row['Impact_Sensitivity']),
                xytext=(5, 5), 
                textcoords='offset points',
                fontsize=8,
                alpha=0.8
            )
            
        # Add colorbar
        cbar = plt.colorbar(scatter)
        cbar.set_label('Total Sensitivity')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
        
    def create_interactive_dashboard(
        self, 
        risk_data: pd.DataFrame,
        simulation_results: Dict[str, Any],
        optimization_results: Dict[str, Any]
    ) -> go.Figure:
        """
        Create an interactive Plotly dashboard.
        
        Args:
            risk_data: DataFrame with risk information
            simulation_results: Monte Carlo simulation results
            optimization_results: Mitigation optimization results
            
        Returns:
            Plotly figure
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Risk Matrix', 'Risk Distribution', 'Monte Carlo Results', 'Mitigation Analysis'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Risk matrix
        fig.add_trace(
            go.Scatter(
                x=risk_data['Probability'],
                y=risk_data['Impact'],
                mode='markers+text',
                text=risk_data['Risk'],
                textposition='top center',
                marker=dict(
                    size=risk_data['Risk Score'] * 20,
                    color=risk_data['Risk Score'],
                    colorscale='RdYlBu_r',
                    showscale=True,
                    colorbar=dict(title="Risk Score")
                ),
                name='Risks'
            ),
            row=1, col=1
        )
        
        # Risk distribution by category
        category_counts = risk_data['Category'].value_counts()
        fig.add_trace(
            go.Bar(
                x=category_counts.index,
                y=category_counts.values,
                name='Risk Count by Category'
            ),
            row=1, col=2
        )
        
        # Monte Carlo histogram
        total_risks = simulation_results['simulation_data']['total_risks']
        fig.add_trace(
            go.Histogram(
                x=total_risks,
                nbinsx=50,
                name='Risk Distribution'
            ),
            row=2, col=1
        )
        
        # Mitigation cost-effectiveness
        mitigatable_risks = risk_data.dropna(subset=['Mitigation Cost', 'Mitigation Effectiveness'])
        if not mitigatable_risks.empty:
            fig.add_trace(
                go.Scatter(
                    x=mitigatable_risks['Mitigation Cost'],
                    y=mitigatable_risks['Mitigation Effectiveness'],
                    mode='markers',
                    text=mitigatable_risks['Risk'],
                    marker=dict(
                        size=mitigatable_risks['Risk Score'] * 20,
                        color=mitigatable_risks['Risk Score'],
                        colorscale='RdYlBu_r'
                    ),
                    name='Mitigation Options'
                ),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text="Project Risk Assessment Dashboard",
            showlegend=False,
            height=800
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Probability", row=1, col=1)
        fig.update_yaxes(title_text="Impact", row=1, col=1)
        fig.update_xaxes(title_text="Category", row=1, col=2)
        fig.update_yaxes(title_text="Count", row=1, col=2)
        fig.update_xaxes(title_text="Total Risk", row=2, col=1)
        fig.update_yaxes(title_text="Frequency", row=2, col=1)
        fig.update_xaxes(title_text="Mitigation Cost", row=2, col=2)
        fig.update_yaxes(title_text="Mitigation Effectiveness", row=2, col=2)
        
        return fig
        
    def save_all_plots(
        self, 
        risk_data: pd.DataFrame,
        simulation_results: Dict[str, Any],
        optimization_results: Dict[str, Any],
        sensitivity_data: pd.DataFrame,
        output_dir: str = "assets/plots/"
    ) -> Dict[str, str]:
        """
        Save all visualization plots to files.
        
        Args:
            risk_data: DataFrame with risk information
            simulation_results: Monte Carlo simulation results
            optimization_results: Mitigation optimization results
            sensitivity_data: Sensitivity analysis data
            output_dir: Directory to save plots
            
        Returns:
            Dictionary with plot file paths
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        plot_paths = {}
        
        # Generate and save all plots
        fig1 = self.plot_risk_matrix(risk_data)
        plot_paths['risk_matrix'] = os.path.join(output_dir, 'risk_matrix.png')
        fig1.savefig(plot_paths['risk_matrix'], dpi=300, bbox_inches='tight')
        plt.close(fig1)
        
        fig2 = self.plot_risk_distribution(risk_data)
        plot_paths['risk_distribution'] = os.path.join(output_dir, 'risk_distribution.png')
        fig2.savefig(plot_paths['risk_distribution'], dpi=300, bbox_inches='tight')
        plt.close(fig2)
        
        fig3 = self.plot_monte_carlo_results(simulation_results)
        plot_paths['monte_carlo'] = os.path.join(output_dir, 'monte_carlo_results.png')
        fig3.savefig(plot_paths['monte_carlo'], dpi=300, bbox_inches='tight')
        plt.close(fig3)
        
        fig4 = self.plot_mitigation_analysis(risk_data, optimization_results)
        plot_paths['mitigation_analysis'] = os.path.join(output_dir, 'mitigation_analysis.png')
        fig4.savefig(plot_paths['mitigation_analysis'], dpi=300, bbox_inches='tight')
        plt.close(fig4)
        
        fig5 = self.plot_sensitivity_analysis(sensitivity_data)
        plot_paths['sensitivity_analysis'] = os.path.join(output_dir, 'sensitivity_analysis.png')
        fig5.savefig(plot_paths['sensitivity_analysis'], dpi=300, bbox_inches='tight')
        plt.close(fig5)
        
        # Save interactive dashboard
        interactive_fig = self.create_interactive_dashboard(risk_data, simulation_results, optimization_results)
        plot_paths['interactive_dashboard'] = os.path.join(output_dir, 'interactive_dashboard.html')
        interactive_fig.write_html(plot_paths['interactive_dashboard'])
        
        logger.info(f"Saved {len(plot_paths)} plots to {output_dir}")
        
        return plot_paths
