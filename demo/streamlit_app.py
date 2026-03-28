"""
Streamlit demo application for Project Risk Assessment.

This interactive demo showcases the risk assessment capabilities including
Monte Carlo simulation, mitigation optimization, and visualization.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from models.risk_assessment import RiskAssessmentEngine, RiskFactor
from data.data_generator import ProjectRiskDataGenerator
from eval.evaluation import RiskAssessmentEvaluator
from viz.visualization import RiskVisualizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Project Risk Assessment System",
    page_icon="⚠️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .disclaimer {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #dee2e6;
        margin: 0.5rem 0;
    }
    .risk-high {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
    }
    .risk-medium {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
    }
    .risk-low {
        background-color: #e8f5e8;
        border-left: 4px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">Project Risk Assessment System</h1>', unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div class="disclaimer">
        <h4>⚠️ IMPORTANT DISCLAIMER</h4>
        <p><strong>This is an experimental research/educational tool.</strong> 
        Do not use for automated decision-making without human review and validation. 
        All risk assessments should be reviewed by qualified project managers and risk professionals.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        # Project parameters
        st.subheader("Project Parameters")
        project_complexity = st.selectbox(
            "Project Complexity",
            ["low", "medium", "high"],
            index=1
        )
        
        n_risks = st.slider(
            "Number of Risks",
            min_value=5,
            max_value=30,
            value=15
        )
        
        # Simulation parameters
        st.subheader("Simulation Parameters")
        n_simulations = st.slider(
            "Monte Carlo Simulations",
            min_value=1000,
            max_value=50000,
            value=10000,
            step=1000
        )
        
        correlation_strength = st.slider(
            "Risk Correlation Strength",
            min_value=0.0,
            max_value=0.8,
            value=0.3,
            step=0.1
        )
        
        # Mitigation parameters
        st.subheader("Mitigation Parameters")
        budget_constraint = st.number_input(
            "Mitigation Budget ($)",
            min_value=0,
            max_value=1000000,
            value=100000,
            step=10000
        )
        
        optimization_method = st.selectbox(
            "Optimization Method",
            ["greedy", "linear_programming"],
            index=0
        )
    
    # Main content
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Risk Overview", 
        "Monte Carlo Analysis", 
        "Mitigation Strategy", 
        "Sensitivity Analysis",
        "Model Evaluation"
    ])
    
    # Generate data
    if st.sidebar.button("Generate New Risk Assessment", type="primary"):
        st.session_state.regenerate = True
    
    if 'regenerate' not in st.session_state or st.session_state.regenerate:
        generate_risk_data(project_complexity, n_risks)
        st.session_state.regenerate = False
    
    # Tab 1: Risk Overview
    with tab1:
        display_risk_overview()
    
    # Tab 2: Monte Carlo Analysis
    with tab2:
        display_monte_carlo_analysis(n_simulations, correlation_strength)
    
    # Tab 3: Mitigation Strategy
    with tab3:
        display_mitigation_strategy(budget_constraint, optimization_method)
    
    # Tab 4: Sensitivity Analysis
    with tab4:
        display_sensitivity_analysis()
    
    # Tab 5: Model Evaluation
    with tab5:
        display_model_evaluation()


def generate_risk_data(complexity: str, n_risks: int) -> None:
    """Generate risk data and store in session state."""
    
    # Initialize data generator
    generator = ProjectRiskDataGenerator()
    
    # Generate risks
    risks_data = generator.generate_project_risks(n_risks, complexity)
    
    # Initialize risk assessment engine
    engine = RiskAssessmentEngine()
    
    # Add risks to engine
    for risk_data in risks_data:
        risk_factor = RiskFactor(
            name=risk_data['name'],
            probability=risk_data['probability'],
            impact=risk_data['impact'],
            category=risk_data['category'],
            mitigation_cost=risk_data['mitigation_cost'],
            mitigation_effectiveness=risk_data['mitigation_effectiveness'],
            dependencies=risk_data['dependencies']
        )
        engine.add_risk_factor(risk_factor)
    
    # Store in session state
    st.session_state.engine = engine
    st.session_state.risks_data = risks_data
    st.session_state.basic_scores = engine.calculate_basic_risk_score()


def display_risk_overview() -> None:
    """Display risk overview tab."""
    
    if 'basic_scores' not in st.session_state:
        st.warning("Please generate risk data first.")
        return
    
    basic_scores = st.session_state.basic_scores
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Risks",
            len(basic_scores),
            delta=None
        )
    
    with col2:
        avg_risk_score = basic_scores['Risk Score'].mean()
        st.metric(
            "Average Risk Score",
            f"{avg_risk_score:.3f}",
            delta=None
        )
    
    with col3:
        high_risk_count = len(basic_scores[basic_scores['Risk Score'] > 0.6])
        st.metric(
            "High Risk Count",
            high_risk_count,
            delta=None
        )
    
    with col4:
        total_mitigation_cost = basic_scores['Mitigation Cost'].sum()
        st.metric(
            "Total Mitigation Cost",
            f"${total_mitigation_cost:,.0f}" if not pd.isna(total_mitigation_cost) else "N/A",
            delta=None
        )
    
    # Risk matrix plot
    st.subheader("Risk Matrix")
    
    fig = px.scatter(
        basic_scores,
        x='Probability',
        y='Impact',
        color='Risk Score',
        size='Risk Score',
        hover_data=['Risk', 'Category', 'Mitigation Cost'],
        color_continuous_scale='RdYlBu_r',
        title="Project Risk Matrix"
    )
    
    # Add risk zones
    fig.add_hline(y=0.6, line_dash="dash", line_color="red", opacity=0.5)
    fig.add_vline(x=0.6, line_dash="dash", line_color="red", opacity=0.5)
    
    fig.update_layout(
        xaxis_title="Probability",
        yaxis_title="Impact",
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Risk table
    st.subheader("Risk Assessment Table")
    
    # Add risk level styling
    def style_risk_level(row):
        if row['Risk Score'] > 0.6:
            return ['risk-high'] * len(row)
        elif row['Risk Score'] > 0.3:
            return ['risk-medium'] * len(row)
        else:
            return ['risk-low'] * len(row)
    
    styled_df = basic_scores.style.apply(style_risk_level, axis=1)
    st.dataframe(styled_df, use_container_width=True)
    
    # Risk distribution by category
    st.subheader("Risk Distribution by Category")
    
    category_counts = basic_scores['Category'].value_counts()
    fig_bar = px.bar(
        x=category_counts.index,
        y=category_counts.values,
        title="Number of Risks by Category",
        labels={'x': 'Category', 'y': 'Count'}
    )
    st.plotly_chart(fig_bar, use_container_width=True)


def display_monte_carlo_analysis(n_simulations: int, correlation_strength: float) -> None:
    """Display Monte Carlo analysis tab."""
    
    if 'engine' not in st.session_state:
        st.warning("Please generate risk data first.")
        return
    
    engine = st.session_state.engine
    
    # Run Monte Carlo simulation
    with st.spinner("Running Monte Carlo simulation..."):
        mc_results = engine.monte_carlo_simulation(n_simulations, correlation_strength)
    
    st.session_state.mc_results = mc_results
    
    # Summary statistics
    st.subheader("Simulation Summary")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Mean Total Risk",
            f"{mc_results['total_risk_mean']:.3f}",
            delta=None
        )
    
    with col2:
        st.metric(
            "Risk Standard Deviation",
            f"{mc_results['total_risk_std']:.3f}",
            delta=None
        )
    
    with col3:
        st.metric(
            "95th Percentile Risk",
            f"{mc_results['total_risk_percentiles']['95th']:.3f}",
            delta=None
        )
    
    # Risk distribution plot
    st.subheader("Total Risk Distribution")
    
    total_risks = mc_results['simulation_data']['total_risks']
    
    fig_hist = px.histogram(
        x=total_risks,
        nbins=50,
        title="Monte Carlo Simulation Results",
        labels={'x': 'Total Project Risk', 'y': 'Frequency'}
    )
    
    # Add percentile lines
    percentiles = mc_results['total_risk_percentiles']
    for pct, value in percentiles.items():
        fig_hist.add_vline(
            x=value,
            line_dash="dash",
            annotation_text=f"{pct}: {value:.3f}",
            annotation_position="top"
        )
    
    st.plotly_chart(fig_hist, use_container_width=True)
    
    # Risk factor contributions
    st.subheader("Risk Factor Contributions")
    
    contributions = mc_results['risk_factor_contributions']
    contrib_data = []
    
    for risk_name, contrib in contributions.items():
        contrib_data.append({
            'Risk': risk_name,
            'Mean Contribution': contrib['mean_contribution'],
            'Max Contribution': contrib['max_contribution']
        })
    
    contrib_df = pd.DataFrame(contrib_data)
    contrib_df = contrib_df.sort_values('Mean Contribution', ascending=True)
    
    fig_contrib = px.bar(
        contrib_df,
        x='Mean Contribution',
        y='Risk',
        orientation='h',
        title="Risk Factor Contributions",
        labels={'Mean Contribution': 'Mean Contribution to Total Risk'}
    )
    
    st.plotly_chart(fig_contrib, use_container_width=True)
    
    # Cumulative probability
    st.subheader("Cumulative Risk Distribution")
    
    sorted_risks = np.sort(total_risks)
    cumulative_prob = np.arange(1, len(sorted_risks) + 1) / len(sorted_risks)
    
    fig_cum = px.line(
        x=sorted_risks,
        y=cumulative_prob,
        title="Cumulative Risk Distribution",
        labels={'x': 'Total Project Risk', 'y': 'Cumulative Probability'}
    )
    
    st.plotly_chart(fig_cum, use_container_width=True)


def display_mitigation_strategy(budget: float, method: str) -> None:
    """Display mitigation strategy tab."""
    
    if 'engine' not in st.session_state:
        st.warning("Please generate risk data first.")
        return
    
    engine = st.session_state.engine
    
    # Run optimization
    with st.spinner("Optimizing mitigation strategy..."):
        opt_results = engine.optimize_mitigation_strategy(budget, method)
    
    st.session_state.opt_results = opt_results
    
    # Optimization results
    st.subheader("Mitigation Strategy Results")
    
    if 'error' in opt_results:
        st.error(f"Optimization failed: {opt_results['error']}")
        return
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Selected Risks",
            len(opt_results['selected_risks']),
            delta=None
        )
    
    with col2:
        st.metric(
            "Total Cost",
            f"${opt_results['total_cost']:,.0f}",
            delta=None
        )
    
    with col3:
        st.metric(
            "Risk Reduction",
            f"{opt_results['total_risk_reduction']:.3f}",
            delta=None
        )
    
    with col4:
        st.metric(
            "Cost Effectiveness",
            f"{opt_results['cost_effectiveness']:.3f}",
            delta=None
        )
    
    # Selected risks table
    if opt_results['selected_risks']:
        st.subheader("Selected Risks for Mitigation")
        
        basic_scores = st.session_state.basic_scores
        selected_risks_df = basic_scores[
            basic_scores['Risk'].isin(opt_results['selected_risks'])
        ].copy()
        
        st.dataframe(selected_risks_df, use_container_width=True)
        
        # Cost-effectiveness plot
        st.subheader("Cost-Effectiveness Analysis")
        
        mitigatable_risks = basic_scores.dropna(subset=['Mitigation Cost', 'Mitigation Effectiveness'])
        
        if not mitigatable_risks.empty:
            fig_scatter = px.scatter(
                mitigatable_risks,
                x='Mitigation Cost',
                y='Mitigation Effectiveness',
                color='Risk Score',
                size='Risk Score',
                hover_data=['Risk', 'Category'],
                color_continuous_scale='RdYlBu_r',
                title="Risk Mitigation Cost-Effectiveness"
            )
            
            # Highlight selected risks
            selected_data = mitigatable_risks[mitigatable_risks['Risk'].isin(opt_results['selected_risks'])]
            if not selected_data.empty:
                fig_scatter.add_trace(
                    go.Scatter(
                        x=selected_data['Mitigation Cost'],
                        y=selected_data['Mitigation Effectiveness'],
                        mode='markers',
                        marker=dict(
                            size=20,
                            color='red',
                            symbol='star'
                        ),
                        name='Selected Risks',
                        showlegend=True
                    )
                )
            
            st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.warning("No risks selected for mitigation within the given budget.")


def display_sensitivity_analysis() -> None:
    """Display sensitivity analysis tab."""
    
    if 'engine' not in st.session_state:
        st.warning("Please generate risk data first.")
        return
    
    engine = st.session_state.engine
    
    # Run sensitivity analysis
    with st.spinner("Performing sensitivity analysis..."):
        sensitivity_data = engine.sensitivity_analysis()
    
    st.session_state.sensitivity_data = sensitivity_data
    
    # Sensitivity summary
    st.subheader("Sensitivity Analysis Summary")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            "Most Sensitive Risk",
            sensitivity_data.iloc[0]['Risk'],
            delta=None
        )
    
    with col2:
        st.metric(
            "Highest Sensitivity Score",
            f"{sensitivity_data.iloc[0]['Total_Sensitivity']:.3f}",
            delta=None
        )
    
    # Sensitivity chart
    st.subheader("Risk Sensitivity Rankings")
    
    top_risks = sensitivity_data.head(10)
    
    fig_sens = px.bar(
        top_risks,
        x='Total_Sensitivity',
        y='Risk',
        orientation='h',
        title="Top 10 Most Sensitive Risks",
        labels={'Total_Sensitivity': 'Total Sensitivity Score'}
    )
    
    st.plotly_chart(fig_sens, use_container_width=True)
    
    # Sensitivity comparison
    st.subheader("Probability vs Impact Sensitivity")
    
    fig_comp = px.scatter(
        sensitivity_data,
        x='Probability_Sensitivity',
        y='Impact_Sensitivity',
        color='Total_Sensitivity',
        size='Total_Sensitivity',
        hover_data=['Risk'],
        color_continuous_scale='viridis',
        title="Sensitivity Comparison: Probability vs Impact"
    )
    
    st.plotly_chart(fig_comp, use_container_width=True)
    
    # Detailed sensitivity table
    st.subheader("Detailed Sensitivity Analysis")
    st.dataframe(sensitivity_data, use_container_width=True)


def display_model_evaluation() -> None:
    """Display model evaluation tab."""
    
    if 'engine' not in st.session_state:
        st.warning("Please generate risk data first.")
        return
    
    engine = st.session_state.engine
    
    # Generate comprehensive report
    with st.spinner("Generating evaluation report..."):
        report = engine.generate_risk_report()
    
    st.session_state.report = report
    
    # Evaluation summary
    st.subheader("Model Performance Summary")
    
    # Basic metrics
    basic_scores = report['basic_risk_scores']
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Risk Identification Rate",
            f"{len(basic_scores[basic_scores['Risk Score'] > 0.6]) / len(basic_scores):.1%}",
            delta=None
        )
    
    with col2:
        st.metric(
            "Average Risk Score",
            f"{basic_scores['Risk Score'].mean():.3f}",
            delta=None
        )
    
    with col3:
        st.metric(
            "Risk Score Standard Deviation",
            f"{basic_scores['Risk Score'].std():.3f}",
            delta=None
        )
    
    with col4:
        st.metric(
            "Risk Categories Covered",
            len(basic_scores['Category'].unique()),
            delta=None
        )
    
    # Monte Carlo evaluation
    if 'mc_results' in st.session_state:
        st.subheader("Monte Carlo Simulation Evaluation")
        
        mc_results = st.session_state['mc_results']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Simulation Confidence",
                f"{(1 - mc_results['total_risk_std'] / mc_results['total_risk_mean']):.1%}",
                delta=None
            )
        
        with col2:
            st.metric(
                "Risk Range",
                f"{mc_results['total_risk_percentiles']['95th'] - mc_results['total_risk_percentiles']['5th']:.3f}",
                delta=None
            )
        
        with col3:
            st.metric(
                "Risk Concentration",
                f"{max([c['mean_contribution'] for c in mc_results['risk_factor_contributions'].values()]):.3f}",
                delta=None
            )
    
    # Category analysis
    st.subheader("Risk Category Analysis")
    
    category_summary = report['category_summary']
    st.dataframe(category_summary, use_container_width=True)
    
    # Recommendations
    st.subheader("Recommendations")
    
    recommendations = [
        "Monitor high-risk factors closely and implement mitigation strategies",
        "Consider risk correlation effects in project planning",
        "Regularly update risk assessments as project progresses",
        "Implement early warning systems for critical risk factors",
        "Develop contingency plans for high-impact risks"
    ]
    
    for i, rec in enumerate(recommendations, 1):
        st.write(f"{i}. {rec}")


if __name__ == "__main__":
    main()
