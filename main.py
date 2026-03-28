#!/usr/bin/env python3
"""
Main script for Project Risk Assessment System.

This script provides a command-line interface for running risk assessments,
generating synthetic data, and performing evaluations.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from models.risk_assessment import RiskAssessmentEngine, RiskFactor
from data.data_generator import ProjectRiskDataGenerator
from eval.evaluation import RiskAssessmentEvaluator, create_leaderboard
from viz.visualization import RiskVisualizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        logger.warning(f"Config file {config_path} not found, using defaults")
        return {}


def generate_synthetic_data(
    n_projects: int = 50,
    n_historical: int = 200,
    output_dir: str = "data/"
) -> Dict[str, str]:
    """Generate synthetic project risk data."""
    logger.info("Generating synthetic project risk data...")
    
    generator = ProjectRiskDataGenerator()
    file_paths = generator.save_synthetic_data(
        output_dir=output_dir,
        n_projects=n_projects,
        n_historical=n_historical
    )
    
    logger.info(f"Generated data saved to: {file_paths}")
    return file_paths


def run_risk_assessment(
    risks_data: List[Dict[str, Any]],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """Run comprehensive risk assessment."""
    logger.info("Running risk assessment...")
    
    # Initialize engine
    engine = RiskAssessmentEngine(random_state=config.get('models', {}).get('monte_carlo', {}).get('random_state', 42))
    
    # Add risks
    for risk_data in risks_data:
        risk_factor = RiskFactor(
            name=risk_data['name'],
            probability=risk_data['probability'],
            impact=risk_data['impact'],
            category=risk_data['category'],
            mitigation_cost=risk_data.get('mitigation_cost'),
            mitigation_effectiveness=risk_data.get('mitigation_effectiveness'),
            dependencies=risk_data.get('dependencies')
        )
        engine.add_risk_factor(risk_factor)
    
    # Run assessment
    basic_scores = engine.calculate_basic_risk_score()
    
    mc_config = config.get('monte_carlo', {})
    mc_results = engine.monte_carlo_simulation(
        n_simulations=mc_config.get('default_simulations', 10000),
        correlation_strength=mc_config.get('correlation_strength', 0.3)
    )
    
    sensitivity = engine.sensitivity_analysis()
    
    mitigation_config = config.get('mitigation', {})
    optimization = engine.optimize_mitigation_strategy(
        budget_constraint=mitigation_config.get('default_budget', 100000),
        optimization_method=mitigation_config.get('optimization_methods', ['greedy'])[0]
    )
    
    # Generate comprehensive report
    report = engine.generate_risk_report()
    
    return {
        'basic_scores': basic_scores,
        'monte_carlo_results': mc_results,
        'sensitivity_analysis': sensitivity,
        'optimization_results': optimization,
        'comprehensive_report': report
    }


def evaluate_model_performance(
    assessment_results: Dict[str, Any],
    historical_data: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """Evaluate model performance."""
    logger.info("Evaluating model performance...")
    
    evaluator = RiskAssessmentEvaluator()
    
    # Calculate business KPIs
    kpis = evaluator.calculate_business_kpis(
        [{'risks': assessment_results['basic_scores'].to_dict('records')}],
        historical_data.to_dict('records') if historical_data is not None else None
    )
    
    # Evaluate Monte Carlo simulation
    mc_evaluation = evaluator.evaluate_monte_carlo_simulation(
        assessment_results['monte_carlo_results'],
        historical_data.to_dict('records') if historical_data is not None else None
    )
    
    return {
        'business_kpis': kpis,
        'monte_carlo_evaluation': mc_evaluation
    }


def create_visualizations(
    assessment_results: Dict[str, Any],
    output_dir: str = "assets/plots/"
) -> Dict[str, str]:
    """Create and save visualizations."""
    logger.info("Creating visualizations...")
    
    visualizer = RiskVisualizer()
    
    plot_paths = visualizer.save_all_plots(
        risk_data=assessment_results['basic_scores'],
        simulation_results=assessment_results['monte_carlo_results'],
        optimization_results=assessment_results['optimization_results'],
        sensitivity_data=assessment_results['sensitivity_analysis'],
        output_dir=output_dir
    )
    
    logger.info(f"Visualizations saved to: {plot_paths}")
    return plot_paths


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Project Risk Assessment System")
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--generate-data',
        action='store_true',
        help='Generate synthetic data'
    )
    
    parser.add_argument(
        '--n-projects',
        type=int,
        default=50,
        help='Number of projects to generate'
    )
    
    parser.add_argument(
        '--n-historical',
        type=int,
        default=200,
        help='Number of historical projects to generate'
    )
    
    parser.add_argument(
        '--data-file',
        type=str,
        help='Path to existing project data file'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='assets/',
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Create visualizations'
    )
    
    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Run model evaluation'
    )
    
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Launch Streamlit demo'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    try:
        if args.demo:
            # Launch Streamlit demo
            import subprocess
            demo_path = Path(__file__).parent / "demo" / "streamlit_app.py"
            subprocess.run([sys.executable, "-m", "streamlit", "run", str(demo_path)])
            return
        
        if args.generate_data:
            # Generate synthetic data
            generate_synthetic_data(
                n_projects=args.n_projects,
                n_historical=args.n_historical,
                output_dir="data/"
            )
        
        # Load project data
        if args.data_file:
            import json
            with open(args.data_file, 'r') as f:
                projects_data = json.load(f)
        else:
            # Use default synthetic data
            generator = ProjectRiskDataGenerator()
            projects_data = generator.generate_project_scenarios(n_projects=5)
        
        # Run risk assessment on first project
        if projects_data:
            project = projects_data[0]
            risks_data = project['risks']
            
            # Run assessment
            assessment_results = run_risk_assessment(risks_data, config)
            
            # Print summary
            print("\n" + "="*50)
            print("RISK ASSESSMENT SUMMARY")
            print("="*50)
            
            basic_scores = assessment_results['basic_scores']
            print(f"Total Risks: {len(basic_scores)}")
            print(f"Average Risk Score: {basic_scores['Risk Score'].mean():.3f}")
            print(f"High Risk Count: {len(basic_scores[basic_scores['Risk Score'] > 0.6])}")
            
            mc_results = assessment_results['monte_carlo_results']
            print(f"Monte Carlo Mean Risk: {mc_results['total_risk_mean']:.3f}")
            print(f"95th Percentile Risk: {mc_results['total_risk_percentiles']['95th']:.3f}")
            
            opt_results = assessment_results['optimization_results']
            if 'selected_risks' in opt_results:
                print(f"Selected Risks for Mitigation: {len(opt_results['selected_risks'])}")
                print(f"Total Mitigation Cost: ${opt_results['total_cost']:,.0f}")
                print(f"Risk Reduction: {opt_results['total_risk_reduction']:.3f}")
            
            # Save results
            results_file = Path(args.output_dir) / "assessment_results.json"
            import json
            with open(results_file, 'w') as f:
                # Convert DataFrames to dict for JSON serialization
                serializable_results = assessment_results.copy()
                serializable_results['basic_scores'] = basic_scores.to_dict('records')
                serializable_results['sensitivity_analysis'] = assessment_results['sensitivity_analysis'].to_dict('records')
                json.dump(serializable_results, f, indent=2, default=str)
            
            print(f"\nResults saved to: {results_file}")
            
            # Create visualizations
            if args.visualize:
                plots_dir = Path(args.output_dir) / "plots"
                plot_paths = create_visualizations(assessment_results, str(plots_dir))
                print(f"Visualizations saved to: {plots_dir}")
            
            # Run evaluation
            if args.evaluate:
                # Load historical data if available
                historical_file = Path("data/historical_projects.csv")
                historical_data = None
                if historical_file.exists():
                    historical_data = pd.read_csv(historical_file)
                
                evaluation_results = evaluate_model_performance(assessment_results, historical_data)
                
                eval_file = Path(args.output_dir) / "evaluation_results.json"
                with open(eval_file, 'w') as f:
                    json.dump(evaluation_results, f, indent=2, default=str)
                
                print(f"Evaluation results saved to: {eval_file}")
                
                # Print evaluation summary
                print("\n" + "="*50)
                print("EVALUATION SUMMARY")
                print("="*50)
                
                kpis = evaluation_results['business_kpis']
                print(f"Risk Identification Rate: {kpis.get('risk_identification_rate', 0):.1%}")
                print(f"Average Risk Score: {kpis.get('avg_risk_score', 0):.3f}")
                print(f"High Risk Percentage: {kpis.get('high_risk_percentage', 0):.1%}")
        
        else:
            print("No project data found. Use --generate-data or --data-file to provide data.")
    
    except Exception as e:
        logger.error(f"Error running risk assessment: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
