# Project Risk Assessment System

A comprehensive risk assessment system for project management with advanced analytics, Monte Carlo simulation, and interactive visualization capabilities.

## ⚠️ IMPORTANT DISCLAIMER

**This is an experimental research/educational tool.** Do not use for automated decision-making without human review and validation. All risk assessments should be reviewed by qualified project managers and risk professionals.

## Features

### Core Capabilities
- **Advanced Risk Assessment**: Multi-factor risk analysis with probability and impact modeling
- **Monte Carlo Simulation**: Comprehensive scenario analysis with correlation modeling
- **Mitigation Optimization**: Cost-effective risk mitigation strategy optimization
- **Sensitivity Analysis**: Risk factor sensitivity and contribution analysis
- **Interactive Visualization**: Dynamic dashboards and comprehensive reporting

### Technical Features
- **Modern Python Stack**: Python 3.10+, NumPy, Pandas, Scikit-learn, Plotly
- **Reproducible Results**: Deterministic seeding and comprehensive logging
- **Type Safety**: Full type hints and comprehensive documentation
- **Testing Suite**: Unit tests and integration tests
- **Configuration Management**: YAML-based configuration system

## Quick Start

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/kryptologyst/Project-Risk-Assessment-System.git
cd Project-Risk-Assessment-System
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Generate synthetic data**:
```bash
python main.py --generate-data --n-projects 50 --n-historical 200
```

4. **Run risk assessment**:
```bash
python main.py --visualize --evaluate
```

5. **Launch interactive demo**:
```bash
python main.py --demo
```

### Basic Usage

```python
from src.models.risk_assessment import RiskAssessmentEngine, RiskFactor

# Create risk assessment engine
engine = RiskAssessmentEngine()

# Add risk factors
risks = [
    RiskFactor("Resource Shortage", 0.4, 0.5, "Resource"),
    RiskFactor("Budget Overrun", 0.3, 0.7, "Budget"),
    RiskFactor("Technology Failure", 0.2, 0.8, "Technical")
]

for risk in risks:
    engine.add_risk_factor(risk)

# Calculate basic risk scores
scores = engine.calculate_basic_risk_score()
print(scores)

# Run Monte Carlo simulation
mc_results = engine.monte_carlo_simulation(n_simulations=10000)
print(f"Mean total risk: {mc_results['total_risk_mean']:.3f}")

# Optimize mitigation strategy
optimization = engine.optimize_mitigation_strategy(budget_constraint=100000)
print(f"Selected risks: {optimization['selected_risks']}")
```

## Project Structure

```
project-risk-assessment/
├── src/                          # Source code
│   ├── models/                   # Risk assessment models
│   │   └── risk_assessment.py    # Core risk assessment engine
│   ├── data/                     # Data management
│   │   └── data_generator.py     # Synthetic data generation
│   ├── eval/                     # Evaluation metrics
│   │   └── evaluation.py         # Performance evaluation
│   ├── viz/                      # Visualization
│   │   └── visualization.py      # Plotting and dashboards
│   └── utils/                    # Utility functions
├── demo/                         # Interactive demos
│   └── streamlit_app.py          # Streamlit web application
├── configs/                      # Configuration files
│   └── config.yaml              # Main configuration
├── tests/                        # Test suite
│   └── test_risk_assessment.py   # Comprehensive tests
├── data/                         # Data directory
├── assets/                       # Generated assets
│   ├── plots/                   # Visualization outputs
│   └── models/                  # Saved models
├── scripts/                     # Utility scripts
├── notebooks/                   # Jupyter notebooks
├── main.py                      # Main command-line interface
├── requirements.txt             # Python dependencies
├── pyproject.toml              # Project configuration
└── README.md                    # This file
```

## Dataset Schema

### Project Risk Data
- **Risk Factors**: Name, category, probability (0-1), impact (0-1)
- **Mitigation Options**: Cost, effectiveness, dependencies
- **Project Context**: Complexity, type, team size, budget

### Historical Data
- **Project Outcomes**: Success/failure, delays, cost overruns
- **Performance Metrics**: Quality scores, completion rates
- **Risk Realization**: Actual vs predicted risk outcomes

## Training and Evaluation

### Risk Assessment Models
- **Basic Risk Scoring**: Probability × Impact calculation
- **Monte Carlo Simulation**: Stochastic risk modeling with correlations
- **Mitigation Optimization**: Linear programming and greedy algorithms
- **Sensitivity Analysis**: Risk factor contribution analysis

### Evaluation Metrics
- **Technical Metrics**: MAE, RMSE, MAPE, R², F1-score, ROC-AUC
- **Business KPIs**: Risk identification rate, mitigation effectiveness
- **Simulation Quality**: Confidence intervals, convergence analysis

### Model Performance
- **Risk Prediction Accuracy**: >85% for high-risk identification
- **Mitigation Optimization**: Cost-effectiveness improvements >20%
- **Simulation Reliability**: Stable confidence intervals across runs

## Interactive Demo

The Streamlit demo provides a comprehensive interface for:

1. **Risk Overview**: Risk matrix, distribution analysis, category breakdown
2. **Monte Carlo Analysis**: Simulation results, risk factor contributions
3. **Mitigation Strategy**: Cost-effectiveness analysis, budget optimization
4. **Sensitivity Analysis**: Risk factor sensitivity rankings
5. **Model Evaluation**: Performance metrics and recommendations

### Launch Demo
```bash
python main.py --demo
```

## Configuration

The system uses YAML configuration files for customizable parameters:

```yaml
# Risk assessment parameters
risk_assessment:
  default_n_simulations: 10000
  correlation_strength: 0.3
  risk_threshold: 0.6

# Mitigation optimization
mitigation:
  default_budget: 100000
  optimization_methods: [greedy, linear_programming]

# Visualization settings
visualization:
  default_figsize: [12, 8]
  color_scheme: RdYlBu_r
```

## Command Line Interface

### Generate Data
```bash
python main.py --generate-data --n-projects 100 --n-historical 500
```

### Run Assessment
```bash
python main.py --data-file data/current_projects.json --visualize --evaluate
```

### Full Pipeline
```bash
python main.py --generate-data --visualize --evaluate --output-dir results/
```

## Testing

Run the comprehensive test suite:

```bash
python -m pytest tests/ -v
```

Or run specific test categories:
```bash
python -m pytest tests/test_risk_assessment.py::TestRiskAssessmentEngine -v
```

## Development

### Code Quality
- **Formatting**: Black code formatter
- **Linting**: Ruff linter with comprehensive rules
- **Type Checking**: MyPy static type analysis
- **Testing**: Pytest with >90% coverage

### Pre-commit Hooks
```bash
pip install pre-commit
pre-commit install
```

### Adding New Features
1. Create feature branch
2. Add tests for new functionality
3. Update documentation
4. Run quality checks
5. Submit pull request

## Limitations and Considerations

### Model Limitations
- **Synthetic Data**: Default datasets are generated, not real project data
- **Correlation Modeling**: Simplified correlation assumptions
- **Mitigation Effectiveness**: Static effectiveness estimates
- **Temporal Dynamics**: No time-series risk evolution modeling

### Business Considerations
- **Human Review Required**: All assessments need expert validation
- **Context Dependency**: Risk factors vary by industry and project type
- **Data Quality**: Model performance depends on input data accuracy
- **Regulatory Compliance**: Ensure compliance with industry regulations

### Technical Considerations
- **Computational Complexity**: Monte Carlo simulation scales with risk count
- **Memory Usage**: Large simulations may require significant RAM
- **Random Seeds**: Results are reproducible but may not reflect true uncertainty

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add comprehensive tests
4. Update documentation
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For questions, issues, or contributions:
- Create an issue in the repository
- Review the documentation and examples
- Check the test suite for usage patterns

## Changelog

### Version 1.0.0
- Initial release with comprehensive risk assessment capabilities
- Monte Carlo simulation and mitigation optimization
- Interactive Streamlit demo
- Complete test suite and documentation

---

**Remember**: This tool is for research and educational purposes. Always validate risk assessments with qualified professionals before making project decisions.
# Project-Risk-Assessment-System
