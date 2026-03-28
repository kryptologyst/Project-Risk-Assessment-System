"""
Project 815: Project Risk Assessment - Simple Example

This is a simplified example of the original risk assessment concept.
For the full-featured system, see the main project files.

DISCLAIMER: This is an experimental research/educational tool.
Do not use for automated decision-making without human review.
"""

import pandas as pd
import matplotlib.pyplot as plt

# Define a list of risks with estimated probability and impact (both on a 1–5 scale)
data = {
    'Risk': [
        'Resource Shortage',
        'Budget Overrun', 
        'Technology Failure',
        'Vendor Delay',
        'Scope Creep',
        'Regulatory Issue'
    ],
    'Probability': [4, 3, 2, 3, 5, 1],  # Likelihood of occurrence
    'Impact': [5, 4, 3, 4, 2, 5]        # Severity if it occurs
}

df = pd.DataFrame(data)

# Calculate risk score as the product of probability and impact
df['Risk Score'] = df['Probability'] * df['Impact']

# Sort risks by highest risk score
df_sorted = df.sort_values(by='Risk Score', ascending=False)

# Display risk assessment table
print("Project Risk Assessment Table (Sorted by Risk Score):")
print(df_sorted)

# Visual representation (bar chart)
plt.figure(figsize=(10, 6))
plt.barh(df_sorted['Risk'], df_sorted['Risk Score'], color='salmon')
plt.xlabel('Risk Score (Probability × Impact)')
plt.title('Project Risk Prioritization')
plt.gca().invert_yaxis()
plt.grid(True, axis='x')
plt.tight_layout()
plt.show()

print("\n" + "="*50)
print("NOTE: This is a simplified example.")
print("For the full-featured risk assessment system with Monte Carlo")
print("simulation, mitigation optimization, and interactive dashboards,")
print("run: python main.py --demo")
print("="*50)

