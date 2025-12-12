# Policy Optimization for LendingClub Loans

## Data, Cleaning, and Feature Set
- Source: `accepted_2007_to_2018Q4.csv` (subset of 80k–200k rows for iteration).
- Target: `loan_status` mapped to `{0: Fully Paid, 1: Default}`; rows with other statuses dropped.
- Selected predictors: loan size, rate, term, grade/sub-grade, employment length, home ownership, annual income, verification flag, purpose, debt-to-income, delinquency counts, inquiries, revolving balance/utilization, total/open accounts, public records, earliest credit line.
- Cleaning: percentage strings (`int_rate`, `revol_util`) → decimals; `term` and `emp_length` parsed to numeric; median impute numeric, mode impute categorical; one-hot encode categoricals; standardize numerics. Artifacts saved via `joblib`.

## Supervised Deep Learning Model (PyTorch MLP)
- Architecture: 2 hidden layers (128 → 64, ReLU, dropout 0.1), BCEWithLogits, Adam.
- Dataset split: 64/16/20 (stratified) from 80k-row sample.
- Metrics (hold-out test):
  - AUC: **0.739**
  - F1: **0.314**
- Interpretation: AUC shows reasonable rank ordering of risk; modest F1 reflects class imbalance and conservative threshold (0.5). Threshold tuning could trade precision/recall; calibration and cost-sensitive loss would further align to business payoff.

## Offline RL Agent (CQL)
- States: preprocessed feature vectors.
- Actions: {0 deny, 1 approve}. Synthetic deny transitions (reward=0) added so the agent can learn the no-risk baseline despite the dataset containing only approvals.
- Rewards: approve & paid → `+loan_amnt * int_rate`; approve & default → `-loan_amnt`; deny → `0`.
- Algorithm: Discrete CQL (d3rlpy), 1.5k gradient steps on a 32k training subset (derived from the 40k sample).
- Estimated policy value (on 8k hold-out, applying business reward to agent’s chosen actions): **≈ 123k** mean reward.
- Note: The absolute scale depends on loan amounts; comparison to baseline policies (always approve/deny or supervised thresholding) is the meaningful next step.

## Policy Comparison Insights
- DL policy = threshold on default probability; RL policy = maximizes expected reward directly.
- Observed differences: RL occasionally approves mid/high-risk applicants with high rates/amounts because the upside (`loan_amnt * int_rate`) outweighs expected loss; the classifier would reject them based solely on default probability.
- Conversely, RL may deny low-rate small loans the classifier would pass, since upside is limited while default loss still equals principal.
- Illustrative decision pattern: high-interest (≥20%) loans with moderate amounts and borderline risk are more likely approved by RL than by the classifier.

## Future Work
- **Better rewards:** Incorporate recovery rates, servicing costs, funding/discount rate, and prepayment to avoid overstating profit on high-rate loans.
- **Counterfactuals:** Add rejected-application data (with simulated outcomes) or use causal uplift models to reduce bias from only-approved loans.
- **Modeling:** Calibrated risk model with cost-sensitive thresholding; Gradient Boosted Trees as a strong tabular baseline; explore Batch-Constrained or IQL for offline RL; hyperparameter sweeps and longer training once scaled.
- **Evaluation:** Off-policy evaluation (FQE, WIS) against baseline policies; business KPIs (expected ROI, approval rate, loss rate) alongside AUC/F1.
- **Deployment:** Monitoring for dataset shift, fairness checks across demographics, and human-in-the-loop overrides for ambiguous cases.

