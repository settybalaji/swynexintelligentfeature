# Intelligent Cloud Resource Allocation

MCA-friendly prototype for **Adaptive Cloud Resource Allocation Using Machine Learning and Cost-Aware Workload Prediction**.

## What the intelligent feature does
1. Creates a reproducible sample workload dataset (CPU, memory, requests, hour, trend).
2. Trains a multi-output Random Forest model to predict upcoming CPU and memory demand.
3. Evaluates the model with MAE, RMSE and R², and compares it with a simple baseline.
4. Converts predictions into a simulated vCPU/RAM recommendation with an illustrative cost estimate.
5. Validates inputs and handles missing data, invalid values and low-budget cases.

> Important: this is an academic simulation. It does not connect to or modify AWS, Azure, Google Cloud, Kubernetes, or any live infrastructure. The dataset and cost rates are synthetic/illustrative. Do not present generated sample results as measured production results.

## Run on MacBook Air M1 using VS Code

### 1. Install prerequisites
- Install Python 3.10 or newer (Apple Silicon build): https://www.python.org/downloads/macos/
- Install Visual Studio Code: https://code.visualstudio.com/
- In VS Code, install the **Python** extension by Microsoft.

### 2. Open the project
1. Extract `intelligent_cloud_resource_allocation.zip`.
2. Open VS Code.
3. Select **File → Open Folder...** and choose the extracted `intelligent_cloud_resource_allocation` folder.
4. Open **Terminal → New Terminal**.

### 3. Create a virtual environment and install packages
Run these commands in the VS Code terminal:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If macOS asks for permission, allow the terminal to run. If `python3` is not found, install Python from the link above and reopen VS Code.

### 4. Start the interface
```bash
streamlit run app.py
```
A browser tab should open. If it does not, copy the `Local URL` shown in the terminal (normally `http://localhost:8501`) into your browser. Keep the terminal running while using the app. Press `Control + C` to stop it.

### 5. Run automated evaluation and error-handling tests
In the same activated environment:
```bash
python -m unittest -v
```

The tests check model evaluation, valid recommendations, invalid CPU rejection, and missing dataset-column handling.

## Evaluation examples for your Task 3 demonstration

| Test case | Input / condition | Expected behaviour |
|---|---|---|
| Normal workload | CPU 50%, memory 55%, 400 requests/min | Predict demand and show vCPU/RAM/cost recommendation |
| Increasing workload | Trend = increasing | Model uses trend as an input feature |
| Idle workload | 0 requests/min | Accept input and recommend at least a small configuration |
| Invalid CPU | CPU = -1% or 110% | Show validation error; do not make recommendation |
| Invalid hour | Hour = 25 | Reject input |
| Missing training field | Remove `future_cpu` column | Raise clear dataset validation error |
| Low budget | Budget below estimated cost | Show warning; do not silently under-provision |

## Metrics to explain
- **MAE:** average absolute difference between predicted and actual demand; lower is better.
- **RMSE:** gives larger errors more influence; lower is better.
- **R²:** indicates how much variation the CPU target prediction explains; closer to 1 is generally better.
- **Baseline comparison:** checks whether ML performs better than simply assuming next demand equals current demand.

Actual metric values are generated when the program runs and depend on the dataset and software versions.

## GitHub submission
This ZIP is not automatically uploaded to GitHub. To create your repository:
1. Sign in at https://github.com/
2. Click **New repository**.
3. Name it `intelligent-cloud-resource-allocation`.
4. Choose Public or Private as required by your faculty, then create it.
5. In the VS Code terminal, from this project folder, run:

```bash
git init
git add .
git commit -m "Add intelligent cloud allocation prototype"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/intelligent-cloud-resource-allocation.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. Submit the resulting repository URL:
`https://github.com/YOUR-USERNAME/intelligent-cloud-resource-allocation`

If Git asks you to authenticate, complete the browser sign-in flow. Never put passwords or access tokens in the source code.
# swynexintelligentfeature
