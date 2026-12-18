"""Interactive demo: Adaptive Cloud Resource Allocation (academic simulation)."""
import streamlit as st
import pandas as pd
from allocator import train_and_evaluate, recommend_allocation, make_dataset

st.set_page_config(page_title="Intelligent Cloud Allocator", page_icon="☁️", layout="wide")
st.title("☁️ Intelligent Cloud Resource Allocation")
st.caption("ML workload prediction + cost-aware resource recommendation | Academic simulation only")

@st.cache_data
def load_results():
    data = make_dataset(1600, seed=42)
    return train_and_evaluate(data)

try:
    with st.spinner("Training and evaluating the prediction model..."):
        result = load_results()
    metrics = result["metrics"]
    a, b, c = st.columns(3)
    a.metric("CPU prediction MAE", f'{metrics["cpu_mae"]:.2f}%')
    b.metric("Memory prediction MAE", f'{metrics["memory_mae"]:.2f}%')
    c.metric("R² score (CPU)", f'{metrics["cpu_r2"]:.3f}')
    st.subheader("Evaluation: model vs simple baseline")
    st.dataframe(result["comparison"], use_container_width=True)
    st.write("The model learns from historical workload patterns and predicts upcoming CPU and memory demand.")
    st.subheader("Try a workload")
    col1, col2, col3 = st.columns(3)
    with col1:
        cpu = st.slider("Current CPU usage (%)", 0, 100, 55)
        memory = st.slider("Current memory usage (%)", 0, 100, 60)
    with col2:
        requests = st.number_input("Requests per minute", min_value=0, max_value=10000, value=500)
        hour = st.slider("Hour of day", 0, 23, 14)
    with col3:
        trend = st.selectbox("Workload trend", ["stable", "increasing", "decreasing"])
        budget = st.number_input("Hourly budget (illustrative units)", min_value=1.0, value=12.0, step=1.0)
    trend_code = {"decreasing": -1, "stable": 0, "increasing": 1}[trend]
    if st.button("Predict and recommend resources", type="primary"):
        try:
            recommendation = recommend_allocation(
                result["model"], cpu, memory, requests, hour, trend_code, budget
            )
            st.success("Recommendation generated.")
            st.write(f'**Predicted CPU demand:** {recommendation["predicted_cpu"]:.1f}%')
            st.write(f'**Predicted memory demand:** {recommendation["predicted_memory"]:.1f}%')
            st.write(f'**Recommended vCPU:** {recommendation["vcpu"]}')
            st.write(f'**Recommended memory:** {recommendation["memory_gb"]} GB')
            st.write(f'**Estimated hourly cost:** {recommendation["cost"]:.2f} units')
            st.info(recommendation["explanation"])
        except (ValueError, RuntimeError) as exc:
            st.error(f"Could not create recommendation: {exc}")
    st.subheader("Failure-case examples")
    st.markdown("""
    - **Invalid CPU value (-5):** rejected by input validation; no prediction is made.
    - **Zero requests:** accepted as an idle workload; the allocator recommends a small minimum configuration.
    - **Very low budget:** the system warns when the minimum safe configuration exceeds the supplied budget.
    - **Model/training failure:** the application displays an error rather than silently returning a false result.
    """)
except Exception as exc:
    st.error(f"Application could not load the demo: {exc}")
    st.caption("Check the installation steps in README.md and run the app again.")
