import pickle
from pathlib import Path

import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Paths for experiments results
EXPERIMENTS_DIR = Path(__file__).parent / "experiments" / "results"


def get_available_experiments():
    """Get list of available experiment results."""
    if not EXPERIMENTS_DIR.exists():
        return []
    return [f.stem for f in EXPERIMENTS_DIR.glob("*.csv")]


def get_evaluation(experiment_name="default"):
    """
    Load evaluation results from experiments folder.
    
    Run experiments first using:
        python experiments/run_experiment.py <config_name>
    """
    results_path = EXPERIMENTS_DIR / f"{experiment_name}.csv"
    models_path = EXPERIMENTS_DIR / f"{experiment_name}_models.pickle"
    datasets_path = EXPERIMENTS_DIR / f"{experiment_name}_datasets.pickle"

    if not results_path.exists():
        available = get_available_experiments()
        if available:
            st.error(f"Experiment '{experiment_name}' not found. Available: {', '.join(available)}")
        else:
            st.error(
                f"No experiment results found.\n\n"
                f"Run an experiment first:\n"
                f"```\npython experiments/run_experiment.py default\n```"
            )
        return None, None, None

    results_df = pd.read_csv(results_path)

    batch_datasets = None
    batch_models = None
    
    if datasets_path.exists():
        with open(datasets_path, "rb") as f:
            batch_datasets = pickle.load(f)

    if models_path.exists():
        with open(models_path, "rb") as f:
            batch_models = pickle.load(f)

    return results_df, batch_datasets, batch_models

def home(**kwargs):
    st.title("Welcome to the Customer Purchase Intent project!! Hi all")
    st.write("This app allows you to explore the models' performance and errors!")
    st.image("https://pyxis.nymag.com/v1/imgs/879/d0a/f23ba0be00e71b5d88731977b3ca4905d2-13-everything-is-awesom.rhorizontal.w700.jpg")


def performance_analysis(results_df, **kwargs):
    st.title("Performance analysis")
    st.header("Filters")
    filter_models = st.multiselect("models", list(results_df['model_name'].unique()),
                                   list(results_df['model_name'].unique()))
    filter_batch = st.multiselect("batch", list(results_df['batch'].unique()),
                                  list(results_df['batch'].unique())[:5])

    df_filtered = results_df[(results_df['model_name'].isin(filter_models)) & (results_df['batch'].isin(filter_batch))]
    st.subheader("Chart")
    results_ = df_filtered.groupby(['batch', 'model_name'])['f1_score_optimized'].mean().reset_index()
    results_['batch'] = pd.to_datetime(results_['batch'])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(data=results_,
                 x="batch", y="f1_score_optimized", hue="model_name", ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    
    st.subheader("Table")
    st.dataframe(df_filtered)


def error_analysis(batch_datasets, batch_models, **kwargs):
    st.header("Analysis params")

    if batch_models is None or batch_datasets is None:
        st.error(
            "Error Analysis requires the experiment's saved models and datasets.\n\n"
            "Re-run the experiment to generate them:\n"
            "```\npython experiments/run_experiment.py default\n```"
        )
        return

    try:
        filter_batch = st.selectbox("batch", list(batch_models.keys()))
        model_name = st.selectbox("models", list(batch_models[filter_batch].keys()))
        show_top = st.number_input("show top", 5, 50, 10)
        
        # Use test_features as base (matches predictions length)
        test_features = batch_datasets[filter_batch]['test_features']
        test_y = batch_datasets[filter_batch]['test_y']
        
        # Remove duplicate columns from test_features
        features_df = test_features.loc[:, ~test_features.columns.duplicated()].copy()
        
        # Add predictions
        features_df['preds'] = batch_models[filter_batch][model_name].predict(test_features)
        features_df['probs'] = batch_models[filter_batch][model_name].predict_proba(test_features)[:,1]
        features_df['label'] = test_y.values
        features_df['mistake_type'] = features_df['preds'] - features_df['label']

        st.subheader("False Positives")
        fp_df = features_df[features_df['mistake_type'] == 1].sort_values("probs", ascending=False)
        st.write(f"Total: {len(fp_df)}")
        st.dataframe(fp_df.iloc[:show_top])

        st.subheader("False Negatives")
        fn_df = features_df[features_df['mistake_type'] == -1].sort_values("probs")
        st.write(f"Total: {len(fn_df)}")
        st.dataframe(fn_df.iloc[:show_top])
        
    except KeyError as e:
        st.error(
            f"The saved datasets have an incompatible structure (missing key: {e}).\n\n"
            "This usually means the pickle files were generated with an older version.\n\n"
            "Re-run the experiment to regenerate them:\n"
            "```\npython experiments/run_experiment.py default --force\n```"
        )

def load_app():
    options = {
        "Home": home,
        "Performance analysis": performance_analysis,
        "Error Analysis": error_analysis
    }
    st.sidebar.header("Customer Purchase Intent :)")
    
    # Experiment selector
    available_experiments = get_available_experiments()
    if available_experiments:
        experiment_name = st.sidebar.selectbox(
            "Select Experiment",
            available_experiments,
            index=0 if "default" not in available_experiments else available_experiments.index("default")
        )
    else:
        experiment_name = "default"
    
    page = st.sidebar.radio("Navigate", list(options.keys()), 0)

    results_df, batch_datasets, batch_models = get_evaluation(experiment_name)
    
    if results_df is None:
        st.warning("Please run an experiment first. See instructions below.")
        st.code("python experiments/run_experiment.py default", language="bash")
        return
    
    args = dict(results_df=results_df, batch_datasets=batch_datasets, batch_models=batch_models)
    options[page](**args)


if __name__ == "__main__":
    load_app()
