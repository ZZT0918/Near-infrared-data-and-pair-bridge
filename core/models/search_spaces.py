"""模型参数搜索空间"""

SEARCH_SPACES = {
    "PLS-DA": {
        "n_components": [2, 3, 5, 7, 10, 15]
    },
    "SVM_RBF": {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", "auto", 0.01, 0.1]
    },
    "SVM_Linear": {
        "C": [0.01, 0.1, 1, 10, 100]
    },
    "RandomForest": {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10]
    },
    "ExtraTrees": {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10]
    },
    "GBDT": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 0.2],
        "max_depth": [3, 5, 7]
    },
    "XGBoost": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 0.2],
        "max_depth": [3, 5, 7]
    },
    "LightGBM": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 0.2],
        "num_leaves": [15, 31, 63]
    },
    "KNN": {
        "n_neighbors": [3, 5, 7, 9, 11],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"]
    },
    "LDA": {
        "solver": ["lsqr"],
        "shrinkage": [None, "auto", 0.1, 0.5, 0.9]
    },
    "LogisticRegression": {
        "C": [0.01, 0.1, 1, 10, 100],
        "solver": ["lbfgs", "liblinear"],
        "max_iter": [1000]
    },
    "Stacking": {}
}


def get_search_space(model_name: str) -> dict:
    """获取模型搜索空间"""
    return SEARCH_SPACES.get(model_name, {})
