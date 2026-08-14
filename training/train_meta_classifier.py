import os
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def train_meta_classifier(features: np.ndarray, labels: np.ndarray, cfg: dict):
    """
    Trains the XGBoost Meta Classifier on fused features.
    features: (N, num_features)
    labels: (N,)
    """
    X_train, X_val, y_train, y_val = train_test_split(features, labels, test_size=0.2, random_state=42)
    
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    # Calculate class imbalance ratio, but soften it to prioritize overall accuracy
    num_neg = np.sum(y_train == 0)
    num_pos = np.sum(y_train == 1)
    scale_pos = (num_neg / max(1, num_pos)) * 0.5  # Soften weight to ~1.8 instead of 3.6
    
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'eta': 0.1,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'scale_pos_weight': scale_pos
    }
    
    save_path = os.path.normpath(cfg.get("meta_classifier", {}).get("weights_path", "checkpoints/meta_classifier.json"))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    print("Running GridSearchCV for XGBoost Hyperparameter Tuning...")
    from sklearn.model_selection import GridSearchCV
    from xgboost import XGBClassifier
    
    # Define parameter grid
    param_grid = {
        'max_depth': [3, 4, 5],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.6, 0.8, 1.0],
        'gamma': [0, 0.1, 0.5]
    }
    
    # Base classifier
    xgb_clf = XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        scale_pos_weight=scale_pos,
        use_label_encoder=False,
        random_state=42
    )
    
    # Grid search favoring high recall (F2 score) for medical screening safety
    from sklearn.metrics import make_scorer, fbeta_score
    f2_scorer = make_scorer(fbeta_score, beta=2.0)
    grid_search = GridSearchCV(estimator=xgb_clf, param_grid=param_grid, scoring=f2_scorer, cv=3, verbose=1, n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best Parameters: {grid_search.best_params_}")
    
    # Train final model with best params but evaluate it using the custom 95% recall threshold
    best_params = grid_search.best_params_
    best_params['objective'] = 'binary:logistic'
    best_params['eval_metric'] = 'logloss'
    best_params['scale_pos_weight'] = scale_pos
    
    bst = xgb.train(best_params, dtrain, num_boost_round=100, evals=[(dval, 'eval')], early_stopping_rounds=15)
    
    # Evaluate and Optimize Threshold for Maximum Medical Safety (High Recall)
    # Sweep thresholds from 0.01 to 0.90 to find a threshold that guarantees >= 95% recall.
    from sklearn.metrics import recall_score, precision_score, fbeta_score
    y_pred = bst.predict(dval)
    
    valid_thresholds = []
    for thresh in np.linspace(0.01, 0.9, 180):
        preds = [1 if v >= thresh else 0 for v in y_pred]
        rec = recall_score(y_val, preds, zero_division=0)
        prec = precision_score(y_val, preds, zero_division=0)
        f2 = fbeta_score(y_val, preds, beta=2.0)
        
        if rec >= 0.95:
            valid_thresholds.append((thresh, rec, prec, f2))
            
    if valid_thresholds:
        # Sort by F2 score descending to get the best precision-recall trade-off under the constraint
        valid_thresholds.sort(key=lambda x: x[3], reverse=True)
        best_thresh, best_rec, best_prec, best_f2 = valid_thresholds[0]
        print(f"Found threshold satisfying Recall >= 95% constraint: Thresh={best_thresh:.3f}, Recall={best_rec*100:.1f}%, Precision={best_prec*100:.1f}%")
    else:
        # Fallback if no threshold meets >= 95% recall: take the one with the maximum recall
        all_thresholds = []
        for thresh in np.linspace(0.01, 0.9, 180):
            preds = [1 if v >= thresh else 0 for v in y_pred]
            rec = recall_score(y_val, preds, zero_division=0)
            prec = precision_score(y_val, preds, zero_division=0)
            f2 = fbeta_score(y_val, preds, beta=2.0)
            all_thresholds.append((thresh, rec, prec, f2))
        all_thresholds.sort(key=lambda x: (x[1], x[3]), reverse=True)
        best_thresh, best_rec, best_prec, best_f2 = all_thresholds[0]
        print(f"Warning: Could not satisfy 95% recall constraint. Best recall achieved: {best_rec*100:.1f}% at Thresh={best_thresh:.3f}")
        
    print(f"Optimal Threshold Selected: {best_thresh:.3f}")
    predictions = [1 if v >= best_thresh else 0 for v in y_pred]
    accuracy = accuracy_score(y_val, predictions)
    
    print(f"XGBoost Validation Accuracy: {accuracy * 100.0:.2f}%")
    print(classification_report(y_val, predictions))
    
    # Save
    bst.save_model(save_path)
    print(f"Meta Classifier saved → {save_path}")
    
    import json
    metadata_path = save_path.replace(".json", "_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump({"optimal_threshold": float(best_thresh), "validation_accuracy": float(accuracy)}, f)
    print(f"Meta Classifier metadata saved → {metadata_path}")
    
    # Generate and save graphs for Meta Classifier
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
    import seaborn as sns
    import pandas as pd
    
    # 1. Feature Importance Graph
    plt.figure(figsize=(10, 6))
    xgb.plot_importance(bst, importance_type='weight', max_num_features=10, show_values=False)
    plt.title("XGBoost Feature Importance")
    plt.tight_layout()
    plt.savefig("checkpoints/meta_feature_importance.png")
    plt.close()
    
    # 2. Confusion Matrix
    cm = confusion_matrix(y_val, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Glaucoma'], yticklabels=['Normal', 'Glaucoma'])
    plt.title("Meta Classifier Confusion Matrix")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig("checkpoints/meta_confusion_matrix.png")
    plt.close()
    
    # 3. ROC Curve
    fpr, tpr, _ = roc_curve(y_val, y_pred)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig("checkpoints/meta_roc_curve.png")
    plt.close()
    
    # 4. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_val, y_pred)
    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, color='blue', lw=2, label='PR Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.savefig("checkpoints/meta_pr_curve.png")
    plt.close()
    
    # 5. Correlation Heatmap
    # Feature names based on the pipeline definition
    feature_names = ["VCDR", "HCDR", "Area_Ratio", "Rim_Inf", "Rim_Sup", "ISNT_Compliant", "Eccentricity", "CNN_Prob", "Diff_IS", "Diff_SN", "Diff_NT"]
    # If the feature vector length matches our names, create the heatmap
    if X_train.shape[1] == len(feature_names):
        df_corr = pd.DataFrame(X_train, columns=feature_names).corr()
        plt.figure(figsize=(10, 8))
        sns.heatmap(df_corr, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1)
        plt.title("Feature Correlation Heatmap")
        plt.tight_layout()
        plt.savefig("checkpoints/meta_correlation_heatmap.png")
        plt.close()
    
    print("Meta Classifier graphs saved to 'checkpoints/' (Importance, CM, ROC, PR, Correlation)")
    
    return bst
