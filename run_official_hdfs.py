#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (precision_score, recall_score, roc_auc_score, 
                            classification_report, confusion_matrix, 
                            roc_curve, f1_score, precision_recall_curve, 
                            average_precision_score)
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# GLOBAL CONFIGURATION
# =============================================================================
RESULTS_DIR = 'results/hdfs'
VISUALIZATION_DIR = os.path.join(RESULTS_DIR, 'visualizations')
REPORTS_DIR = os.path.join(RESULTS_DIR, 'reports')

# Create directories if they don't exist
os.makedirs(VISUALIZATION_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Limit the number of samples to speed up execution
MAX_SAMPLES = 50000  # Limit to maximum 50,000 samples

# Style configuration
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['savefig.bbox'] = 'tight'

# =============================================================================
# STEP 1: DATA LOADING AND UNDERSTANDING 
# =============================================================================
def load_hdfs_data_v1(data_folder="data/raw/hdfs_v1"):
    

    print("=" * 80)
    print("STEP 1: LOADING AND UNDERSTANDING HDFS_v1 DATA")
    print("=" * 80)
    
    # Paths to preprocessed files
    preprocessed_path = os.path.join(data_folder, "preprocessed")
    loaded_data = {}
    
    
    # Check if directories exist
    if not os.path.exists(data_folder):
        print(f" ERROR: Folder not found: {data_folder}")
        return None
    
    if not os.path.exists(preprocessed_path):
        print(f" ERROR: Preprocessed folder not found: {preprocessed_path}")
        return None
    
    print(f"\n Folders found:")
    print(f"  • Main folder: {data_folder}")
    print(f"  • Preprocessed folder: {preprocessed_path}")
    
    # 1. Load event templates
    template_paths = [
        os.path.join(preprocessed_path, "HDFS.log_templates.csv"),
        os.path.join(preprocessed_path, "HDFS.log_templates"),
    ]
    
    templates_df = None
    for path in template_paths:
        if os.path.exists(path):
            print(f"\n Loading templates: {os.path.basename(path)}")
            try:
                templates_df = pd.read_csv(path)
                if not templates_df.empty:
                    loaded_data['templates'] = templates_df
                    print(f"✓ Templates loaded: {templates_df.shape[0]} rows")
                    print(f"  • Columns: {list(templates_df.columns)}")
                    break
            except Exception as e:
                print(f"  Error loading templates: {e}")
    
    if templates_df is None:
        print("  Templates not loaded")
    
    # 2. Load anomaly labels
    label_paths = [
        os.path.join(preprocessed_path, "anomaly_label.csv"),
        os.path.join(preprocessed_path, "anomaly_label"),
    ]
    
    labels_df = None
    for path in label_paths:
        if os.path.exists(path):
            print(f"\n Loading labels: {os.path.basename(path)}")
            try:
                labels_df = pd.read_csv(path)
                if len(labels_df) > MAX_SAMPLES:
                    labels_df = labels_df.sample(n=MAX_SAMPLES, random_state=42)
                    print(f"    Downsampling to {MAX_SAMPLES} rows")
                
                if not labels_df.empty:
                    print(f"✓ Labels loaded: {labels_df.shape[0]} rows")
                    print(f"  • Columns: {list(labels_df.columns)}")
                    loaded_data['labels'] = labels_df
                    break
            except Exception as e:
                print(f"  Error loading labels: {e}")
    
    if labels_df is None:
        print(" Labels not loaded")
        return None
    
    # Identify and convert the label column
    label_column = None
    for col in labels_df.columns:
        col_lower = str(col).lower()
        if 'label' in col_lower or 'anomaly' in col_lower:
            label_column = col
            break
    
    if label_column:
        print(f"  • Label column identified: {label_column}")
        
        # Convert labels to numeric values
        def convert_label(x):
            try:
                if pd.isna(x):
                    return 0
                x_str = str(x).lower().strip()
                if x_str in ['1', 'true', 'anomaly', 'yes', 't', 'anomalous', 'failure', 'fail']:
                    return 1
                elif x_str in ['0', 'false', 'normal', 'no', 'f', 'success', 'ok', 'success']:
                    return 0
                else:
                    return int(float(x_str))
            except:
                return 0
        
        labels_df['label_numeric'] = labels_df[label_column].apply(convert_label)
        
        # Statistics
        stats = labels_df['label_numeric'].value_counts()
        total = len(labels_df)
        print(f"\n LABEL STATISTICS:")
        print(f"  • NORMAL (0): {stats.get(0, 0)} ({stats.get(0, 0)/total*100:.1f}%)")
        print(f"  • ANOMALY (1): {stats.get(1, 0)} ({stats.get(1, 0)/total*100:.1f}%)")
        if 0 in stats and 1 in stats:
            print(f"  • Normal/Anomaly ratio: {stats[0]/stats[1]:.1f}:1")
    
    # 3. Load occurrence matrix
    matrix_paths = [
        os.path.join(preprocessed_path, "Event_occurrence_matrix.csv"),
        os.path.join(preprocessed_path, "Event_occurrence_matrix"),
    ]
    
    matrix_df = None
    for path in matrix_paths:
        if os.path.exists(path):
            print(f"\n Loading matrix: {os.path.basename(path)}")
            try:
                matrix_df = pd.read_csv(path)
                if len(matrix_df) > MAX_SAMPLES:
                    matrix_df = matrix_df.sample(n=MAX_SAMPLES, random_state=42)
                    print(f"    Downsampling to {MAX_SAMPLES} rows")
                
                if not matrix_df.empty:
                    print(f"✓ Matrix loaded: {matrix_df.shape[0]} rows")
                    loaded_data['matrix'] = matrix_df
                    
                    # Check data types
                    print(f"\n MATRIX DATA ANALYSIS:")
                    print(f"  • Shape: {matrix_df.shape}")
                    if matrix_df.shape[1] > 0:
                        print(f"  • Data types (first 5 columns):")
                        for col in matrix_df.columns[:5]:
                            dtype = matrix_df[col].dtype
                            unique_count = matrix_df[col].nunique()
                            print(f"    - {col}: {dtype}, {unique_count} unique values")
                    break
            except Exception as e:
                print(f"  Error loading matrix: {e}")
    
    if matrix_df is None:
        print("  Matrix not loaded")
        return None
    
    # 4. Load event traces
    trace_paths = [
        os.path.join(preprocessed_path, "Event_traces.csv"),
        os.path.join(preprocessed_path, "Event_traces"),
    ]
    
    traces_df = None
    for path in trace_paths:
        if os.path.exists(path):
            print(f"\n Loading traces: {os.path.basename(path)}")
            try:
                traces_df = pd.read_csv(path, nrows=5000)
                if not traces_df.empty:
                    print(f"✓ Traces loaded: {traces_df.shape[0]} rows")
                    loaded_data['traces'] = traces_df
                    break
            except Exception as e:
                print(f"  Error loading traces: {e}")
    
    print("\n" + "=" * 80)
    print(" STEP 1 COMPLETED: Data loaded successfully")
    print("=" * 80)
    
    return loaded_data

def analyze_log_structure(traces_df, templates_df):
    """
    Analyze the structure of HDFS logs
    """
    print("\n" + "=" * 80)
    print("ANALYSIS OF HDFS LOG STRUCTURE")
    print("=" * 80)
    
    if traces_df is not None and templates_df is not None:
        print(f"\n DATA SUMMARY:")
        print(f"  • Templates: {len(templates_df)} rows")
        print(f"  • Traces: {len(traces_df)} rows")
        
        if 'EventTemplate' in templates_df.columns:
            print(f"\n EXAMPLE TEMPLATES:")
            for i, row in templates_df.head(5).iterrows():
                event_id = row.get('EventId', 'N/A')
                template = row.get('EventTemplate', 'N/A')
                if len(str(template)) > 100:
                    template = str(template)[:100] + "..."
                print(f"  • {event_id}: {template}")
    
    report = {
        "template_count": len(templates_df) if templates_df is not None else 0,
        "trace_count": len(traces_df) if traces_df is not None else 0,
    }
    
    with open(os.path.join(REPORTS_DIR, 'log_structure.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n Structure report saved")

# =============================================================================
# STEP 2: DATA PREPARATION 
# =============================================================================
def manage_high_correlations(X, threshold=0.7):
  
    print(f"\n MANAGING HIGH CORRELATIONS (threshold: {threshold*100:.0f}%)")
    
    if X.shape[1] <= 1:
        print("  • Not enough features for correlation analysis")
        return X
    
    # Calculate correlation matrix
    correlation_matrix = X.corr().abs()
    
    # Identify pairs with high correlation
    high_corr_pairs = []
    columns_to_drop = []
    
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            if correlation_matrix.iloc[i, j] > threshold:
                feature1 = correlation_matrix.columns[i]
                feature2 = correlation_matrix.columns[j]
                corr_value = correlation_matrix.iloc[i, j]
                high_corr_pairs.append((feature1, feature2, corr_value))
    
    if high_corr_pairs:
        print(f"  • {len(high_corr_pairs)} pairs with correlation > {threshold*100:.0f}%")
        print(f"  • Displaying first 10 pairs:")
        
        for feature1, feature2, corr_value in sorted(high_corr_pairs, 
                                                     key=lambda x: x[2], 
                                                     reverse=True)[:10]:
            print(f"    - {feature1} ↔ {feature2}: {corr_value:.3f}")
        
    
        features_to_keep = set()
        features_to_remove = set()
        
        for feature1, feature2, _ in high_corr_pairs:
            if feature1 not in features_to_remove and feature2 not in features_to_keep:
                # Keep the one with higher variance
                var1 = X[feature1].var()
                var2 = X[feature2].var()
                
                if var1 >= var2:
                    features_to_keep.add(feature1)
                    features_to_remove.add(feature2)
                else:
                    features_to_keep.add(feature2)
                    features_to_remove.add(feature1)
        
        if features_to_remove:
            print(f"  • Features to remove (redundant): {list(features_to_remove)}")
            X_reduced = X.drop(columns=list(features_to_remove))
            print(f"  • Features reduced from {X.shape[1]} to {X_reduced.shape[1]}")
            return X_reduced
    
    else:
        print(f"  • No pairs with correlation > {threshold*100:.0f}%")
    
    return X

def prepare_training_data(loaded_data):
    """
    STEP 2: Prepare data for training 
    """
    print("\n" + "=" * 80)
    print("STEP 2: PREPARING DATA FOR TRAINING")
    print("=" * 80)
    
    if 'matrix' not in loaded_data or 'labels' not in loaded_data:
        print(" Missing data for preparation")
        return None, None, None, None
    
    matrix_df = loaded_data['matrix']
    labels_df = loaded_data['labels']
    
    print(f"\n AVAILABLE DATA:")
    print(f"  • Matrix: {matrix_df.shape}")
    print(f"  • Labels: {labels_df.shape}")
    
    # INITIAL ANALYSIS
    print(f"\n INITIAL MATRIX ANALYSIS:")
    print(f"  • Columns: {list(matrix_df.columns)}")
    
    # Identify important columns
    block_id_col_matrix = None
    for col in matrix_df.columns:
        col_lower = str(col).lower()
        if 'block' in col_lower and 'id' in col_lower:
            block_id_col_matrix = col
            break
    
    if block_id_col_matrix is None:
        # Look for any column containing 'id'
        for col in matrix_df.columns:
            if 'id' in str(col).lower():
                block_id_col_matrix = col
                break
    
    if block_id_col_matrix is None:
        block_id_col_matrix = matrix_df.columns[0]
        print(f"    BlockId column not identified, using: {block_id_col_matrix}")
    
    # Label column in labels
    label_col = 'label_numeric' if 'label_numeric' in labels_df.columns else None
    if label_col is None:
        for col in labels_df.columns:
            col_lower = str(col).lower()
            if 'label' in col_lower:
                label_col = col
                break
    
    if label_col is None:
        print("    Label column not identified in labels")
        # Use the first non-id column
        for col in labels_df.columns:
            if 'id' not in str(col).lower():
                label_col = col
                break
    
    # BlockId column in labels
    block_id_col_labels = None
    for col in labels_df.columns:
        col_lower = str(col).lower()
        if 'block' in col_lower and 'id' in col_lower:
            block_id_col_labels = col
            break
    
    if block_id_col_labels is None:
        # Look for any ID column
        for col in labels_df.columns:
            if 'id' in str(col).lower():
                block_id_col_labels = col
                break
    
    if block_id_col_labels is None:
        block_id_col_labels = labels_df.columns[0]
        print(f"    BlockId column not identified in labels, using: {block_id_col_labels}")
    
    print(f"\n🔧 COLUMN IDENTIFICATION:")
    print(f"  • BlockId (matrix): {block_id_col_matrix}")
    print(f"  • BlockId (labels): {block_id_col_labels}")
    print(f"  • Label: {label_col}")
    
    # Convert to string for matching
    matrix_df[block_id_col_matrix] = matrix_df[block_id_col_matrix].astype(str).str.strip()
    labels_df[block_id_col_labels] = labels_df[block_id_col_labels].astype(str).str.strip()
    
    # Match BlockIds
    common_ids = set(matrix_df[block_id_col_matrix]).intersection(set(labels_df[block_id_col_labels]))
    print(f"\n BLOCK MATCHING:")
    print(f"  • Total in matrix: {len(matrix_df)}")
    print(f"  • Total in labels: {len(labels_df)}")
    print(f"  • Common blocks: {len(common_ids)}")
    
    if len(common_ids) == 0:
        print(" No common blocks found")
        print("    Attempting direct matching...")
        common_ids = set(matrix_df[block_id_col_matrix].astype(str)).intersection(
            set(labels_df[block_id_col_labels].astype(str))
        )
        print(f"  • Common after attempt: {len(common_ids)}")
        
        if len(common_ids) == 0:
            print(" Matching failed")
            # Use indices as matching
            print("    Using indices as matching...")
            min_len = min(len(matrix_df), len(labels_df))
            matrix_df = matrix_df.iloc[:min_len].copy()
            labels_df = labels_df.iloc[:min_len].copy()
            common_ids = set(range(min_len))
    
    # Filter data
    filtered_matrix = matrix_df[matrix_df[block_id_col_matrix].isin(common_ids)].copy()
    filtered_labels = labels_df[labels_df[block_id_col_labels].isin(common_ids)].copy()
    
    # Create mapping
    label_mapping = dict(zip(filtered_labels[block_id_col_labels], filtered_labels[label_col]))
    
    X = filtered_matrix.drop(columns=[block_id_col_matrix]).copy()
    
    if 'Label' in X.columns:
        X = X.drop(columns=['Label'])
    
    y = filtered_matrix[block_id_col_matrix].map(label_mapping).values
    
    y = y.astype(int)
    
    # CONVERT TEXT DATA
    
    text_columns = []
    for col in X.columns:
        unique_values = X[col].dropna().unique()
        if any(isinstance(val, str) for val in unique_values[:10]): 
            text_columns.append(col)
    
    for col in text_columns:
        unique_count = X[col].nunique()
        print(f"  • Converting '{col}': {unique_count} unique values")
        
        X[col] = X[col].fillna('MISSING')
        
        # Encode
        try:
            encoder = LabelEncoder()
            X[col] = encoder.fit_transform(X[col].astype(str))
        except:
            X[col] = X[col].astype('category').cat.codes
    
    
    columns_with_nan = X.columns[X.isna().any()].tolist()
    if columns_with_nan:
        print(f"  • Columns with NaN: {len(columns_with_nan)}")
        imputer = SimpleImputer(strategy='median')
        X_imputed = imputer.fit_transform(X)
        X = pd.DataFrame(X_imputed, columns=X.columns, index=X.index)
    else:
        print(f"  • No NaN values detected")
    
    # HANDLE HIGH CORRELATIONS
    X = manage_high_correlations(X, threshold=0.7)
    
    selector = VarianceThreshold(threshold=0.01) 
    X_selected = selector.fit_transform(X)
    selected_features = X.columns[selector.get_support()].tolist()
    X = pd.DataFrame(X_selected, columns=selected_features, index=X.index)
    print(f"  • Features kept: {X.shape[1]}/{len(selected_features)}")
    
    print(f"\n PREPARED DATA:")
    print(f"  • X (features): {X.shape}")
    print(f"  • y (labels): {y.shape}")
    
    # Label distribution
    values, counts = np.unique(y, return_counts=True)
    if len(values) > 0:
        distribution = {int(k): int(v) for k, v in zip(values, counts)}
        print(f"  • Distribution: {distribution}")
        if 0 in distribution and 1 in distribution:
            ratio = distribution[0] / distribution[1]
            print(f"  • Normal/Anomaly ratio: {ratio:.1f}:1")
    else:
        print(" No values in y")
        return None, None, None, None
    
    # Create distribution visualization
    try:
        plt.figure(figsize=(10, 6))
        
        if len(values) > 0:
            colors = ['#2ecc71', '#e74c3c']
            class_names = ['Normal', 'Anomaly']
            
            bar_labels = []
            bar_heights = []
            bar_colors = []
            
            for i, (val, count) in enumerate(zip(values, counts)):
                if val == 0 or val == 1:
                    bar_labels.append(class_names[val])
                    bar_heights.append(count)
                    bar_colors.append(colors[val])
            
            if bar_heights:
                bars = plt.bar(bar_labels, bar_heights, color=bar_colors, edgecolor='black')
                plt.xlabel('Class')
                plt.ylabel('Number of Samples')
                plt.title('Class Distribution (Severe Imbalance)')
                
                # Add values on bars
                for bar in bars:
                    height = bar.get_height()
                    plt.text(bar.get_x() + bar.get_width()/2., height + 0.01*max(bar_heights),
                            f'{int(height)}', ha='center', va='bottom')
                
                # Add ratio
                if len(bar_heights) == 2:
                    ratio = bar_heights[0] / bar_heights[1]
                    plt.text(0.5, 0.95, f'Ratio = {ratio:.1f}:1', 
                            ha='center', va='center', transform=plt.gca().transAxes,
                            fontsize=12, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        vis_path = os.path.join(VISUALIZATION_DIR, 'label_distribution_imbalance.png')
        plt.savefig(vis_path)
        plt.close()
        print(f"   Visualization saved: {vis_path}")
        
    except Exception as e:
        print(f"    Visualization error: {e}")
    
    # Feature information
    features_info = {
        'feature_names': list(X.columns),
        'feature_count': X.shape[1],
        'label_distribution': distribution,
        'normal_anomaly_ratio': f"{ratio:.1f}:1" if 'ratio' in locals() else "N/A"
    }
    
    print(" STEP 2 COMPLETED")
    return X, y, filtered_matrix[block_id_col_matrix].tolist(), features_info

# =============================================================================
# STEP 3: MODEL BUILDING - 
# =============================================================================
def stratified_cross_validation(X, y, n_splits=3):
  
    print("\n" + "="*70)
    print("🔄 STRATIFIED CROSS-VALIDATION")
    print("="*70)
    
    # Check that we have at least 2 classes
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        print(" Only one class present, cannot stratify")
        return []
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    results = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train_fold = X.iloc[train_idx]
        y_train_fold = y[train_idx]
        X_test_fold = X.iloc[test_idx]
        y_test_fold = y[test_idx]
        
        print(f"\n🔹 Fold {fold}:")
        print(f"   • Train: {len(X_train_fold)} samples")
        print(f"   • Test:  {len(X_test_fold)} samples")
        
        # Distribution
        y_train_counts = np.bincount(y_train_fold)
        y_test_counts = np.bincount(y_test_fold)
        
        if len(y_train_counts) > 1:
            print(f"   Train distribution: Normal={y_train_counts[0]}, Anomaly={y_train_counts[1]}")
        
        if len(y_test_counts) > 1:
            print(f"   Test distribution:  Normal={y_test_counts[0]}, Anomaly={y_test_counts[1]}")
        
        # Train a simple Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=50,  
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        
        rf_model.fit(X_train_fold, y_train_fold)
        
        # Predictions
        y_pred = rf_model.predict(X_test_fold)
        y_pred_proba = rf_model.predict_proba(X_test_fold)[:, 1]
        
        # Calculate metrics
        try:
            precision = precision_score(y_test_fold, y_pred, zero_division=0)
            recall = recall_score(y_test_fold, y_pred, zero_division=0)
            f1 = f1_score(y_test_fold, y_pred, zero_division=0)
            accuracy = (y_pred == y_test_fold).mean()
            
            # AUC-ROC and AUC-PR
            auc_roc = roc_auc_score(y_test_fold, y_pred_proba) if len(np.unique(y_test_fold)) > 1 else 0.5
            auc_pr = average_precision_score(y_test_fold, y_pred_proba) if len(np.unique(y_test_fold)) > 1 else 0.0
            
        except Exception as e:
            print(f"     Error calculating metrics: {e}")
            precision = recall = f1 = accuracy = auc_roc = auc_pr = 0.0
        
        metrics = {
            'fold': fold,
            'train_size': len(X_train_fold),
            'test_size': len(X_test_fold),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'accuracy': float(accuracy),
            'auc_roc': float(auc_roc),
            'auc_pr': float(auc_pr)
        }
        
        results.append(metrics)
        
        # Display results
        print(f"    Fold {fold} Results:")
        print(f"      • Precision: {metrics['precision']:.4f}")
        print(f"      • Recall:    {metrics['recall']:.4f}")
        print(f"      • F1-Score:  {metrics['f1']:.4f}")
        print(f"      • AUC-ROC:   {metrics['auc_roc']:.4f}")
        print(f"      • AUC-PR:    {metrics['auc_pr']:.4f}")
    
    # Summary
    if results:
        print("\n" + "="*60)
        print(" CROSS-VALIDATION SUMMARY")
        print("="*60)
        
        results_df = pd.DataFrame(results)
        
        for metric in ['precision', 'recall', 'f1', 'accuracy', 'auc_roc', 'auc_pr']:
            if metric in results_df.columns:
                values = results_df[metric].values
                mean_val = np.mean(values)
                std_val = np.std(values)
                print(f"   • {metric.upper()}: {mean_val:.4f} (±{std_val:.4f})")
        
        # Save
        cv_results_path = os.path.join(REPORTS_DIR, 'cross_validation_results_.csv')
        results_df.to_csv(cv_results_path, index=False)
        print(f"\n    Results saved: {cv_results_path}")
    
    return results

def build__models(X, y, features_info):
    """
    STEP 3: Build models - 
    """
    print("\n" + "=" * 80)
    print("STEP 3: BUILDING MODELS ()")
    print("=" * 80)
    
    if X is None or y is None or len(X) == 0:
        print(" Insufficient data")
        return None, None, None, None, None
    
    print(f"\n🎯 CONFIGURATION:")
    print(f"  • Samples: {len(X)}")
    print(f"  • Features: {X.shape[1]}")
    print(f"  • Distribution: {features_info['label_distribution']}")
    print(f"  • Normal/Anomaly ratio: {features_info['normal_anomaly_ratio']}")
    
    # Check if there are at least 2 classes
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        print(" Only one class present")
        return None, None, None, None, None
    
    # =========================================================================
    # 70/30 SPLIT WITH STRATIFICATION
    # =========================================================================
    print("\n DATA SPLITTING (70/30 with stratification):")
    
    try:
        # Stratified split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        print(f"\n INITIAL DISTRIBUTION:")
        print(f"   • Train: {len(X_train)} samples "
              f"(Normal={sum(y_train == 0)}, Anomaly={sum(y_train == 1)})")
        print(f"   • Test:  {len(X_test)} samples "
              f"(Normal={sum(y_test == 0)}, Anomaly={sum(y_test == 1)})")
        

        X_train_balanced = X_train.copy()
        y_train_balanced = y_train.copy()
        
        # Calculate class weights
        class_counts = np.bincount(y_train_balanced)
        class_weights = {0: 1.0, 1: class_counts[0] / class_counts[1]}  # Compensation for imbalance
        
        print(f"\n  CLASS WEIGHTS (imbalance compensation):")
        print(f"   • Class 0 weight (Normal): {class_weights[0]:.1f}")
        print(f"   • Class 1 weight (Anomaly): {class_weights[1]:.1f}")
        
    except Exception as e:
        print(f"  Split error: {e}")
        return None, None, None, None, None
    
    # Initialize variables
    lr_model = None
    rf_model = None
    lr_metrics = {}
    rf_metrics = {}
    
    # MODEL 1: LOGISTIC REGRESSION WITH CLASS WEIGHTS
    print("\n" + "-" * 40)
    print("1. LOGISTIC REGRESSION (with class weights)")
    print("-" * 40)
    
    try:
        # Standardization
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_balanced)
        X_test_scaled = scaler.transform(X_test)
        
        # Model with class weights
        lr_model = LogisticRegression(
            random_state=42,
            max_iter=1000,
            class_weight=class_weights,
            solver='liblinear',  # Better for small datasets
            C=0.1,
            penalty='l2',
            tol=1e-4
        )
        lr_model.fit(X_train_scaled, y_train_balanced)
        
        # Predictions
        y_pred_lr = lr_model.predict(X_test_scaled)
        y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]
        
        # Metrics
        lr_metrics = {
            'accuracy': float((y_pred_lr == y_test).mean()),
            'precision': float(precision_score(y_test, y_pred_lr, zero_division=0)),
            'recall': float(recall_score(y_test, y_pred_lr, zero_division=0)),
            'f1': float(f1_score(y_test, y_pred_lr, zero_division=0)),
            'auc_roc': float(roc_auc_score(y_test, y_pred_proba_lr) if len(np.unique(y_test)) > 1 else 0.5),
            'auc_pr': float(average_precision_score(y_test, y_pred_proba_lr) if len(np.unique(y_test)) > 1 else 0.0)
        }
        
        print(f"  • Accuracy:   {lr_metrics['accuracy']:.4f}")
        print(f"  • Precision:  {lr_metrics['precision']:.4f}")
        print(f"  • Recall:     {lr_metrics['recall']:.4f}")
        print(f"  • F1-Score:   {lr_metrics['f1']:.4f}")
        print(f"  • AUC-ROC:    {lr_metrics['auc_roc']:.4f}")
        print(f"  • AUC-PR:     {lr_metrics['auc_pr']:.4f}") 
        
    except Exception as e:
        print(f"  Logistic regression error: {e}")
        lr_model = None
    
    # MODEL 2: RANDOM FOREST WITH CLASS WEIGHTS
    print("\n" + "-" * 40)
    print("2. RANDOM FOREST (with class weights)")
    print("-" * 40)
    
    try:
        # Model
        rf_model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight=class_weights,  
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            n_jobs=-1
        )
        
        rf_model.fit(X_train_balanced, y_train_balanced)
        
        y_pred_rf = rf_model.predict(X_test)
        y_pred_proba_rf = rf_model.predict_proba(X_test)[:, 1]
        
        rf_metrics = {
            'accuracy': float((y_pred_rf == y_test).mean()),
            'precision': float(precision_score(y_test, y_pred_rf, zero_division=0)),
            'recall': float(recall_score(y_test, y_pred_rf, zero_division=0)),
            'f1': float(f1_score(y_test, y_pred_rf, zero_division=0)),
            'auc_roc': float(roc_auc_score(y_test, y_pred_proba_rf) if len(np.unique(y_test)) > 1 else 0.5),
            'auc_pr': float(average_precision_score(y_test, y_pred_proba_rf) if len(np.unique(y_test)) > 1 else 0.0)
        }
        
        print(f"  • Accuracy:   {rf_metrics['accuracy']:.4f}")
        print(f"  • Precision:  {rf_metrics['precision']:.4f}")
        print(f"  • Recall:     {rf_metrics['recall']:.4f}")
        print(f"  • F1-Score:   {rf_metrics['f1']:.4f}")
        print(f"  • AUC-ROC:    {rf_metrics['auc_roc']:.4f}")
        print(f"  • AUC-PR:     {rf_metrics['auc_pr']:.4f}")
        
    except Exception as e:
        print(f"  Random forest error: {e}")
        rf_model = None
    
    # =========================================================================
    # STRATIFIED CROSS-VALIDATION
    # =========================================================================
    cv_results = stratified_cross_validation(X, y, n_splits=3)
    
    # =========================================================================
    # VISUALIZATIONS
    # =========================================================================
    print("\n CREATING VISUALIZATIONS...")
    
    # 1. Confusion matrices
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        if lr_model is not None:
            cm_lr = confusion_matrix(y_test, y_pred_lr)
            sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0])
            axes[0].set_title(f'Logistic Regression\nF1 = {lr_metrics.get("f1", 0):.3f}')
            axes[0].set_xlabel('Predicted')
            axes[0].set_ylabel('Actual')
        
        if rf_model is not None:
            cm_rf = confusion_matrix(y_test, y_pred_rf)
            sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[1])
            axes[1].set_title(f'Random Forest\nF1 = {rf_metrics.get("f1", 0):.3f}')
            axes[1].set_xlabel('Predicted')
            axes[1].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(os.path.join(VISUALIZATION_DIR, 'confusion_matrices_.png'))
        plt.close()
        print("  ✓ Confusion matrices created")
        
    except Exception as e:
        print(f"    Error creating confusion matrices: {e}")
    
    # 2. ROC and Precision-Recall curves
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # ROC curve
        if lr_model is not None and 'auc_roc' in lr_metrics:
            fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
            ax1.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {lr_metrics["auc_roc"]:.3f})', linewidth=2)
        
        if rf_model is not None and 'auc_roc' in rf_metrics:
            fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
            ax1.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {rf_metrics["auc_roc"]:.3f})', linewidth=2)
        
        ax1.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.5)', linewidth=1)
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('ROC Curves')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Precision-Recall curve
        if lr_model is not None and 'auc_pr' in lr_metrics:
            precision_lr, recall_lr, _ = precision_recall_curve(y_test, y_pred_proba_lr)
            ax2.plot(recall_lr, precision_lr, label=f'Logistic Regression (AUC-PR = {lr_metrics["auc_pr"]:.3f})', linewidth=2)
        
        if rf_model is not None and 'auc_pr' in rf_metrics:
            precision_rf, recall_rf, _ = precision_recall_curve(y_test, y_pred_proba_rf)
            ax2.plot(recall_rf, precision_rf, label=f'Random Forest (AUC-PR = {rf_metrics["auc_pr"]:.3f})', linewidth=2)
        
        # Baseline for imbalanced data
        baseline = sum(y_test) / len(y_test)
        ax2.axhline(y=baseline, color='r', linestyle='--', label=f'Baseline = {baseline:.3f}')
        
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curves')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(VISUALIZATION_DIR, 'performance_curves.png'))
        plt.close()
        print("  ✓ ROC and Precision-Recall curves created")
        
    except Exception as e:
        print(f"    Error creating curves: {e}")
    
    # 3. Model comparison
    try:
        available_models = []
        f1_scores = []
        auc_pr_scores = []
        
        if lr_model is not None and 'f1' in lr_metrics:
            available_models.append('Logistic\nRegression')
            f1_scores.append(lr_metrics.get('f1', 0))
            auc_pr_scores.append(lr_metrics.get('auc_pr', 0))
        
        if rf_model is not None and 'f1' in rf_metrics:
            available_models.append('Random\nForest')
            f1_scores.append(rf_metrics.get('f1', 0))
            auc_pr_scores.append(rf_metrics.get('auc_pr', 0))
        
        if available_models:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
            
            x = np.arange(len(available_models))
            
            # F1-Score chart
            bars1 = ax1.bar(x, f1_scores, color=['skyblue', 'lightgreen'][:len(available_models)], edgecolor='black')
            ax1.set_xlabel('Models')
            ax1.set_ylabel('F1-Score')
            ax1.set_title('F1-Score Comparison')
            ax1.set_xticks(x)
            ax1.set_xticklabels(available_models)
            ax1.set_ylim(0, 1.1)
            ax1.grid(True, alpha=0.3, axis='y')
            
            # Add values
            for bar in bars1:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2, height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom')
            
            # AUC-PR chart
            bars2 = ax2.bar(x, auc_pr_scores, color=['skyblue', 'lightgreen'][:len(available_models)], edgecolor='black')
            ax2.set_xlabel('Models')
            ax2.set_ylabel('AUC-PR')
            ax2.set_title('AUC-PR Comparison')
            ax2.set_xticks(x)
            ax2.set_xticklabels(available_models)
            ax2.set_ylim(0, 1.1)
            ax2.grid(True, alpha=0.3, axis='y')
            
            # Add values
            for bar in bars2:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2, height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(os.path.join(VISUALIZATION_DIR, 'model_comparison_.png'))
            plt.close()
            print("  ✓ Model comparison created")
            
    except Exception as e:
        print(f"    Error in model comparison: {e}")
    
    # Results
    results = {
        'logistic_regression': {
            'available': lr_model is not None,
            'metrics': lr_metrics
        },
        'random_forest': {
            'available': rf_model is not None,
            'metrics': rf_metrics
        },
        'cross_validation': cv_results,
        'training_data': {
            'train_size': int(len(X_train)),
            'test_size': int(len(X_test)),
            'features_count': int(X.shape[1]),
            'distribution': features_info['label_distribution'],
            'ratio': features_info['normal_anomaly_ratio'],
            'class_weights': class_weights
        }
    }
    
    # Determine best model based on F1-Score
    best_model = None
    best_score = 0.0
    
    if lr_model is not None and 'f1' in lr_metrics:
        score_lr = lr_metrics.get('f1', 0)
        if score_lr > best_score:
            best_model = 'Logistic Regression'
            best_score = score_lr
    
    if rf_model is not None and 'f1' in rf_metrics:
        score_rf = rf_metrics.get('f1', 0)
        if score_rf > best_score:
            best_model = 'Random Forest'
            best_score = score_rf
    
    if best_model:
        results['best_model'] = best_model
        results['best_score'] = float(best_score)
        print(f"\n BEST MODEL: {best_model}")
        print(f"   F1 Score: {best_score:.4f}")
    else:
        print(f"\n  No models available")
    
    # Save results
    try:
        with open(os.path.join(REPORTS_DIR, 'model_results_.json'), 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        print(f" Results saved")
    except Exception as e:
        print(f"  Error saving results: {e}")
    
    print(" STEP 3 COMPLETED")
    return results, lr_model, rf_model, X_test, y_test

# =============================================================================
# STEP 4: INTERPRETATION WITH PERMUTATION - 
# =============================================================================
def interpret__models(rf_model, lr_model, X, y, X_test, y_test, features_info, results):
    """
    STEP 4: Model interpretation with permutation importance - 
    """
    print("\n" + "=" * 80)
    print("STEP 4: MODEL INTERPRETATION AND FEATURE ANALYSIS")
    print("=" * 80)
    
    # =========================================================================
    # 1. PERMUTATION IMPORTANCE - RANDOM FOREST
    # =========================================================================
    print("\n PERMUTATION IMPORTANCE - RANDOM FOREST")
    print("-" * 50)
    
    if rf_model is not None and X_test is not None and len(X_test) > 0:
        try:
            print(" Calculating permutation importance...")
            print(f"  • Available features: {len(features_info['feature_names'])}")
            
            # Use a subsample to speed up
            if len(X_test) > 1000:
                sample_idx = np.random.choice(len(X_test), 1000, replace=False)
                X_test_sample = X_test.iloc[sample_idx]
                y_test_sample = y_test[sample_idx]
            else:
                X_test_sample = X_test
                y_test_sample = y_test
            
            # Calculate permutation importance with adapted scoring
            perm_importance = permutation_importance(
                estimator=rf_model,
                X=X_test_sample,
                y=y_test_sample,
                n_repeats=5,  
                random_state=42,
                scoring='f1',
                n_jobs=-1
            )
            
            # Create DataFrame with results
            perm_df = pd.DataFrame({
                'feature': features_info['feature_names'],
                'importance_mean': perm_importance.importances_mean,
                'importance_std': perm_importance.importances_std
            }).sort_values('importance_mean', ascending=False)
            
            # Display results
            print(f"\n TOP 20 FEATURES BY PERMUTATION IMPORTANCE:")
            print("   (Average F1-Score decrease after permutation)")
            print("-" * 70)
            
            for i, (_, row) in enumerate(perm_df.head(20).iterrows(), 1):
                feature_name = str(row['feature'])
                importance = row['importance_mean']
                std = row['importance_std']
                
                # Interpretation
                interpretation = ""
                if 'type' in feature_name.lower():
                    interpretation = "→ Block type"
                elif feature_name.startswith('E'):
                    interpretation = f"→ Event {feature_name}"
                
                print(f"  {i:2}. {feature_name:20} : {importance:.6f} ± {std:.6f} {interpretation}")
            
            # IMPORTANCE VISUALIZATION
            print(f"\n CREATING VISUALIZATIONS...")
            
            # Importance plot
            plt.figure(figsize=(12, 10))
            
            top_n = min(20, len(perm_df))
            top_features = perm_df.head(top_n)
            
            y_pos = np.arange(top_n)
            
            # Sort to have highest importance at top
            top_features = top_features.sort_values('importance_mean', ascending=True)
            
            bars = plt.barh(y_pos, top_features['importance_mean'].values, 
                          xerr=top_features['importance_std'].values,
                          color='steelblue', alpha=0.7, edgecolor='black', 
                          error_kw=dict(ecolor='red', alpha=0.5))
            
            plt.yticks(y_pos, top_features['feature'].values)
            plt.xlabel('F1-Score Decrease After Permutation', fontsize=12)
            plt.ylabel('Features', fontsize=12)
            plt.title(f'Permutation Importance - Top {top_n} Features\n(Random Forest)', fontsize=14)
            plt.grid(True, alpha=0.3, axis='x')
            
            # Add values
            for i, (bar, importance) in enumerate(zip(bars, top_features['importance_mean'].values)):
                plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                        f'{importance:.6f}', va='center', fontsize=9)
            
            plt.tight_layout()
            plt.savefig(os.path.join(VISUALIZATION_DIR, 'permutation_importance_.png'), dpi=150)
            plt.close()
            print(f"  ✓ Permutation importance plot saved")
            
            # Save data
            perm_df.to_csv(os.path.join(REPORTS_DIR, 'permutation_importance_.csv'), index=False)
            print(f"   Permutation importance data saved")
            
        except Exception as e:
            print(f" Error in permutation importance: {e}")
    else:
        print("  Random Forest not available for importance analysis")
    
    # =========================================================================
    # 2. COEFFICIENT ANALYSIS - LOGISTIC REGRESSION
    # =========================================================================
    print("\n LOGISTIC REGRESSION COEFFICIENTS")
    print("-" * 50)
    
    if lr_model is not None and hasattr(lr_model, 'coef_'):
        try:
            coefs = lr_model.coef_[0]
            features = features_info['feature_names']
            
            # Create DataFrame
            coef_df = pd.DataFrame({
                'feature': features,
                'coefficient': coefs,
                'abs_coefficient': np.abs(coefs)
            }).sort_values('abs_coefficient', ascending=False)
            
            print("\n TOP 15 FEATURES WITH HIGHEST ABSOLUTE COEFFICIENTS:")
            print("   (Impact on anomaly prediction)")
            print("-" * 70)
            
            for i, (_, row) in enumerate(coef_df.head(15).iterrows(), 1):
                feature_name = str(row['feature'])
                coef = row['coefficient']
                abs_coef = row['abs_coefficient']
                
                interpretation = "→ Associated with ANOMALIES" if coef > 0 else "→ Associated with NORMAL"
                if 'type' in feature_name.lower():
                    interpretation += " (Block type)"
                elif feature_name.startswith('E'):
                    interpretation += f" (Event {feature_name})"
                
                print(f"  {i:2}. {feature_name:20} : {coef:+.6f} |abs|={abs_coef:.6f} {interpretation}")
            
            # COEFFICIENT VISUALIZATION
            plt.figure(figsize=(12, 8))
            
            top_n = min(15, len(coef_df))
            top_coefs = coef_df.head(top_n).sort_values('coefficient', ascending=True)
            
            y_pos = np.arange(top_n)
            colors = ['red' if c < 0 else 'green' for c in top_coefs['coefficient'].values]
            
            bars = plt.barh(y_pos, top_coefs['coefficient'].values, 
                          color=colors, alpha=0.7, edgecolor='black')
            
            plt.yticks(y_pos, top_coefs['feature'].values)
            plt.xlabel('Coefficient', fontsize=12)
            plt.ylabel('Features', fontsize=12)
            plt.title('Logistic Regression Coefficients\n(Impact on Anomaly Prediction)', fontsize=14)
            plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
            plt.grid(True, alpha=0.3, axis='x')
            
            # Add values
            for bar, coef in zip(bars, top_coefs['coefficient'].values):
                x_pos = bar.get_width()
                ha = 'left' if x_pos > 0 else 'right'
                offset = 0.01 if x_pos > 0 else -0.01
                plt.text(x_pos + offset, bar.get_y() + bar.get_height()/2,
                        f'{coef:+.3f}', ha=ha, va='center', fontsize=9)
            
            plt.tight_layout()
            plt.savefig(os.path.join(VISUALIZATION_DIR, 'logistic_coefficients_.png'), dpi=150)
            plt.close()
            print(f"\n  ✓ Coefficient plot saved")
            
            # Save data
            coef_df.to_csv(os.path.join(REPORTS_DIR, 'logistic_coefficients_.csv'), index=False)
            print(f"   Coefficient data saved")
            
        except Exception as e:
            print(f"  Error in coefficient analysis: {e}")
    else:
        print("  Logistic Regression not available for coefficient analysis")
    
    # =========================================================================
    # 3. CLASS IMBALANCE ANALYSIS AND CONSEQUENCES
    # =========================================================================
    print("\n" + "=" * 60)
    print("⚖️  CLASS IMBALANCE ANALYSIS")
    print("=" * 60)
    
    ratio = float(features_info['normal_anomaly_ratio'].split(':')[0])
    
    print(f"\n DATASET CHARACTERISTICS:")
    print(f"  • Normal/Anomaly ratio: {ratio:.1f}:1")
    print(f"  • Percentage of anomalies: {100/(ratio+1):.1f}%")
    print(f"  • Percentage of normal: {100*ratio/(ratio+1):.1f}%")
    
    print(f"    - Accuracy: {ratio/(ratio+1):.3f} ({ratio/(ratio+1)*100:.1f}%)")
    print(f"    - Recall for anomalies: 0.000")
    print(f"    - F1-Score for anomalies: 0.000")
    
    f1_score_result = results.get('best_score', 0)
    
    print(f"  • Best F1-Score: {f1_score_result:.4f}")
    print(f"  • Improvement vs naïve classifier: {'YES' if f1_score_result > 0 else 'NO'}")
    
    # =========================================================================
    # 4. SYNTHESIS 
    # =========================================================================
    print("\n" + "=" * 50)
    print("💡 SYNTHESIS ")
    print("=" * 50)
    
    if f1_score_result < 0.1:
        conclusions = [
            "  VERY LOW PERFORMANCE (F1-Score < 0.1)",
            "The model detects few anomalies despite class weight adjustment.",
            
        ]
    elif f1_score_result < 0.3:
        conclusions = [
            f"  LOW PERFORMANCE (F1-Score = {f1_score_result:.3f})",
            "The model detects some anomalies but with many false positives."
        ]
    else:
        conclusions = [
            f"✓ ACCEPTABLE PERFORMANCE (F1-Score = {f1_score_result:.3f})",
            "The model reasonably detects anomalies considering the imbalance."
        ]
    
    for conclusion in conclusions:
        print(f"  {conclusion}")
    
    print(f"\n🎯 RECOMMENDED IMPROVEMENT STRATEGIES:")
    print("-" * 60)
    
    
    # =========================================================================
    # 5. SAVE DETAILED INTERPRETATION REPORT
    # =========================================================================
    print(f"\n SAVING DETAILED INTERPRETATION REPORT...")
    
    interpretation_report = {
        'analysis_date': pd.Timestamp.now().isoformat(),
        'data_characteristics': {
            'total_samples': int(len(X)),
            'features': int(X.shape[1]),
            'label_distribution': features_info['label_distribution'],
            'normal_anomaly_ratio': features_info['normal_anomaly_ratio'],
            'anomaly_percentage': f"{100/(ratio+1):.1f}%"
        },
        'model_performance': {
            'best_model': results.get('best_model', 'N/A'),
            'best_f1_score': float(results.get('best_score', 0)),
            'logistic_regression': results.get('logistic_regression', {}).get('metrics', {}),
            'random_forest': results.get('random_forest', {}).get('metrics', {})
        },
        'important_features_analysis': {
            'top_permutation_importance': perm_df.head(10)[['feature', 'importance_mean']].to_dict('records') if 'perm_df' in locals() else [],
            'top_logistic_coefficients': coef_df.head(10)[['feature', 'coefficient']].to_dict('records') if 'coef_df' in locals() else []
        },
        'imbalance_analysis': {
            'ratio': float(ratio),
            'naive_classifier_performance': {
                'accuracy': float(ratio/(ratio+1)),
                'anomaly_recall': 0.0,
                'anomaly_f1': 0.0
            },
            'improvement_achieved': f1_score_result > 0
        },
        'conclusions': conclusions
    }
    
    # Save report with UTF-8 encoding
    try:
        with open(os.path.join(REPORTS_DIR, 'interpretation_report_.json'), 'w', encoding='utf-8') as f:
            json.dump(interpretation_report, f, indent=2, ensure_ascii=False)
        print(f" INTERPRETATION REPORT SAVED")
        print(f"   📍 {REPORTS_DIR}/interpretation_report_.json")
    except Exception as e:
        print(f" Error saving report: {e}")
    
    print("\n" + "=" * 80)
    print(" STEP 4 COMPLETED: Interpretation successfully completed")
    print("=" * 80)
    
    return results

# =============================================================================
# MAIN FUNCTION
# =============================================================================
def main():

    print("\n" + "=" * 80)
    print("HDFS LOG ANOMALY DETECTION ANALYSIS")
    print("=" * 80)
    
    print(f"  • Maximum samples: {MAX_SAMPLES}")
    print(f"  • Data folder: data/raw/hdfs_v1")
    print(f"  • Results folder: {RESULTS_DIR}")
    print(f"  • Imbalanced data techniques: YES")
    
    # STEP 1: Data loading
    loaded_data = load_hdfs_data_v1("data/raw/hdfs_v1")
    if loaded_data is None:
        print(" Stopping: data not loaded")
        return
    
    # Structure analysis
    analyze_log_structure(loaded_data.get('traces'), loaded_data.get('templates'))
    
    # STEP 2: Data preparation
    X, y, block_ids, features_info = prepare_training_data(loaded_data)
    if X is None or y is None:
        print(" Stopping: data preparation failed")
        return
    
    # STEP 3: Model building
    results, lr_model, rf_model, X_test, y_test = build__models(X, y, features_info)
    if results is None:
        print(" Stopping: model building failed")
        return
    
    # STEP 4: Interpretation
    results = interpret__models(rf_model, lr_model, X, y, X_test, y_test, features_info, results)
    
    # FINAL REPORT
    print("\n" + "=" * 80)
    print(" ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    
    print(f"\n RESULTS AVAILABLE IN: {RESULTS_DIR}")
    
    # List generated files
    print(f"\n GENERATED FILES:")
    files = [
        ('label_distribution_imbalance.png', VISUALIZATION_DIR),
        ('confusion_matrices_.png', VISUALIZATION_DIR),
        ('performance_curves.png', VISUALIZATION_DIR),
        ('model_comparison_.png', VISUALIZATION_DIR),
        ('permutation_importance_.png', VISUALIZATION_DIR),
        ('logistic_coefficients_.png', VISUALIZATION_DIR),
        ('permutation_importance_.csv', REPORTS_DIR),
        ('logistic_coefficients_.csv', REPORTS_DIR),
        ('cross_validation_results_.csv', REPORTS_DIR),
        ('interpretation_report_.json', REPORTS_DIR),
        ('model_results_.json', REPORTS_DIR),
        ('executive_report_.json', RESULTS_DIR)
    ]
    
    for filename, folder in files:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            size = os.path.getsize(path) / 1024  # Size in KB
            print(f"  ✓ {filename} ({size:.1f} KB)")
    
    if 'best_model' in results:
        f1_score_result = results.get('best_score', 0)
        ratio = features_info['normal_anomaly_ratio']
        
        print(f"\n FINAL  RESULTS:")
        print(f"  • Best model: {results['best_model']}")
        print(f"  • F1 Score: {f1_score_result:.4f}")
        print(f"  • Normal/Anomaly ratio: {ratio}")
        
        # Final interpretation
        print(f"\n FINAL SYNTHESIS:")
        
        if f1_score_result < 0.1:
            print(f"   VERY LOW PERFORMANCE")
            print(f"  • Extreme imbalance ({ratio}) severely limits performance")
        elif f1_score_result < 0.3:
            print(f"    LOW PERFORMANCE")
        else:
            print(f"   SATISFACTORY PERFORMANCE")
    
    # Final executive report
    executive_report = {
        'execution_date': pd.Timestamp.now().isoformat(),
        'version': '_v1.0',
        'execution_parameters': {
            'max_samples': MAX_SAMPLES,
            'train_test_split': '70/30 stratified',
            'imbalance_handling': 'Class weights (no resampling)',
            'cross_validation': 'Stratified K-Fold (3 folds)',
            'correlation_handling': 'Removal >70%',
            'encoding': 'UTF-8'
        },
        'data_characteristics': {
            'total_samples': int(len(X)),
            'initial_features': len(loaded_data.get('matrix', pd.DataFrame()).columns) - 1 if 'matrix' in loaded_data else 0,
            'final_features': int(X.shape[1]),
            'class_distribution': features_info['label_distribution'],
            'normal_anomaly_ratio': features_info['normal_anomaly_ratio'],
            'anomaly_percentage': f"{100/(float(ratio.split(':')[0])+1):.1f}%"
        },
        'model_results': {
            'best_model': results.get('best_model', 'N/A'),
            'best_f1_score': float(results.get('best_score', 0)),
            'logistic_regression_f1': float(results.get('logistic_regression', {}).get('metrics', {}).get('f1', 0)),
            'random_forest_f1': float(results.get('random_forest', {}).get('metrics', {}).get('f1', 0)),
            'logistic_regression_auc_pr': float(results.get('logistic_regression', {}).get('metrics', {}).get('auc_pr', 0)),
            'random_forest_auc_pr': float(results.get('random_forest', {}).get('metrics', {}).get('auc_pr', 0))
        },
        'important_features': {
            'top_5_permutation': [f['feature'] for f in results.get('important_features_analysis', {}).get('top_permutation_importance', [])[:5]] if 'important_features_analysis' in results else [],
            'top_5_coefficients': [f['feature'] for f in results.get('important_features_analysis', {}).get('top_logistic_coefficients', [])[:5]] if 'important_features_analysis' in results else []
        },
        'global_evaluation': {
            'performance': 'Very low' if f1_score_result < 0.1 else 'Low' if f1_score_result < 0.3 else 'Satisfactory',
            'main_challenge': 'Extreme class imbalance',
            'main_recommendation': 'Implement imbalanced data techniques (SMOTE, XGBoost)'
        }
    }
    
    try:
        with open(os.path.join(RESULTS_DIR, 'executive_report_.json'), 'w', encoding='utf-8') as f:
            json.dump(executive_report, f, indent=2)
        print(f"\n Executive report: {RESULTS_DIR}/executive_report_.json")
    except Exception as e:
        print(f"  Error creating executive report: {e}")
    
    print("\n" + "=" * 80)
    print(" ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    main()