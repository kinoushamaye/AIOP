#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os
import re
import json
import glob
from datetime import datetime
from typing import Tuple, List, Optional, Dict, Any
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, TimeSeriesSplit, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    precision_score, recall_score, roc_auc_score, 
    classification_report, confusion_matrix, 
    roc_curve, f1_score, average_precision_score,
    precision_recall_curve
)
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# Drain3 import
try:
    from drain3 import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig
    from drain3.masking import MaskingInstruction
    DRAIN3_AVAILABLE = True
    print(" Drain3 loaded successfully")
except Exception as e:
    print(f"  Drain3 not available: {e}")
    print("📦 Installation: pip install drain3")
    DRAIN3_AVAILABLE = False

# =============================================================================
# CONFIGURATION FOR HADOOP DATASET
# =============================================================================

# Analysis parameters
MIN_SESSION_LOGS = 3
SESSION_GAP_SECONDS = 30  # Log grouping interval
PROGRESS_PRINT_EVERY = 1000

# Results directories
RESULTS_DIR = 'results/hadoop_structured_permutation'
VIS_DIR = os.path.join(RESULTS_DIR, 'visualizations')
REPORTS_DIR = os.path.join(RESULTS_DIR, 'reports')
os.makedirs(VIS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print(f" Directories created:")
print(f"  • Results: {RESULTS_DIR}")
print(f"  • Visualizations: {VIS_DIR}")
print(f"  • Reports: {REPORTS_DIR}")

# Anomaly labels (manual annotations)
ANOMALY_LABELS = {
    # WordCount - Normal
    'application_1445087491445_0005': {'app_type': 'WordCount', 'anomaly_type': 'normal'},
    'application_1445087491445_0007': {'app_type': 'WordCount', 'anomaly_type': 'normal'},
    'application_1445175094696_0005': {'app_type': 'WordCount', 'anomaly_type': 'normal'},
    
    # WordCount - Machine down
    'application_1445087491445_0001': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445087491445_0002': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445087491445_0003': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445087491445_0004': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445087491445_0006': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445087491445_0008': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445087491445_0009': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445087491445_0010': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445094324383_0001': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445094324383_0002': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445094324383_0003': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445094324383_0004': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    'application_1445094324383_0005': {'app_type': 'WordCount', 'anomaly_type': 'machine_down'},
    
    # WordCount - Network disconnection
    'application_1445175094696_0001': {'app_type': 'WordCount', 'anomaly_type': 'network_disconnection'},
    'application_1445175094696_0002': {'app_type': 'WordCount', 'anomaly_type': 'network_disconnection'},
    'application_1445175094696_0003': {'app_type': 'WordCount', 'anomaly_type': 'network_disconnection'},
    'application_1445175094696_0004': {'app_type': 'WordCount', 'anomaly_type': 'network_disconnection'},
    
    # WordCount - Disk full
    'application_1445182159119_0001': {'app_type': 'WordCount', 'anomaly_type': 'disk_full'},
    'application_1445182159119_0002': {'app_type': 'WordCount', 'anomaly_type': 'disk_full'},
    'application_1445182159119_0003': {'app_type': 'WordCount', 'anomaly_type': 'disk_full'},
    'application_1445182159119_0004': {'app_type': 'WordCount', 'anomaly_type': 'disk_full'},
    'application_1445182159119_0005': {'app_type': 'WordCount', 'anomaly_type': 'disk_full'},
    
    # PageRank - Normal
    'application_1445062781478_0011': {'app_type': 'PageRank', 'anomaly_type': 'normal'},
    'application_1445062781478_0016': {'app_type': 'PageRank', 'anomaly_type': 'normal'},
    'application_1445062781478_0019': {'app_type': 'PageRank', 'anomaly_type': 'normal'},
    'application_1445076437777_0002': {'app_type': 'PageRank', 'anomaly_type': 'normal'},
    'application_1445076437777_0005': {'app_type': 'PageRank', 'anomaly_type': 'normal'},
    'application_1445144423722_0021': {'app_type': 'PageRank', 'anomaly_type': 'normal'},
    'application_1445144423722_0024': {'app_type': 'PageRank', 'anomaly_type': 'normal'},
    'application_1445182159119_0012': {'app_type': 'PageRank', 'anomaly_type': 'normal'},
    
    # PageRank - Machine down
    'application_1445062781478_0012': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445062781478_0013': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445062781478_0014': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445062781478_0015': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445062781478_0017': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445062781478_0018': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445062781478_0020': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445076437777_0001': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445076437777_0003': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445076437777_0004': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445182159119_0016': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445182159119_0017': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445182159119_0018': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445182159119_0019': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    'application_1445182159119_0020': {'app_type': 'PageRank', 'anomaly_type': 'machine_down'},
    
    # PageRank - Network disconnection
    'application_1445144423722_0020': {'app_type': 'PageRank', 'anomaly_type': 'network_disconnection'},
    'application_1445144423722_0022': {'app_type': 'PageRank', 'anomaly_type': 'network_disconnection'},
    'application_1445144423722_0023': {'app_type': 'PageRank', 'anomaly_type': 'network_disconnection'},
    
    # PageRank - Disk full
    'application_1445182159119_0011': {'app_type': 'PageRank', 'anomaly_type': 'disk_full'},
    'application_1445182159119_0013': {'app_type': 'PageRank', 'anomaly_type': 'disk_full'},
    'application_1445182159119_0014': {'app_type': 'PageRank', 'anomaly_type': 'disk_full'},
    'application_1445182159119_0015': {'app_type': 'PageRank', 'anomaly_type': 'disk_full'},
}

# Applications considered anomalous
ANOMALY_TYPES = ['machine_down', 'network_disconnection', 'disk_full']

plt.style.use('default')
sns.set_palette("husl")

# =============================================================================
# SPECIFIC PARSING FUNCTIONS FOR HADOOP DATASET
# =============================================================================

def load_anomaly_labels(label_file_path: str) -> Dict[str, Dict]:
    """Load anomaly labels from file"""
    if not os.path.exists(label_file_path):
        print(f"  Label file not found: {label_file_path}")
        print("Using hardcoded labels...")
        return ANOMALY_LABELS
    
    print(f" Loading labels: {label_file_path}")
    
    labels = {}
    
    try:
        with open(label_file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
            # Parse content
            current_app = None
            current_anomaly_type = None
            
            for line in content.split('\n'):
                line = line.strip()
                
                if not line:
                    continue
                
                # Detect sections
                if line.startswith('###'):
                    current_app = line.replace('###', '').strip()
                elif line.startswith('Normal:'):
                    current_anomaly_type = 'normal'
                elif line.startswith('Machine down:'):
                    current_anomaly_type = 'machine_down'
                elif line.startswith('Network disconnection:'):
                    current_anomaly_type = 'network_disconnection'
                elif line.startswith('Disk full:'):
                    current_anomaly_type = 'disk_full'
                elif line.startswith('+ application_'):
                    # Extract application ID
                    app_id = line.replace('+', '').strip()
                    if current_app and current_anomaly_type:
                        labels[app_id] = {
                            'app_type': current_app,
                            'anomaly_type': current_anomaly_type
                        }
    
    except Exception as e:
        print(f" Error loading labels: {e}")
        return ANOMALY_LABELS
    
    print(f"✓ {len(labels)} labels loaded")
    return labels

def find_hadoop_application_dirs(base_path: str) -> List[str]:

    print(f"🔍 Searching for application_* directories in: {base_path}")
    
    if not os.path.exists(base_path):
        print(f" Path not found: {base_path}")
        return []
    
    # Recursively find all application_* directories
    application_dirs = []
    
    level1_dirs = glob.glob(os.path.join(base_path, "application_*"))
    application_dirs.extend([d for d in level1_dirs if os.path.isdir(d)])
    
    for root, dirs, files in os.walk(base_path):
        for dir_name in dirs:
            if dir_name.startswith('application_'):
                app_dir = os.path.join(root, dir_name)
                if app_dir not in application_dirs:
                    application_dirs.append(app_dir)
    
    print(f"✓ {len(application_dirs)} application_* directories found")
    
    for i, app_dir in enumerate(application_dirs[:10]):
        print(f"  {i+1}. {os.path.basename(app_dir)}")
    
    if len(application_dirs) > 10:
        print(f"  ... and {len(application_dirs) - 10} more")
    
    return application_dirs

def find_container_logs_in_app(app_dir: str) -> List[str]:
    if not os.path.exists(app_dir):
        return []
    
    container_logs = []
    
    container_files = glob.glob(os.path.join(app_dir, "container_*"))
    container_logs.extend([f for f in container_files if os.path.isfile(f)])
    
    for root, dirs, files in os.walk(app_dir):
        for file in files:
            if file.startswith('container_'):
                container_logs.append(os.path.join(root, file))
    
    # Avoid duplicates
    container_logs = list(set(container_logs))
    
    return container_logs

def setup_drain3_for_hadoop_containers() -> Optional[TemplateMiner]:
    """Drain3 configuration """
    if not DRAIN3_AVAILABLE:
        print(" Drain3 not available. ")
        return None

    config = TemplateMinerConfig()
    config.profiling_enabled = False
    config.snapshot_enabled = False
    config.drain_sim_th = 0.4  
    config.drain_depth = 4
    config.drain_max_children = 150
    config.drain_max_clusters = 10000
    config.drain_extra_delimiters = "_-:;.,()[]<>/{}|=@#"
    config.drain_remove_numbers = False

    config.masking_instructions = [
        # Various timestamps
        MaskingInstruction(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3,6}', '<TIMESTAMP>'),
        MaskingInstruction(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3,6}', '<TIMESTAMP>'),
        
        # Specific Hadoop IDs
        MaskingInstruction(r'application_\d+_\d{4,}', '<APP_ID>'),
        MaskingInstruction(r'container_\d+_\d+_\d+_\d+', '<CONTAINER_ID>'),
        MaskingInstruction(r'attempt_\d+_\d+_\d+_\d+_\d+', '<ATTEMPT_ID>'),
        MaskingInstruction(r'task_\d+_\d+_\d+', '<TASK_ID>'),
        MaskingInstruction(r'stage_\d+', '<STAGE_ID>'),
        
        # Hostnames and IPs
        MaskingInstruction(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', '<IP>'),
        MaskingInstruction(r'[\w\-]+\.\w+\.\w+', '<HOSTNAME>'),
        
        # File paths
        MaskingInstruction(r'/tmp/hadoop[^ ]+', '<TMP_PATH>'),
        MaskingInstruction(r'/user/[^/ ]+/[^ ]+', '<USER_PATH>'),
        
        # Numbers and values
        MaskingInstruction(r'\b\d+\b', '<NUM>'),
        MaskingInstruction(r'\d+\.\d+', '<FLOAT>'),
        MaskingInstruction(r'0x[0-9a-f]+', '<HEX>'),
        
        # Memory and file sizes
        MaskingInstruction(r'\d+\s*(?:MB|GB|KB|bytes|B)', '<SIZE>'),
        MaskingInstruction(r'\d+\s*(?:ms|s|m|h)', '<TIME_UNIT>'),
    ]

    return TemplateMiner(config=config)

def preprocess_container_log(line: str) -> str:
    """Preprocessing for Hadoop container logs"""
    if not line:
        return line
    
    s = line
    
    # Timestamps
    s = re.sub(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3,6}', '<TIMESTAMP>', s)
    s = re.sub(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3,6}', '<TIMESTAMP>', s)
    
    # Hadoop IDs
    s = re.sub(r'application_\d+_\d{4,}', '<APP_ID>', s)
    s = re.sub(r'container_\d+_\d+_\d+_\d+', '<CONTAINER_ID>', s)
    s = re.sub(r'attempt_\d+_\d+_\d+_\d+_\d+', '<ATTEMPT_ID>', s)
    s = re.sub(r'task_\d+_\d+_\d+', '<TASK_ID>', s)
    
    # IPs
    s = re.sub(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', '<IP>', s)
    
    return s

def extract_container_timestamp(log_line: str) -> Optional[datetime]:
    """Extract timestamp from container logs"""
    patterns = [
        # Format: 2015-10-16 10:18:09,641
        r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3}',
        # Format: 2015-10-16 10:18:09.641
        r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.\d{3}',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, log_line)
        if match:
            try:
                timestamp_str = match.group(1)
                return datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S')
            except Exception:
                continue
    return None

def extract_container_log_info(log_line: str) -> Dict[str, str]:
    """Extract information from a container log line"""
    info = {}
    
    # Log level
    level_match = re.search(r'\b(INFO|ERROR|WARN|DEBUG|FATAL)\b', log_line)
    if level_match:
        info['level'] = level_match.group(1)
    
    # Class/component
    if 'org.apache.hadoop' in log_line:
        # Extract Hadoop component
        comp_match = re.search(r'org\.apache\.(hadoop|spark)\.([\w\.]+)', log_line)
        if comp_match:
            info['component'] = f"{comp_match.group(1)}.{comp_match.group(2)}"
    
    # Error message
    if 'Exception' in log_line or 'Error' in log_line:
        # Try to extract exception type
        exception_match = re.search(r'(\w+Exception|\w+Error)', log_line)
        if exception_match:
            info['exception'] = exception_match.group(1)
    
    return info

def detect_container_error(log_line: str) -> bool:
    """Detect errors in container logs"""
    # ERROR or FATAL level
    if re.search(r'\b(ERROR|FATAL)\b', log_line):
        return True
    
    # Exceptions
    if re.search(r'\bException\b|\bError\b', log_line):
        # Avoid stack trace lines
        if not re.search(r'^\s+at\s+', log_line):
            return True
    
    # Common error messages
    error_patterns = [
        r'failed',
        r'failure',
        r'could not',
        r'unable to',
        r'timeout',
        r'connection refused',
        r'connection failed',
        r'no space',
        r'disk full',
        r'out of memory',
        r'OOM',
        r'permission denied',
    ]
    
    return any(re.search(pattern, log_line, re.IGNORECASE) for pattern in error_patterns)

def detect_container_warning(log_line: str) -> bool:
    """Detect warnings in container logs"""
    if re.search(r'\bWARN\b', log_line, re.IGNORECASE):
        return True
    
    warning_patterns = [
        r'warning',
        r'slow',
        r'retrying',
        r'waiting',
        r'high latency',
    ]
    
    return any(re.search(pattern, log_line, re.IGNORECASE) for pattern in warning_patterns)

def detect_machine_down_pattern(log_line: str) -> bool:
    """Detect 'machine down' patterns"""
    machine_down_patterns = [
        r'connection refused',
        r'connection timeout',
        r'host unreachable',
        r'no route to host',
        r'heartbeat stopped',
        r'node dead',
        r'node failed',
        r'machine down',
        r'shutdown',
    ]
    
    return any(re.search(pattern, log_line, re.IGNORECASE) for pattern in machine_down_patterns)

def detect_network_disconnection_pattern(log_line: str) -> bool:
    """Detect 'network disconnection' patterns"""
    network_patterns = [
        r'network error',
        r'network failure',
        r'disconnect',
        r'socket error',
        r'io exception',
        r'broken pipe',
        r'reset by peer',
        r'connection lost',
    ]
    
    return any(re.search(pattern, log_line, re.IGNORECASE) for pattern in network_patterns)

def detect_disk_full_pattern(log_line: str) -> bool:
    """Detect 'disk full' patterns"""
    disk_patterns = [
        r'no space left',
        r'disk full',
        r'quota exceeded',
        r'out of disk space',
        r'write failed.*disk',
        r'disk error',
        r'storage full',
    ]
    
    return any(re.search(pattern, log_line, re.IGNORECASE) for pattern in disk_patterns)

def calculate_container_session_duration(log_entries: List[dict]) -> float:
    """Calculate container session duration"""
    timestamps = [l['timestamp'] for l in log_entries if l.get('timestamp') is not None]
    if len(timestamps) >= 2:
        return (max(timestamps) - min(timestamps)).total_seconds()
    return 0.0

def parse_container_log_file(log_file_path: str, miner: TemplateMiner, 
                           app_id: str, container_id: str) -> Optional[Dict]:
    if not os.path.exists(log_file_path):
        return None
    
    log_entries = []
    line_count = 0
    
    try:
        with open(log_file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line_count += 1
                raw_line = line.strip()
                if not raw_line:
                    continue
                
                ts = extract_container_timestamp(raw_line)
                clean_line = preprocess_container_log(raw_line)
                
                # Parsing with Drain3
                try:
                    result = miner.add_log_message(clean_line)
                    template_id = result.get('cluster_id', -1)
                except Exception:
                    template_id = -1
                
                log_entry = {
                    'raw_log': raw_line,
                    'clean_log': clean_line,
                    'template_id': template_id,
                    'timestamp': ts,
                }
                
                log_entries.append(log_entry)
                
                if line_count % 1000 == 0:
                    print(f"    {line_count} lines processed")
    
    except Exception as e:
        print(f"     Error reading {os.path.basename(log_file_path)}: {e}")
        return None
    
    if line_count == 0:
        return None
    
    # Extract container features
    total_logs = len(log_entries)
    duration = calculate_container_session_duration(log_entries)
    
    # Counters
    error_count = sum(1 for l in log_entries if detect_container_error(l['raw_log']))
    warning_count = sum(1 for l in log_entries if detect_container_warning(l['raw_log']))
    machine_down_count = sum(1 for l in log_entries if detect_machine_down_pattern(l['raw_log']))
    network_disconnect_count = sum(1 for l in log_entries if detect_network_disconnection_pattern(l['raw_log']))
    disk_full_count = sum(1 for l in log_entries if detect_disk_full_pattern(l['raw_log']))
    
    # Log level analysis
    levels = []
    for l in log_entries:
        info = extract_container_log_info(l['raw_log'])
        levels.append(info.get('level', 'UNKNOWN'))
    
    level_counts = {}
    for level in levels:
        level_counts[level] = level_counts.get(level, 0) + 1
    
    # Unique templates
    templates = [l['template_id'] for l in log_entries if l['template_id'] != -1]
    unique_templates = len(set(templates))
    
    # Create features
    features = {
        'container_id': container_id,
        'app_id': app_id,
        'total_logs': total_logs,
        'duration_seconds': duration,
        'logs_per_second': total_logs / (duration + 1),
        
        # Counters
        'error_count': error_count,
        'warning_count': warning_count,
        'machine_down_pattern_count': machine_down_count,
        'network_disconnect_pattern_count': network_disconnect_count,
        'disk_full_pattern_count': disk_full_count,
        
        # Ratios
        'error_ratio': error_count / total_logs if total_logs > 0 else 0,
        'warning_ratio': warning_count / total_logs if total_logs > 0 else 0,
        
        # Diversity
        'unique_templates': unique_templates,
        'template_diversity': unique_templates / total_logs if total_logs > 0 else 0,
        
        # Log levels
        'info_count': level_counts.get('INFO', 0),
        'warn_count': level_counts.get('WARN', 0),
        'error_log_count': level_counts.get('ERROR', 0),
        'fatal_count': level_counts.get('FATAL', 0),
        
        # Metadata
        'line_count': line_count,
        'file_name': os.path.basename(log_file_path),
    }
    
    return features

def process_hadoop_application(app_dir: str, anomaly_labels: Dict[str, Dict], 
                              miner: TemplateMiner) -> List[Dict]:
    app_name = os.path.basename(app_dir)
    
    print(f" Processing application: {app_name}")
    
    # Check if this application has a label
    if app_name not in anomaly_labels:
        print(f"    No label found for {app_name}")
        return []
    
    app_info = anomaly_labels[app_name]
    print(f"  Type: {app_info['app_type']}, Anomaly: {app_info['anomaly_type']}")
    
    # Find container logs
    container_logs = find_container_logs_in_app(app_dir)
    print(f"  {len(container_logs)} container files found")
    
    if not container_logs:
        return []
    
    # Process each container
    container_features = []
    
    for i, log_file in enumerate(container_logs):
        if i % 10 == 0:  
            print(f"    Containers processed: {i}/{len(container_logs)}")
        
        container_id = os.path.basename(log_file)
        
        # Parse log file
        features = parse_container_log_file(log_file, miner, app_name, container_id)
        
        if features:
            # Add application metadata
            features['app_type'] = app_info['app_type']
            features['anomaly_type'] = app_info['anomaly_type']
            features['is_anomaly'] = app_info['anomaly_type'] in ANOMALY_TYPES
            
            container_features.append(features)
    
    print(f"  ✓ {len(container_features)} containers processed")
    return container_features

def balance_training_data_only(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    
    # Split train and test (70/30)
    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df['is_anomaly'])
    
    print(f"  Before balancing:")
    print(f"    Train: Normal={sum(train_df['is_anomaly'] == False)}, "
          f"Anomaly={sum(train_df['is_anomaly'] == True)}")
    print(f"    Test:  Normal={sum(test_df['is_anomaly'] == False)}, "
          f"Anomaly={sum(test_df['is_anomaly'] == True)}")
    
    # Balance only training set
    normal_train = train_df[train_df['is_anomaly'] == False]
    anomaly_train = train_df[train_df['is_anomaly'] == True]
    
    if len(normal_train) > len(anomaly_train):
        # Oversample anomalies in training set
        anomaly_oversampled = anomaly_train.sample(n=len(normal_train), replace=True, random_state=42)
        train_balanced = pd.concat([normal_train, anomaly_oversampled])
    else:
        # Oversample normals in training set
        normal_oversampled = normal_train.sample(n=len(anomaly_train), replace=True, random_state=42)
        train_balanced = pd.concat([anomaly_train, normal_oversampled])
    
    # Shuffle balanced training set
    train_balanced = train_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\n  After balancing:")
    print(f"    Train (balanced): Normal={sum(train_balanced['is_anomaly'] == False)}, "
          f"Anomaly={sum(train_balanced['is_anomaly'] == True)}")
    print(f"    Test (original):   Normal={sum(test_df['is_anomaly'] == False)}, "
          f"Anomaly={sum(test_df['is_anomaly'] == True)}")
    
    return train_balanced, test_df

def time_based_cross_validation(df: pd.DataFrame, n_splits: int = 3):
    print("\n" + "="*70)
    print(" TIME-BASED CROSS-VALIDATION")
    print("="*70)
    
    # Sort by timestamp if available, otherwise by index
    if 'timestamp' in df.columns:
        df_sorted = df.sort_values('timestamp').reset_index(drop=True)
    else:
        df_sorted = df.reset_index(drop=True)
    
    total_samples = len(df_sorted)
    fold_size = total_samples // n_splits
    
    results = []
    
    for i in range(1, n_splits):
        # Calculate indices for each split
        train_end_idx = i * fold_size
        test_start_idx = train_end_idx
        test_end_idx = min((i + 1) * fold_size, total_samples)
        
        # Split data
        train_indices = list(range(0, train_end_idx))
        test_indices = list(range(test_start_idx, test_end_idx))
        
        train_df = df_sorted.iloc[train_indices]
        test_df = df_sorted.iloc[test_indices]
        
        print(f"\n🔹 Split {i}:")
        print(f"   Training: samples {min(train_indices)}-{max(train_indices)} "
              f"({len(train_df)} samples)")
        print(f"   Test: samples {min(test_indices)}-{max(test_indices)} "
              f"({len(test_df)} samples)")
        
        if 'is_anomaly' in train_df.columns and 'is_anomaly' in test_df.columns:
            print(f"   Train distribution: "
                  f"Normal={sum(train_df['is_anomaly'] == False)}, "
                  f"Anomaly={sum(train_df['is_anomaly'] == True)}")
            print(f"   Test distribution:  "
                  f"Normal={sum(test_df['is_anomaly'] == False)}, "
                  f"Anomaly={sum(test_df['is_anomaly'] == True)}")
        
        # Prepare features for this split
        feature_cols = [
            'total_logs', 'duration_seconds', 'logs_per_second',
            'error_count', 'warning_count', 
            'machine_down_pattern_count', 'network_disconnect_pattern_count', 'disk_full_pattern_count',
            'error_ratio', 'warning_ratio',
            'unique_templates', 'template_diversity',
            'info_count', 'warn_count', 'error_log_count', 'fatal_count'
        ]
        
        available_cols = [col for col in feature_cols if col in df_sorted.columns]
        
        X_train = train_df[available_cols]
        y_train = train_df['is_anomaly'].astype(int) if 'is_anomaly' in train_df.columns else None
        X_test = test_df[available_cols]
        y_test = test_df['is_anomaly'].astype(int) if 'is_anomaly' in test_df.columns else None
        
        if y_train is None or y_test is None:
            print("     Missing labels, skipping this split")
            continue
        
        if sum(y_train == 1) > 0 and sum(y_train == 0) > 0:
            train_data = pd.concat([X_train, y_train], axis=1)
            normal_train = train_data[train_data['is_anomaly'] == 0]
            anomaly_train = train_data[train_data['is_anomaly'] == 1]
            
            if len(normal_train) > len(anomaly_train):
                anomaly_oversampled = anomaly_train.sample(n=len(normal_train), replace=True, random_state=42)
                train_balanced = pd.concat([normal_train, anomaly_oversampled])
            else:
                normal_oversampled = normal_train.sample(n=len(anomaly_train), replace=True, random_state=42)
                train_balanced = pd.concat([anomaly_train, normal_oversampled])
            
            train_balanced = train_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
            X_train_bal = train_balanced.drop('is_anomaly', axis=1)
            y_train_bal = train_balanced['is_anomaly']
        else:
            X_train_bal = X_train
            y_train_bal = y_train
        
        # Training and evaluation
        rf_model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight='balanced',
            max_depth=10,
            min_samples_split=5,
            n_jobs=-1
        )
        
        rf_model.fit(X_train_bal, y_train_bal)
        y_pred = rf_model.predict(X_test)
        y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'split': i,
            'train_size': len(X_train_bal),
            'test_size': len(X_test),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'auc': roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0,
            'accuracy': (y_pred == y_test).mean()
        }
        
        results.append(metrics)
        
        # Display results for this split
        print(f"    Results Split {i}:")
        print(f"      • Precision: {metrics['precision']:.4f}")
        print(f"      • Recall:    {metrics['recall']:.4f}")
        print(f"      • F1-Score:  {metrics['f1']:.4f}")
        print(f"      • AUC:       {metrics['auc']:.4f}")
        print(f"      • Accuracy:  {metrics['accuracy']:.4f}")
    
    # Summary of cross-validation results
    if results:
        print("\n" + "="*60)
        print(" TIME-BASED CROSS-VALIDATION SUMMARY")
        print("="*60)
        
        df_results = pd.DataFrame(results)
        
        for metric in ['precision', 'recall', 'f1', 'auc', 'accuracy']:
            if metric in df_results.columns:
                mean_val = df_results[metric].mean()
                std_val = df_results[metric].std()
                print(f"   • {metric.capitalize()}: {mean_val:.4f} (±{std_val:.4f})")
        
        # Save results
        cv_results_path = os.path.join(REPORTS_DIR, 'time_based_cross_validation_results.csv')
        df_results.to_csv(cv_results_path, index=False)
        print(f"\n    Results saved: {cv_results_path}")
    
    return results

# =============================================================================
# PERMUTATION IMPORTANCE FUNCTIONS
# =============================================================================

def compute_permutation_importance(model, X_test, y_test, feature_names, n_repeats=5):
    """Compute permutation importance for model interpretation"""
    print("\n🔍 Computing Permutation Importance...")
    
    try:
        # Compute permutation importance with F1 scoring
        perm_importance = permutation_importance(
            estimator=model,
            X=X_test,
            y=y_test,
            n_repeats=n_repeats,
            random_state=42,
            scoring='f1',
            n_jobs=-1
        )
        
        print(" Permutation importance computed successfully!")
        
        # Create DataFrame with results
        perm_df = pd.DataFrame({
            'feature': feature_names,
            'importance_mean': perm_importance.importances_mean,
            'importance_std': perm_importance.importances_std
        }).sort_values('importance_mean', ascending=False)
        
        # Display top features
        print(f"\n TOP 15 FEATURES BY PERMUTATION IMPORTANCE:")
        print("   (Average F1-Score decrease after permutation)")
        print("-" * 70)
        
        for i, (_, row) in enumerate(perm_df.head(15).iterrows(), 1):
            feature_name = str(row['feature'])
            importance = row['importance_mean']
            std = row['importance_std']
            
            interpretation = ""
            if 'error' in feature_name.lower():
                if 'ratio' in feature_name.lower():
                    interpretation = "→ Error frequency is crucial"
                else:
                    interpretation = "→ Error occurrence matters"
            elif 'pattern' in feature_name.lower():
                if 'machine' in feature_name.lower():
                    interpretation = "→ Machine failure patterns"
                elif 'network' in feature_name.lower():
                    interpretation = "→ Network failure patterns"
                elif 'disk' in feature_name.lower():
                    interpretation = "→ Disk failure patterns"
            elif 'duration' in feature_name.lower():
                interpretation = "→ Container runtime behavior"
            elif 'template' in feature_name.lower():
                interpretation = "→ Log pattern diversity"
            elif 'warning' in feature_name.lower():
                interpretation = "→ Warning signals"
            
            print(f"  {i:2}. {feature_name:35} : {importance:.6f} ± {std:.6f} {interpretation}")
        
        return perm_df, perm_importance
        
    except Exception as e:
        print(f" Error computing permutation importance: {e}")
        return None, None

def plot_permutation_importance(perm_df, model_name="Random Forest"):
    try:
        plt.figure(figsize=(12, 10))
        
        top_n = min(15, len(perm_df))
        top_features = perm_df.head(top_n).sort_values('importance_mean', ascending=True)
        
        y_pos = np.arange(top_n)
        
        bars = plt.barh(y_pos, top_features['importance_mean'].values, 
                       xerr=top_features['importance_std'].values,
                       color='steelblue', alpha=0.7, edgecolor='black', 
                       error_kw=dict(ecolor='red', alpha=0.5))
        
        plt.yticks(y_pos, top_features['feature'].values)
        plt.xlabel('Average F1-Score Decrease After Permutation', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.title(f'Permutation Importance - Top {top_n} Features\n({model_name})', fontsize=14)
        plt.grid(True, alpha=0.3, axis='x')
        
        # Add values
        for i, (bar, importance) in enumerate(zip(bars, top_features['importance_mean'].values)):
            plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                    f'{importance:.6f}', va='center', fontsize=9)
        
        plt.tight_layout()
        importance_path = os.path.join(VIS_DIR, f'permutation_importance_{model_name.lower().replace(" ", "_")}.png')
        plt.savefig(importance_path, dpi=150)
        plt.close()
        
        print(f"  ✓ Permutation importance plot saved: {importance_path}")
        
    except Exception as e:
        print(f"    Error plotting permutation importance: {e}")

def interpret_permutation_results(perm_df, model_metrics, dataset_info, model_name):
    print("\n" + "="*60)
    print(f" INTERPRETATION OF PERMUTATION IMPORTANCE FOR {model_name.upper()}")
    print("="*60)
    
    if perm_df is None or perm_df.empty:
        print("No permutation importance data available")
        return
    
    # Get top 5 features
    top_features = perm_df.head(5)
    
    print(f"  • Model Performance: F1-Score = {model_metrics.get('f1', 0):.4f}")
    print(f"  • Dataset: {dataset_info.get('total_samples', 0)} containers")
    print(f"  • Feature Analysis: Based on permutation importance (not coefficients)")
    
    print(f"\n TOP 5 MOST IMPORTANT FEATURES FOR ANOMALY DETECTION:")
    for i, (_, row) in enumerate(top_features.iterrows(), 1):
        feature = row['feature']
        importance = row['importance_mean']
        std = row['importance_std']
        
        # Detailed interpretation based on feature type
        if 'error' in feature.lower():
            print(f"\n  {i}. {feature}")
            print(f"     ↳ What it measures: {'Error frequency' if 'ratio' in feature.lower() else 'Error occurrences'}")
            print(f"     ↳ Impact: High - Removing reduces F1 by {importance:.4f} (±{std:.4f})")
        
        elif 'pattern' in feature.lower():
            pattern_type = ""
            if 'machine' in feature.lower():
                pattern_type = "machine failures"
            elif 'network' in feature.lower():
                pattern_type = "network issues"
            elif 'disk' in feature.lower():
                pattern_type = "disk problems"
            
            print(f"\n  {i}. {feature}")
            print(f"     ↳ What it measures: Specific {pattern_type} patterns")
            print(f"     ↳ Impact: Medium-High - Removing reduces F1 by {importance:.4f} (±{std:.4f})")
        
        elif 'duration' in feature.lower():
            print(f"\n  {i}. {feature}")
            print(f"     ↳ Impact: Medium - Removing reduces F1 by {importance:.4f} (±{std:.4f})")
        
        elif 'template' in feature.lower():
            print(f"\n  {i}. {feature}")
            print(f"     ↳ What it measures: Diversity of log message patterns")
            print(f"     ↳ Why it's important: Abnormal containers often have unusual log patterns")
            print(f"     ↳ Impact: Medium - Removing reduces F1 by {importance:.4f} (±{std:.4f})")
        
        else:
            print(f"\n  {i}. {feature}")
            print(f"     ↳ Impact: Removing reduces F1 by {importance:.4f} (±{std:.4f})")
    
    # Overall model interpretation
    f1_score = model_metrics.get('f1', 0)
    print(f"\n📈 OVERALL MODEL ASSESSMENT:")
    
    if f1_score > 0.8:
        print(f"   EXCELLENT PERFORMANCE (F1 = {f1_score:.3f})")
        print("     • The model reliably detects anomalies")
    
    elif f1_score > 0.6:
        print(f"    GOOD PERFORMANCE (F1 = {f1_score:.3f})")
        print("     • Model detects anomalies reasonably well")
    
    elif f1_score > 0.4:
        print(f"    MODERATE PERFORMANCE (F1 = {f1_score:.3f})")
        print("     • Basic anomaly detection capability")    
    else:
        print(f" POOR PERFORMANCE (F1 = {f1_score:.3f})")
    

# =============================================================================
# MODEL BUILDING AND EVALUATION FUNCTIONS
# =============================================================================

def build_hadoop_container_models(containers_df: pd.DataFrame):
    """Build and evaluate models for Hadoop containers"""
    print("\n" + "="*70)
    print(" HADOOP CONTAINER MODEL CONSTRUCTION")
    print("="*70)
    
    if 'is_anomaly' not in containers_df.columns:
        print(" Column 'is_anomaly' missing")
        return None, None, None, None
    
    # Prepare features
    feature_cols = [
        'total_logs', 'duration_seconds', 'logs_per_second',
        'error_count', 'warning_count', 
        'machine_down_pattern_count', 'network_disconnect_pattern_count', 'disk_full_pattern_count',
        'error_ratio', 'warning_ratio',
        'unique_templates', 'template_diversity',
        'info_count', 'warn_count', 'error_log_count', 'fatal_count'
    ]
    
    # Keep only existing columns
    available_cols = [col for col in feature_cols if col in containers_df.columns]
    
    # CORRELATION ANALYSIS WITH 70% THRESHOLD
    print("\n🔗 CORRELATION ANALYSIS (threshold: 70%)")
    
    numeric_cols = containers_df[available_cols].select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        corr_matrix = containers_df[numeric_cols].corr().abs()
        
        # Identify pairs with correlation > 70%
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > 0.7:
                    high_corr_pairs.append((
                        corr_matrix.columns[i],
                        corr_matrix.columns[j],
                        corr_matrix.iloc[i, j]
                    ))
        
        if high_corr_pairs:
            print("   Pairs with correlation > 70%:")
            for feat1, feat2, corr_value in sorted(high_corr_pairs, key=lambda x: x[2], reverse=True):
                print(f"   • {feat1} ↔ {feat2}: {corr_value:.2%}")
        else:
            print("   No pairs with correlation > 70%")
        
        # Correlation matrix visualization
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, vmin=0, vmax=1)
        plt.title('Feature Correlation Matrix (absolute values)')
        corr_path = os.path.join(VIS_DIR, 'correlation_matrix_70_threshold.png')
        plt.savefig(corr_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"    Correlation matrix: {corr_path}")
    
    # Train/test split 70/30
    print("\n DATA SPLIT (70/30 as per instructions):")
    print("   • 70% for training (with balancing if needed)")
    print("   • 30% for test (without balancing)")
    
    # Split data with stratification
    X = containers_df[available_cols]
    y = containers_df['is_anomaly'].astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"\n📋 INITIAL DISTRIBUTION:")
    print(f"   • Train: {len(X_train)} containers "
          f"(Normal={sum(y_train == 0)}, Anomaly={sum(y_train == 1)})")
    print(f"   • Test:  {len(X_test)} containers "
          f"(Normal={sum(y_test == 0)}, Anomaly={sum(y_test == 1)})")
    
    # Balance only training set if needed
    print("\n⚖️  BALANCING TRAINING DATA (if needed):")
    
    train_data = pd.concat([X_train, y_train], axis=1)
    normal_train = train_data[train_data['is_anomaly'] == 0]
    anomaly_train = train_data[train_data['is_anomaly'] == 1]
    
    if len(normal_train) > len(anomaly_train):
        print(f"   • Anomalies minority in train, oversampling...")
        anomaly_oversampled = anomaly_train.sample(n=len(normal_train), replace=True, random_state=42)
        train_balanced = pd.concat([normal_train, anomaly_oversampled])
    elif len(anomaly_train) > len(normal_train):
        print(f"   • Normals minority in train, oversampling...")
        normal_oversampled = normal_train.sample(n=len(anomaly_train), replace=True, random_state=42)
        train_balanced = pd.concat([anomaly_train, normal_oversampled])
    else:
        print(f"   • Data already balanced in train")
        train_balanced = train_data
    
    # Shuffle balanced training set
    train_balanced = train_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    X_train_bal = train_balanced.drop('is_anomaly', axis=1)
    y_train_bal = train_balanced['is_anomaly']
    
    print(f"   • After balancing train: "
          f"Normal={sum(y_train_bal == 0)}, Anomaly={sum(y_train_bal == 1)}")
    print(f"   • Test unchanged: "
          f"Normal={sum(y_test == 0)}, Anomaly={sum(y_test == 1)}")
    
    # MODEL 1: LOGISTIC REGRESSION
    print("\n1. Training Logistic Regression...")
    lr_model = LogisticRegression(
        random_state=42,
        max_iter=1000,
        class_weight='balanced',
        C=0.5,
        solver='lbfgs'
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_bal)
    X_test_scaled = scaler.transform(X_test)
    
    lr_model.fit(X_train_scaled, y_train_bal)
    
    # MODEL 2: RANDOM FOREST
    print("\n2. Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced',
        max_depth=10,
        min_samples_split=5,
        n_jobs=-1
    )
    rf_model.fit(X_train_bal, y_train_bal)
    
    # =========================================================================
    # EVALUATION
    # =========================================================================
    print("\n" + "="*60)
    print(" MODEL EVALUATION")
    print("="*60)
    
    # Evaluate Logistic Regression
    lr_pred = lr_model.predict(X_test_scaled)
    lr_pred_proba = lr_model.predict_proba(X_test_scaled)[:, 1]
    
    lr_metrics = {
        'precision': precision_score(y_test, lr_pred, zero_division=0),
        'recall': recall_score(y_test, lr_pred, zero_division=0),
        'f1': f1_score(y_test, lr_pred, zero_division=0),
        'auc': roc_auc_score(y_test, lr_pred_proba),
        'accuracy': (lr_pred == y_test).mean(),
        'auc_pr': average_precision_score(y_test, lr_pred_proba)
    }
    
    # Evaluate Random Forest
    rf_pred = rf_model.predict(X_test)
    rf_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    
    rf_metrics = {
        'precision': precision_score(y_test, rf_pred, zero_division=0),
        'recall': recall_score(y_test, rf_pred, zero_division=0),
        'f1': f1_score(y_test, rf_pred, zero_division=0),
        'auc': roc_auc_score(y_test, rf_pred_proba),
        'accuracy': (rf_pred == y_test).mean(),
        'auc_pr': average_precision_score(y_test, rf_pred_proba)
    }
    
    # DISPLAY RESULTS
    print("\n🔍 DETAILED RESULTS:")
    
    for model_name, metrics, pred in [('LOGISTIC REGRESSION', lr_metrics, lr_pred),
                                     ('RANDOM FOREST', rf_metrics, rf_pred)]:
        print(f"\n {model_name}:")
        print(f"   • Precision:  {metrics['precision']:.4f}")
        print(f"   • Recall:     {metrics['recall']:.4f}")
        print(f"   • F1-Score:   {metrics['f1']:.4f}")
        print(f"   • AUC-ROC:    {metrics['auc']:.4f}")
        print(f"   • AUC-PR:     {metrics['auc_pr']:.4f}")
        print(f"   • Accuracy:   {metrics['accuracy']:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, pred)
        print(f"   • Confusion Matrix:")
        print(f"       True Normal:  {cm[0,0]}, False Anomaly: {cm[0,1]}")
        print(f"       False Normal: {cm[1,0]}, True Anomaly:  {cm[1,1]}")
    
    # Classification report
    print("\n CLASSIFICATION REPORT - RANDOM FOREST:")
    print(classification_report(y_test, rf_pred, target_names=['Normal', 'Anomaly']))
    
    # ROC visualization
    plot_hadoop_container_roc(y_test, lr_pred_proba, rf_pred_proba)
    
    # =========================================================================
    # PERMUTATION IMPORTANCE ANALYSIS 
    # =========================================================================
    print("\n" + "="*70)
    print("🧠 PERMUTATION IMPORTANCE ANALYSIS")
    print("="*70)
    
 
    
    # Compute permutation importance for Random Forest
    print("\n1. Random Forest Permutation Importance:")
    rf_perm_df, rf_perm_importance = compute_permutation_importance(
        rf_model, X_test, y_test, available_cols, n_repeats=5
    )
    
    if rf_perm_df is not None:
        # Save permutation importance results
        rf_perm_path = os.path.join(REPORTS_DIR, 'random_forest_permutation_importance.csv')
        rf_perm_df.to_csv(rf_perm_path, index=False)
        print(f"   ✓ Results saved: {rf_perm_path}")
        
        # Plot permutation importance
        plot_permutation_importance(rf_perm_df, "Random Forest")
        
        # Interpret results
        dataset_info = {
            'total_samples': len(containers_df),
            'feature_count': len(available_cols),
            'anomaly_ratio': sum(containers_df['is_anomaly']) / len(containers_df) if 'is_anomaly' in containers_df.columns else 0
        }
        interpret_permutation_results(rf_perm_df, rf_metrics, dataset_info, "Random Forest")
    
    # Compute permutation importance for Logistic Regression
    print("\n2. Logistic Regression Permutation Importance:")
    lr_perm_df, lr_perm_importance = compute_permutation_importance(
        lr_model, X_test_scaled, y_test, available_cols, n_repeats=5
    )
    
    if lr_perm_df is not None:
        # Save permutation importance results
        lr_perm_path = os.path.join(REPORTS_DIR, 'logistic_regression_permutation_importance.csv')
        lr_perm_df.to_csv(lr_perm_path, index=False)
        print(f"   ✓ Results saved: {lr_perm_path}")
        
        # Plot permutation importance
        plot_permutation_importance(lr_perm_df, "Logistic Regression")
        
        # Interpret results
        interpret_permutation_results(lr_perm_df, lr_metrics, dataset_info, "Logistic Regression")
    
    # Compare permutation importance between models
    if rf_perm_df is not None and lr_perm_df is not None:
        print("\n" + "="*60)
        print("🔄 COMPARISON OF PERMUTATION IMPORTANCE BETWEEN MODELS")
        print("="*60)
        
        # Get top 5 features from each model
        rf_top5 = set(rf_perm_df.head(5)['feature'].values)
        lr_top5 = set(lr_perm_df.head(5)['feature'].values)
        
        common_features = rf_top5.intersection(lr_top5)
        
        print(f"\n COMPARISON INSIGHTS:")
        print(f"  • Common important features: {len(common_features)}")
        if common_features:
            print(f"  • Features important for both models:")
            for feature in common_features:
                print(f"     - {feature}")
        
        rf_only = rf_top5 - lr_top5
        if rf_only:
            print(f"  • Features important only for Random Forest:")
            for feature in rf_only:
                print(f"     - {feature}")
        
        lr_only = lr_top5 - rf_top5
        if lr_only:
            print(f"  • Features important only for Logistic Regression:")
            for feature in lr_only:
                print(f"     - {feature}")
    
    # Analysis by anomaly type
    analyze_by_anomaly_type(containers_df, rf_model, X_test, y_test, X.columns)
    
    # Time-based cross-validation
    time_based_cross_validation(containers_df)
    
    # Save comprehensive results
    results_summary = {
        'logistic_regression': lr_metrics,
        'random_forest': rf_metrics,
        'dataset_info': {
            'total_samples': len(containers_df),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'features_used': available_cols,
            'anomaly_distribution': {
                'train_normal': int(sum(y_train == 0)),
                'train_anomaly': int(sum(y_train == 1)),
                'test_normal': int(sum(y_test == 0)),
                'test_anomaly': int(sum(y_test == 1))
            }
        },
        'best_model': 'Logistic Regression' if lr_metrics['f1'] > rf_metrics['f1'] else 'Random Forest',
        'best_f1_score': max(lr_metrics['f1'], rf_metrics['f1']),
        'interpretation_method': 'Permutation Importance Only ',
        'timestamp': datetime.now().isoformat()
    }
    
    results_path = os.path.join(REPORTS_DIR, 'model_results_summary.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results_summary, f, indent=2)
    print(f"\n📄 Comprehensive results saved: {results_path}")
    
    return lr_model, rf_model, lr_metrics, rf_metrics

def plot_hadoop_container_roc(y_test, lr_proba, rf_proba):
    """Visualize ROC curves for Hadoop containers"""
    plt.figure(figsize=(10, 8))
    
    # Logistic Regression ROC
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_proba)
    auc_lr = roc_auc_score(y_test, lr_proba)
    plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {auc_lr:.3f})', linewidth=2)
    
    # Random Forest ROC
    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)
    auc_rf = roc_auc_score(y_test, rf_proba)
    plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {auc_rf:.3f})', linewidth=2)
    
    # Reference line
    plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.5)')
    
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Hadoop Container Anomaly Detection')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    roc_path = os.path.join(VIS_DIR, 'hadoop_container_roc.png')
    plt.savefig(roc_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f" ROC curve saved: {roc_path}")

def analyze_by_anomaly_type(containers_df: pd.DataFrame, model, X_test, y_test, feature_names):
    """Analyze performance by anomaly type"""
    print("\n🔍 ANALYSIS BY ANOMALY TYPE:")
    
    if 'anomaly_type' not in containers_df.columns:
        print("    Column 'anomaly_type' missing")
        return
    
    # Get test indices
    test_indices = X_test.index
    
    # Filter test data
    test_containers = containers_df.loc[test_indices]
    
    # Group by anomaly type
    anomaly_types = test_containers['anomaly_type'].unique()
    
    results_by_type = {}
    
    for anomaly_type in anomaly_types:
        if anomaly_type == 'normal':
            continue
        
        # Indices for this anomaly type
        type_indices = test_containers[test_containers['anomaly_type'] == anomaly_type].index
        
        if len(type_indices) == 0:
            continue
        
        # Subset of data
        X_type = X_test.loc[type_indices]
        y_type = y_test.loc[type_indices]
        
        # Predictions
        y_pred_type = model.predict(X_type)
        
        # Metrics
        precision = precision_score(y_type, y_pred_type, zero_division=0)
        recall = recall_score(y_type, y_pred_type, zero_division=0)
        f1 = f1_score(y_type, y_pred_type, zero_division=0)
        
        results_by_type[anomaly_type] = {
            'count': len(type_indices),
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    # Display results
    print("  Performance by anomaly type:")
    for anomaly_type, results in results_by_type.items():
        print(f"  • {anomaly_type}:")
        print(f"      - Samples: {results['count']}")
        print(f"      - Precision: {results['precision']:.4f}")
        print(f"      - Recall:    {results['recall']:.4f}")
        print(f"      - F1-Score:  {results['f1']:.4f}")

def visualize_hadoop_dataset_stats(containers_df: pd.DataFrame):
    """Statistical visualizations of Hadoop dataset"""
    print("\n HADOOP DATASET STATISTICAL VISUALIZATIONS...")
    
    # 1. Application distribution
    plt.figure(figsize=(14, 10))
    
    plt.subplot(2, 2, 1)
    if 'app_type' in containers_df.columns:
        app_counts = containers_df['app_type'].value_counts()
        plt.pie(app_counts.values, labels=app_counts.index, autopct='%1.1f%%')
        plt.title('Distribution by Application Type')
    
    # 2. Anomaly distribution
    plt.subplot(2, 2, 2)
    if 'anomaly_type' in containers_df.columns:
        anomaly_counts = containers_df['anomaly_type'].value_counts()
        colors = ['green' if at == 'normal' else 'red' for at in anomaly_counts.index]
        plt.bar(anomaly_counts.index, anomaly_counts.values, color=colors)
        plt.title('Distribution by Anomaly Type')
        plt.xticks(rotation=45)
    
    # 3. Log volume per container
    plt.subplot(2, 2, 3)
    if 'total_logs' in containers_df.columns:
        plt.hist(containers_df['total_logs'].clip(upper=1000), bins=50, 
                alpha=0.7, color='skyblue', edgecolor='black')
        plt.xlabel('Logs per Container')
        plt.ylabel('Frequency')
        plt.title('Log Volume Distribution')
    
    # 4. Container durations
    plt.subplot(2, 2, 4)
    if 'duration_seconds' in containers_df.columns:
        plt.hist(containers_df['duration_seconds'].clip(upper=3600), bins=50,
                alpha=0.7, color='lightgreen', edgecolor='black')
        plt.xlabel('Duration (seconds)')
        plt.ylabel('Frequency')
        plt.title('Container Duration Distribution')
    
    plt.tight_layout()
    stats_path = os.path.join(VIS_DIR, 'hadoop_dataset_stats.png')
    plt.savefig(stats_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Statistical visualizations: {stats_path}")

# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    print("="*80)
    print(" STRUCTURED HADOOP LOG ANALYSIS - APPLICATION_* DATASET")
    print("="*80)
    print("="*80)
    
    # Determine data path
    base_path = "data/raw/hadoop"
    
    # Check if path exists
    if not os.path.exists(base_path):
        print(f" Path not found: {base_path}")
        print("\n Please verify:")
        print(f"  1. The '{base_path}' directory exists")
        
        alt_path = input("\nEnter path to your Hadoop data: ").strip()
        if os.path.exists(alt_path):
            base_path = alt_path
        else:
            print(" Invalid path. Stopping program.")
            return
    
    print(f" Using directory: {base_path}")
    
    # Load anomaly labels
    label_file_path = os.path.join(base_path, "abnormal_label")
    if not os.path.exists(label_file_path):
        # Check parent directory
        label_file_path = os.path.join(os.path.dirname(base_path), "abnormal_label")
    
    anomaly_labels = load_anomaly_labels(label_file_path)
    
    # Find application directories
    application_dirs = find_hadoop_application_dirs(base_path)
    
    if not application_dirs:
        print(" No application_* directories found.")
        return
    
    # Initialize Drain3
    miner = setup_drain3_for_hadoop_containers()
    if miner is None:
        print(" Cannot initialize Drain3")
        return
    
    # Process each application
    all_container_features = []
    
    print("\n" + "="*80)
    print(" PROCESSING HADOOP APPLICATIONS")
    print("="*80)
    
    for app_dir in application_dirs:
        app_name = os.path.basename(app_dir)
        
        # Check if this application is in our labels
        if app_name not in anomaly_labels:
            print(f"  Application {app_name} not found in labels, skipping")
            continue
        
        # Process application
        container_features = process_hadoop_application(app_dir, anomaly_labels, miner)
        
        if container_features:
            all_container_features.extend(container_features)
    
    if not all_container_features:
        print(" No data extracted.")
        return
    
    # Convert to DataFrame
    containers_df = pd.DataFrame(all_container_features)
    
    # Save data
    output_path = os.path.join(RESULTS_DIR, "hadoop_containers_processed.csv")
    containers_df.to_csv(output_path, index=False)
    print(f"\n Data saved: {output_path}")
    
    # Statistics
    print("\n DATASET STATISTICS:")
    print(f"• Total containers: {len(containers_df)}")
    
    if 'app_type' in containers_df.columns:
        print(f"• Distribution by application type:")
        for app_type, count in containers_df['app_type'].value_counts().items():
            print(f"  - {app_type}: {count}")
    
    if 'anomaly_type' in containers_df.columns:
        print(f"• Distribution by anomaly type:")
        for anomaly_type, count in containers_df['anomaly_type'].value_counts().items():
            is_anomaly = anomaly_type in ANOMALY_TYPES
            anomaly_mark = "🔴" if is_anomaly else "🟢"
            print(f"  {anomaly_mark} {anomaly_type}: {count}")
    
    if 'is_anomaly' in containers_df.columns:
        normal_count = sum(containers_df['is_anomaly'] == False)
        anomaly_count = sum(containers_df['is_anomaly'] == True)
        print(f"• Normal containers: {normal_count}")
        print(f"• Anomaly containers: {anomaly_count}")
        if anomaly_count > 0:
            print(f"• Ratio: {normal_count/anomaly_count:.1f}:1")
        else:
            print("• Ratio: N/A")
    
    # Visualizations
    visualize_hadoop_dataset_stats(containers_df)
    
    # Build and evaluate models with requested modifications
    lr_model, rf_model, lr_metrics, rf_metrics = build_hadoop_container_models(containers_df)
    
    if lr_model is not None and rf_model is not None:
        print("\n" + "="*80)
        print(" HADOOP ANALYSIS COMPLETED SUCCESSFULLY")
        print("="*80)
        
        # Summary
        print("\n PERFORMANCE SUMMARY:")
        best_model = 'Logistic Regression' if lr_metrics['f1'] > rf_metrics['f1'] else 'Random Forest'
        best_f1 = max(lr_metrics['f1'], rf_metrics['f1'])
        best_auc = max(lr_metrics['auc'], rf_metrics['auc'])
        
        print(f"• Best model (F1-Score): {best_model}")
        print(f"• Best F1-Score: {best_f1:.4f}")
        print(f"• Best AUC-ROC: {best_auc:.4f}")
        
        # Final interpretation
        print("\n💡 FINAL INTERPRETATION (using permutation importance):")
        if best_f1 > 0.8:
            print("   Excellent detection capability")
        elif best_f1 > 0.6:
            print("    Good detection capability")
        else:
            print("   Needs improvement")
        
        print(f"\n Complete results in: {RESULTS_DIR}")
        print(f"  Visualizations in: {VIS_DIR}")
        print(f" Processed data: {output_path}")

if __name__ == "__main__":
    main()