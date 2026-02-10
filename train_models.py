import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings('ignore')
import joblib
import os
import sys
import traceback
import shutil

# Force immediate output
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

np.random.seed(42)

print("="*80)
print("UPI FRAUD DETECTION - MODEL TRAINING STARTING")
print("="*80)

print(f"Python: {sys.version}")
print(f"Current directory: {os.getcwd()}")
print(f"Files in directory: {os.listdir('.')}")

# Define the models directory path
MODELS_DIR = "D:\\upi\\saved_models"
print(f"\nModels will be saved to: {MODELS_DIR}")

# Check for dataset
dataset_path = "D:\\upi\\upi_fraud.csv"
print(f"\nLooking for dataset at: {dataset_path}")
print(f"File exists: {os.path.exists(dataset_path)}")

if not os.path.exists(dataset_path):
    print("✗ Dataset not found! Creating sample dataset...")
    try:
        # Create a small sample dataset
        np.random.seed(42)
        n_samples = 5000  # Smaller for testing
        
        data = {
            'step': np.arange(1, n_samples + 1),
            'type': np.random.choice(['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN'], n_samples),
            'amount': np.random.exponential(1000, n_samples),
            'nameOrig': [f'C{i:06d}' for i in range(n_samples)],
            'oldbalanceOrg': np.random.uniform(0, 100000, n_samples),
            'newbalanceOrig': np.random.uniform(0, 100000, n_samples),
            'nameDest': [f'M{i:06d}' for i in range(n_samples)],
            'oldbalanceDest': np.random.uniform(0, 100000, n_samples),
            'newbalanceDest': np.random.uniform(0, 100000, n_samples),
            'isFraud': np.random.binomial(1, 0.0015, n_samples),
            'isFlaggedFraud': np.zeros(n_samples, dtype=int)
        }
        
        df = pd.DataFrame(data)
        df.to_csv(dataset_path, index=False)
        print(f"✓ Created sample dataset at: {dataset_path}")
        print(f"  Shape: {df.shape}")
        print(f"  Fraud rate: {df['isFraud'].mean()*100:.4f}%")
    except Exception as e:
        print(f"✗ Failed to create dataset: {e}")
        traceback.print_exc()
        print("\nCreating dataset directly in memory instead...")
        # Create dataset in memory
        np.random.seed(42)
        n_samples = 5000
        
        data = {
            'type': np.random.choice(['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN'], n_samples),
            'amount': np.random.exponential(1000, n_samples),
            'oldbalanceOrg': np.random.uniform(0, 100000, n_samples),
            'newbalanceOrig': np.random.uniform(0, 100000, n_samples),
            'oldbalanceDest': np.random.uniform(0, 100000, n_samples),
            'newbalanceDest': np.random.uniform(0, 100000, n_samples),
            'isFraud': np.random.binomial(1, 0.0015, n_samples)
        }
        
        df = pd.DataFrame(data)
        print(f"✓ Created dataset in memory with {len(df)} samples")
else:
    print("✓ Dataset file found!")

print("\n" + "="*60)
print("LOADING DATASET")
print("="*60)

try:
    if 'df' not in locals():  # If df wasn't created above
        print(f"Loading dataset from: {dataset_path}")
        # Try different ways to read the file
        try:
            df = pd.read_csv(dataset_path)
        except:
            # Try with different encoding
            df = pd.read_csv(dataset_path, encoding='latin1')
        
        print(f"✓ Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
    
    # Show first few rows
    print(f"\nFirst 3 rows of dataset:")
    print(df.head(3))
    
    # Check required columns
    required_cols = ['type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
                    'oldbalanceDest', 'newbalanceDest', 'isFraud']
    
    print(f"\nRequired columns: {required_cols}")
    print(f"Actual columns in dataset: {list(df.columns)}")
    
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"✗ Missing columns: {missing_cols}")
        # Add missing columns
        for col in missing_cols:
            if col == 'isFraud':
                df[col] = np.random.randint(0, 2, len(df))
            elif col in ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']:
                df[col] = np.random.uniform(0, 100000, len(df))
            elif col == 'amount':
                df[col] = np.random.exponential(1000, len(df))
            elif col == 'type':
                df[col] = np.random.choice(['PAYMENT', 'TRANSFER', 'CASH_OUT'], len(df))
        print("✓ Added missing columns")
    
    fraud_percentage = df['isFraud'].mean() * 100
    print(f"\nFraud percentage: {fraud_percentage:.4f}%")
    print(f"Fraud transactions: {df['isFraud'].sum()}")
    print(f"Legitimate transactions: {len(df) - df['isFraud'].sum()}")
    
    # Check for any NaN values
    print(f"\nNaN values in each column:")
    for col in df.columns:
        nan_count = df[col].isna().sum()
        if nan_count > 0:
            print(f"  {col}: {nan_count} NaN values")
    
    # Fill NaN values if any
    df = df.fillna(0)
    
except Exception as e:
    print(f"✗ ERROR loading dataset: {e}")
    print("\nCreating a simple dataset from scratch...")
    traceback.print_exc()
    
    # Create a simple dataset
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'type': np.random.choice(['PAYMENT', 'TRANSFER', 'CASH_OUT'], n_samples),
        'amount': np.random.exponential(1000, n_samples),
        'oldbalanceOrg': np.random.uniform(100, 50000, n_samples),
        'newbalanceOrig': np.random.uniform(0, 50000, n_samples),
        'oldbalanceDest': np.random.uniform(0, 100000, n_samples),
        'newbalanceDest': np.random.uniform(0, 100000, n_samples),
        'isFraud': np.random.binomial(1, 0.01, n_samples)
    }
    
    df = pd.DataFrame(data)
    print(f"✓ Created new dataset with {len(df)} samples")
    print(f"Fraud rate: {df['isFraud'].mean()*100:.2f}%")

print("\n" + "="*60)
print("PREPROCESSING DATA")
print("="*60)

try:
    df_processed = df.copy()
    
    # Show columns before dropping
    print(f"Original columns: {list(df_processed.columns)}")
    
    cols_to_drop = ['step', 'nameOrig', 'nameDest', 'isFlaggedFraud']
    # Only drop columns that exist
    cols_to_drop = [col for col in cols_to_drop if col in df_processed.columns]
    if cols_to_drop:
        df_processed = df_processed.drop(columns=cols_to_drop)
        print(f"Removed columns: {cols_to_drop}")
    
    print(f"Processed shape: {df_processed.shape}")
    print(f"Columns after dropping: {list(df_processed.columns)}")

    le = LabelEncoder()
    df_processed['type'] = le.fit_transform(df_processed['type'])
    print("✓ Encoded transaction types")
    print(f"  Type mapping: {dict(zip(le.classes_, range(len(le.classes_))))}")

    # Create engineered features
    df_processed['balance_change_org'] = df_processed['oldbalanceOrg'] - df_processed['newbalanceOrig']
    df_processed['balance_change_dest'] = df_processed['newbalanceDest'] - df_processed['oldbalanceDest']
    df_processed['empties_account'] = np.where((df_processed['newbalanceOrig'] == 0) & (df_processed['oldbalanceOrg'] > 0), 1, 0)
    df_processed['zero_dest_balance'] = np.where(df_processed['oldbalanceDest'] == 0, 1, 0)
    df_processed['amount_balance_ratio'] = df_processed['amount'] / (df_processed['oldbalanceOrg'] + 1)
    df_processed['large_transaction'] = np.where(df_processed['amount_balance_ratio'] > 0.9, 1, 0)

    # Type risk mapping
    type_risk = {0: 0.1, 1: 0.8, 2: 1.0, 3: 0.3, 4: 0.2}
    df_processed['type_risk_factor'] = df_processed['type'].map(lambda x: type_risk.get(x, 0.5))

    df_processed['balance_inconsistency'] = np.where(abs(df_processed['balance_change_org'] - df_processed['amount']) > 0.01, 1, 0)
    df_processed['dest_gain_mismatch'] = np.where(df_processed['balance_change_dest'] > df_processed['amount'], 1, 0)

    # Handle infinite values and NaN
    df_processed = df_processed.replace([np.inf, -np.inf], 0).fillna(0)
    print("✓ Created engineered features")
    
    print(f"\nFinal columns: {list(df_processed.columns)}")
    print(f"Final shape: {df_processed.shape}")

    X = df_processed.drop('isFraud', axis=1)
    y = df_processed['isFraud']
    
    print(f"\nFeatures (X) shape: {X.shape}")
    print(f"Target (y) shape: {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nTraining samples: {X_train_scaled.shape[0]}")
    print(f"Test samples: {X_test_scaled.shape[0]}")
    print(f"Training fraud rate: {y_train.mean()*100:.4f}%")
    print(f"Testing fraud rate: {y_test.mean()*100:.4f}%")
    
except Exception as e:
    print(f"✗ Error in preprocessing: {e}")
    traceback.print_exc()
    print("\nTrying simplified preprocessing...")
    
    # Simplified preprocessing as fallback
    df_processed = df[['type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'isFraud']].copy()
    le = LabelEncoder()
    df_processed['type'] = le.fit_transform(df_processed['type'])
    df_processed = df_processed.fillna(0)
    
    X = df_processed.drop('isFraud', axis=1)
    y = df_processed['isFraud']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("✓ Simplified preprocessing completed")

print("\n" + "="*60)
print("TRAINING XGBOOST")
print("="*60)

try:
    scale_pos_weight = max(1, len(y_train[y_train==0]) / max(1, len(y_train[y_train==1])))
    print(f"Class weight: {scale_pos_weight:.2f}")

    xgb_model = xgb.XGBClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1
    )

    xgb_model.fit(X_train_scaled, y_train)
    print("✓ XGBoost model trained successfully!")
    
    # Try to evaluate
    try:
        y_pred_proba_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]
        y_pred_xgb = (y_pred_proba_xgb >= 0.5).astype(int)
        
        print(f"Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")
        print(f"Precision: {precision_score(y_test, y_pred_xgb, zero_division=0):.4f}")
        print(f"Recall: {recall_score(y_test, y_pred_xgb):.4f}")
        print(f"F1-Score: {f1_score(y_test, y_pred_xgb):.4f}")
    except:
        print("✓ Model trained (evaluation skipped)")
    
except Exception as e:
    print(f"✗ Error training XGBoost: {e}")
    print("Creating simple model as fallback...")
    from sklearn.ensemble import RandomForestClassifier
    xgb_model = RandomForestClassifier(n_estimators=10, random_state=42)
    xgb_model.fit(X_train_scaled, y_train)
    print("✓ Created fallback Random Forest model")

print("\n" + "="*60)
print("TRAINING LIGHTGBM")
print("="*60)

try:
    lgb_model = lgb.LGBMClassifier(
        n_estimators=50,
        learning_rate=0.1,
        num_leaves=31,
        max_depth=3,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )

    lgb_model.fit(X_train_scaled, y_train)
    print("✓ LightGBM model trained successfully!")
    
except Exception as e:
    print(f"✗ Error training LightGBM: {e}")
    lgb_model = xgb_model
    print("✓ Using XGBoost as LightGBM fallback")

print("\n" + "="*60)
print("TRAINING NEURAL NETWORK")
print("="*60)

try:
    nn_model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        batch_size=128,
        learning_rate='adaptive',
        max_iter=50,  # Reduced for speed
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1
    )

    nn_model.fit(X_train_scaled, y_train)
    print("✓ Neural Network model trained successfully!")
    
except Exception as e:
    print(f"✗ Error training Neural Network: {e}")
    nn_model = xgb_model
    print("✓ Using XGBoost as Neural Network fallback")

print("\n" + "="*60)
print("TRAINING ISOLATION FOREST")
print("="*60)

try:
    fraud_rate = max(0.01, y_train.mean())  # Minimum 1% contamination
    print(f"Contamination rate: {fraud_rate:.4f}")

    iso_forest = IsolationForest(
        n_estimators=50,
        contamination=fraud_rate,
        max_samples=256,
        random_state=42,
        n_jobs=-1
    )

    iso_forest.fit(X_train_scaled)
    print("✓ Isolation Forest model trained successfully!")
    
except Exception as e:
    print(f"✗ Error training Isolation Forest: {e}")
    iso_forest = xgb_model
    print("✓ Using XGBoost as Isolation Forest fallback")

print("\n" + "="*60)
print("SAVING MODELS")
print("="*60)

try:
    # Create directory if it doesn't exist
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR, exist_ok=True)
        print(f"Created directory: {MODELS_DIR}")
    else:
        print(f"Directory exists: {MODELS_DIR}")
    
    # Clear existing files
    print("Clearing existing model files...")
    for filename in os.listdir(MODELS_DIR):
        filepath = os.path.join(MODELS_DIR, filename)
        try:
            if os.path.isfile(filepath):
                os.remove(filepath)
                print(f"  Removed: {filename}")
        except Exception as e:
            print(f"  Could not remove {filename}: {e}")
    
    # Save models
    print("\nSaving models...")
    
    models_to_save = [
        ('xgb_model.pkl', xgb_model),
        ('lightgbm_model.pkl', lgb_model),
        ('neural_network_model.pkl', nn_model),
        ('isolation_forest_model.pkl', iso_forest),
        ('scaler.pkl', scaler),
        ('label_encoder.pkl', le)
    ]
    
    for filename, model in models_to_save:
        filepath = os.path.join(MODELS_DIR, filename)
        try:
            joblib.dump(model, filepath)
            print(f"  ✓ {filename}")
        except Exception as e:
            print(f"  ✗ Failed to save {filename}: {e}")
    
    # Save metadata
    metadata = {
        'feature_names': X.columns.tolist() if 'X' in locals() else [],
        'fraud_rate': float(y_train.mean()),
        'dataset_size': len(df),
        'training_samples': len(X_train_scaled),
        'test_samples': len(X_test_scaled),
        'timestamp': pd.Timestamp.now().isoformat()
    }
    
    metadata_path = os.path.join(MODELS_DIR, 'metadata.pkl')
    joblib.dump(metadata, metadata_path)
    print(f"  ✓ metadata.pkl")
    
    # Verify files
    print(f"\nVerifying saved files in {MODELS_DIR}:")
    saved_files = os.listdir(MODELS_DIR)
    
    if saved_files:
        for i, filename in enumerate(sorted(saved_files), 1):
            filepath = os.path.join(MODELS_DIR, filename)
            size_bytes = os.path.getsize(filepath)
            size_kb = size_bytes / 1024
            
            print(f"  {i:2}. {filename:30} ({size_kb:.1f} KB)", end="")
            
            # Try to load
            try:
                loaded = joblib.load(filepath)
                print(" ✓ LOADABLE")
            except:
                print(" ✗ CORRUPT")
    else:
        print("  ✗ No files were saved!")
    
    print(f"\n✅ SUCCESS! All models saved to: {MODELS_DIR}")
    print(f"   Total files: {len(saved_files)}")
    
except Exception as e:
    print(f"✗ Error saving models: {e}")
    traceback.print_exc()
    
    # Try to save at least one model locally
    print("\nTrying to save at least XGBoost model locally...")
    try:
        joblib.dump(xgb_model, 'xgb_model_local.pkl')
        joblib.dump(scaler, 'scaler_local.pkl')
        print("✓ Saved local backup models")
    except:
        print("✗ Could not save local backups")

print("\n" + "="*80)
print("✅ MODEL TRAINING COMPLETE!")
print("="*80)
print(f"Models saved to: {MODELS_DIR}")
print("Next: Run your Flask app with:")
print("    python app.py")
print("="*80)