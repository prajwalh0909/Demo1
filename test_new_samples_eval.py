#!/usr/bin/env python3
# test_new_samples_eval.py
# Prediction + in-code evaluation script for Perio_ECGNet weights.
# Edit the three path variables below to point to your files.
#
# Behavior:
# - Loads weights-only .h5 by rebuilding the model (attempts to load full model first if present)
# - Prepares inputs (image and tabular) as model expects
# - Runs predictions and prints results directly to stdout (no external CSV required)
# - If a ground-truth label column is found in the CSV, computes accuracy, classification report,
#   confusion matrix, mean squared error, and additional metrics. Otherwise evaluation is skipped.
# - Prints a short project-aligned note at the end.
#
# NOTE: Run this script in an environment with TensorFlow and scikit-learn installed.
#       Example: pip install tensorflow==2.20.0 scikit-learn pandas numpy

MODEL_WEIGHTS_PATH = r"perio_ecgnet_hybrid.h5"   # path to your weights-only .h5 (or full model file)
CSV_PATH = r"test_patients.csv"                  # path to CSV with samples (one row per sample)
OUTPUT_CSV = None                                # if None, do not save CSV; results printed in console
LABEL_COLUMN_CANDIDATES = ['label','target','y','class','ground_truth','true_label','diagnosis','outcome']

import os, sys, numpy as np, pandas as pd
from tensorflow import keras

# Optional imports for evaluation
_has_sklearn = True
try:
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error, roc_auc_score
except Exception:
    _has_sklearn = False

def to_image_from_1d(sig, target_size=(128,128)):
    sig = np.asarray(sig, dtype=np.float32)
    if sig.size == 0:
        raise ValueError("Empty signal")
    sig = sig - np.mean(sig)
    std = np.std(sig)
    if std > 0:
        sig = sig / std
    width = target_size[1]
    x = np.linspace(0,1,sig.size)
    x_new = np.linspace(0,1,width)
    sig_resized = np.interp(x_new, x, sig)
    height = target_size[0]
    img = np.tile(sig_resized, (height,1))
    return img.reshape(height, width, 1)

def detect_csv_type(df, min_time_series_cols=64):
    if df.shape[1] >= min_time_series_cols:
        return "time_series_matrix"
    series_keywords = ['ecg','signal','sample','lead','wave']
    cols = [c.lower() for c in df.columns]
    for kw in series_keywords:
        for c in cols:
            if kw in c:
                return "time_series_matrix"
    return "feature_vector"

# Try to load model (full model preferred). If weights-only file, expect user to supply build_perio_ecgnet in this script or in a module.
def load_model_or_weights(weights_path, tab_dim=None, num_classes=2):
    # try load full model first
    try:
        model = keras.models.load_model(weights_path)
        print("Loaded full model from file.")
        return model, 'full_model'
    except Exception as e:
        print("Could not load full model from file (likely weights-only). Will attempt to rebuild architecture and load weights. Error:", e)
    # Rebuild architecture here (must match training architecture)
    # Minimal reproduction based on notebook: Vit encoder + CNN backbone + tabular fusion
    from tensorflow.keras import layers
    def build_vit_encoder(image_size=(128,128,1), patch_size=16, embed_dim=64, num_heads=4, mlp_dim=128, num_transformer_layers=3):
        input_img = keras.Input(shape=image_size, name='ecg_image')
        patches = layers.Conv2D(filters=embed_dim, kernel_size=patch_size, strides=patch_size, padding='valid')(input_img)
        num_patches = (image_size[0] // patch_size) * (image_size[1] // patch_size)
        x = layers.Reshape((num_patches, embed_dim))(patches)
        pos_emb = layers.Embedding(input_dim=num_patches, output_dim=embed_dim)
        positions = keras.backend.arange(0, num_patches)
        x = x + pos_emb(positions)
        for _ in range(num_transformer_layers):
            x1 = layers.LayerNormalization(epsilon=1e-6)(x)
            attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim//num_heads)(x1,x1)
            x = layers.Add()([x, attn_out])
            x2 = layers.LayerNormalization(epsilon=1e-6)(x)
            mlp = layers.Dense(mlp_dim, activation='relu')(x2)
            mlp = layers.Dense(embed_dim)(mlp)
            x = layers.Add()([x, mlp])
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(embed_dim, activation='relu')(x)
        return keras.Model(inputs=input_img, outputs=x, name='vit_encoder')

    def build_cnn_backbone(image_size=(128,128,1), cnn_feat_dim=64):
        inp = keras.Input(shape=image_size, name='ecg_cnn')
        x = layers.Conv2D(32, 3, padding='same', activation='relu')(inp)
        x = layers.MaxPool2D(2)(x)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.MaxPool2D(2)(x)
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(cnn_feat_dim, activation='relu')(x)
        return keras.Model(inputs=inp, outputs=x, name='cnn_backbone')

    def build_perio_ecgnet(tab_dim, num_classes=2):
        image_size = (128,128,1)
        vit_enc = build_vit_encoder(image_size=image_size)
        cnn_enc = build_cnn_backbone(image_size=image_size)
        img_input = keras.Input(shape=image_size, name='ecg_image_input')
        vit_feat = vit_enc(img_input)
        cnn_feat = cnn_enc(img_input)
        img_feat = layers.Concatenate()([vit_feat, cnn_feat])
        img_proj = layers.Dense(128, activation='relu')(img_feat)
        tab_input = keras.Input(shape=(tab_dim,), name='tab_input')
        t = layers.Dense(64, activation='relu')(tab_input)
        t = layers.Dense(64, activation='relu')(t)
        tab_proj = layers.Dense(64, activation='relu')(t)
        fusion = layers.Concatenate()([img_proj, tab_proj])
        x = layers.Dense(128, activation='relu')(fusion)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(64, activation='relu')(x)
        out = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
        model = keras.Model(inputs=[img_input, tab_input], outputs=out, name='Perio_ECGNet')
        return model

    if tab_dim is None:
        raise ValueError("tab_dim required to rebuild model when weights-only file is provided. Supply tab_dim as number of numeric features.")

    model = build_perio_ecgnet(tab_dim=tab_dim, num_classes=num_classes)
    # load weights (expect that weights_path is weights-only)
    model.load_weights(weights_path)
    return model, 'weights_loaded'

def find_label_column(df):
    for cand in LABEL_COLUMN_CANDIDATES:
        if cand in df.columns:
            return cand
    # try case-insensitive match
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in LABEL_COLUMN_CANDIDATES:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None

def main():
    print("Loading CSV:", CSV_PATH)
    df = pd.read_csv(CSV_PATH)
    print("CSV shape:", df.shape)
    # prepare tabular features
    numeric_df = df.select_dtypes(include=[np.number])
    tab_dim = numeric_df.shape[1]
    print("Numeric/tabular feature count:", tab_dim)
    # load model (either full or rebuild+load_weights)
    model, mode = load_model_or_weights(MODEL_WEIGHTS_PATH, tab_dim=tab_dim, num_classes=2)
    print("Model loaded mode:", mode)
    try:
        model.summary()
    except Exception as e:
        print("Model summary failed:", e)
    # Prepare inputs (images from numeric features as synthetic ECG image)
    imgs = []
    for _, row in numeric_df.iterrows():
        img = to_image_from_1d(row.values, target_size=(128,128))
        imgs.append(img)
    X_img = np.stack(imgs, axis=0)  # (N,128,128,1)
    X_tab = numeric_df.values.astype(np.float32)
    print("Prepared X_img shape:", X_img.shape, "X_tab shape:", X_tab.shape)
    # Run predictions
    print("Running predictions...")
    # model may accept dict or list; use dict with input names preferred
    try:
        y_prob = model.predict({'ecg_image_input': X_img, 'tab_input': X_tab}, batch_size=8)
    except Exception as e:
        print("Predict with dict failed, trying list ordering. Error:", e)
        y_prob = model.predict([X_img, X_tab], batch_size=8)
    print("Predictions shape (probabilities):", y_prob.shape)
    # Convert probabilities to class labels
    y_pred = np.argmax(y_prob, axis=1) if y_prob.ndim>1 else (y_prob>0.5).astype(int)
    # Print results inline (first 10)
    results_df = df.copy().reset_index(drop=True)
    # add prob columns
    if y_prob.ndim == 2 and y_prob.shape[1] >= 2:
        for i in range(y_prob.shape[1]):
            results_df[f'prob_class{i}'] = y_prob[:, i]
    else:
        results_df['prob'] = y_prob.flatten()
    results_df['predicted_class'] = y_pred
    print("\\n=== Sample predictions (first 10 rows) ===")
    print(results_df.head(10).to_string(index=False))
    # If label column present, compute evaluation metrics
    label_col = find_label_column(df)
    if label_col is None:
        print("\\nNo ground-truth label column found. Skipping evaluation metrics.")
    else:
        print("\\nFound label column:", label_col)
        y_true = df[label_col].values
        # Ensure labels are numeric classes (if strings, map to ints)
        if y_true.dtype.kind not in 'iu':
            unique_vals = list(pd.unique(y_true))
            mapping = {v:i for i,v in enumerate(unique_vals)}
            y_true = np.array([mapping[v] for v in y_true])
            print("Mapped label strings to integers:", mapping)
        # compute metrics if sklearn available
        if not _has_sklearn:
            print("scikit-learn not available. Please pip install scikit-learn to compute metrics.")
        else:
            acc = accuracy_score(y_true, y_pred)
            print(f"Accuracy: {acc:.4f}")
            print("\\nClassification report:")
            print(classification_report(y_true, y_pred))
            print("\\nConfusion matrix:")
            print(confusion_matrix(y_true, y_pred))
            try:
                mse = mean_squared_error(y_true, y_pred)
                print(f"Mean squared error: {mse:.6f}")
            except Exception as e:
                print("Could not compute MSE:", e)
            # If binary and probabilities present compute ROC AUC
            try:
                if y_prob.ndim==2 and y_prob.shape[1]==2:
                    roc = roc_auc_score(y_true, y_prob[:,1])
                    print(f"ROC AUC (class1): {roc:.4f}")
            except Exception as e:
                print("ROC AUC computation failed:", e)
    # Optionally save results to CSV
    if OUTPUT_CSV:
        results_df.to_csv(OUTPUT_CSV, index=False)
        print("Saved predictions to:", OUTPUT_CSV)
    # Print project-aligned note
    print("\\n--- Project note ---")
    print("To provide a reliable AI-based decision support tool for early diagnosis, prevention, and")
    print("personalized treatment recommendations, ensure the model is evaluated on real ECG-derived")
    print("images + tabular clinical features as in training. The synthetic-image-from-tabular approach")
    print("used here is a convenience for running inference when original ECG input is unavailable;")
    print("for production/clinical use, provide true ECG preprocessing and external validation.")
    print("--- End of script ---")

if __name__ == '__main__':
    main()
