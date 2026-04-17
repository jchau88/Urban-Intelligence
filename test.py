import os
import torch
import numpy as np
from torch.utils.data import DataLoader

from model import TaxiDriverClassifier
from extract_feature import load_data
from train import TaxiDriverDataset, evaluate, MODEL_SAVE_PATH, INPUT_DIM, OUTPUT_DIM

import torch.nn as nn


def test_model(test_dir):
    """
    Load the saved model, evaluate on test data, and print accuracy.
    """
    # Device 
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load test data 
    test_file_pattern = os.path.join(test_dir, "*.csv")
    X_test, y_test = load_data(test_file_pattern)

    if X_test.size == 0:
        print("Accuracy=0.0000")
        return

    # Build dataset & loader
    test_dataset = TaxiDriverDataset(X_test, y_test, device)
    test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # Load model
    model = TaxiDriverClassifier(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        cnn_channels=64,
        lstm_hidden=128,
        lstm_layers=2,
        dropout=0.3,
    ).to(device)

    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    model.eval()

    # Evaluate 
    criterion = nn.CrossEntropyLoss()
    test_loss, test_accu = evaluate(model, criterion, test_loader, device)

    print(f"Accuracy={test_accu:.4f}")
