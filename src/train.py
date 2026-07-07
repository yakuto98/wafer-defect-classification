import torch
import torch.nn as nn
import numpy as np
import time
import os


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item()

            preds = (torch.sigmoid(out) > 0.5).float()
            all_preds.append(preds.cpu())
            all_labels.append(y.cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    # Exact match accuracy (tất cả 8 labels đúng hết mới tính 1 điểm)
    exact_match = (all_preds == all_labels).all(dim=1).float().mean().item()

    # Per-label F1
    tp = (all_preds * all_labels).sum(dim=0)
    fp = (all_preds * (1 - all_labels)).sum(dim=0)
    fn = ((1 - all_preds) * all_labels).sum(dim=0)
    f1 = (2 * tp / (2 * tp + fp + fn + 1e-8)).mean().item()

    return total_loss / len(loader), exact_match, f1


def train(model, train_loader, val_loader, device,
          epochs=30, lr=1e-3, patience=5):

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )

    best_val_f1 = 0
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_f1': [], 'val_acc': []}

    os.makedirs('models', exist_ok=True)

    print(f"{'Epoch':<6} {'Train Loss':<12} {'Val Loss':<12} "
          f"{'Val F1':<10} {'Exact Match':<12} {'Time'}")
    print("-" * 65)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, exact_match, val_f1 = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_f1)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_f1'].append(val_f1)
        history['val_acc'].append(exact_match)

        elapsed = time.time() - t0
        print(f"{epoch:<6} {train_loss:<12.4f} {val_loss:<12.4f} "
              f"{val_f1:<10.4f} {exact_match:<12.4f} {elapsed:.1f}s")

        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), 'models/best_model.pth')
            print(f"  ✅ Saved best model (F1={best_val_f1:.4f})")

        # Early stopping
        if val_f1 <= best_val_f1 - 0.001:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break
        else:
            patience_counter = 0

    return history