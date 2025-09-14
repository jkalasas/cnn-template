import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size()[0]
    index = torch.randperm(batch_size)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion: nn.Module, pred: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor, lam: float):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def train_model(
    *,
    device: torch.device,
    model,
    num_epochs: int,
    classes,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    save_path: str,
    grad_clip: float = 2.0,
    use_mixup: bool = True,
    mixup_alpha: float = 0.4,
    early_stopping_patience: int = 8,
):
    best_val_acc = 0.0

    dirname = os.path.dirname(save_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    for epoch in range(num_epochs):
        start_time = time.time()
        
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            if use_mixup:
                inputs, targets_a, targets_b, lam = mixup_data(inputs, labels, mixup_alpha)
                outputs = model(inputs)
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
                _, predicted = torch.max(outputs.data, 1)
                correct_train += (lam * (predicted == targets_a).sum().item() + (1 - lam) * (predicted == targets_b).sum().item())
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, predicted = torch.max(outputs.data, 1)
                correct_train += (predicted == labels).sum().item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            
            running_loss += loss.item()
            total_train += labels.size(0)
            
            if (i + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], '
                    f'Loss: {loss.item():.4f}')
        
        train_acc = 100 * correct_train / total_train
        avg_loss = running_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        correct_val = 0
        total_val = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
        
        val_acc = 100 * correct_val / total_val
        avg_val_loss = val_loss / len(val_loader)
        
        # Update learning rate
        scheduler.step()
        
        # Save best model
        improved = False
        if val_acc > best_val_acc * 1.001:  # small threshold to avoid noise
            best_val_acc = val_acc
            improved = True
        if avg_val_loss < best_val_loss - 1e-4:
            best_val_loss = avg_val_loss
            improved = True
        if improved:
            epochs_no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'best_val_loss': best_val_loss,
                'num_classes': len(classes),
                'class_names': classes,
                'mixup': use_mixup,
                'label_smoothing': 0.05
            }, save_path)
            print(f'Checkpoint saved (Val Acc: {val_acc:.2f}%, Val Loss: {avg_val_loss:.4f})')
        else:
            epochs_no_improve += 1
            print(f'No improvement for {epochs_no_improve} epoch(s).')

        if epochs_no_improve >= early_stopping_patience:
            print('Early stopping triggered.')
            break
        
        epoch_time = time.time() - start_time
        print(f'Epoch [{epoch+1}/{num_epochs}] - Time: {epoch_time:.2f}s')
        print(f'Train Loss: {avg_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print(f'Best Val Acc: {best_val_acc:.2f}%')
        print('-' * 60)
    
    print('Training completed!')
    print(f'Best validation accuracy: {best_val_acc:.2f}%')
    print(f'Model saved as: {save_path}')
