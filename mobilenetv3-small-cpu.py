import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models

from dataset import prepare_dataset
from training import train_model

DATASET_PATH = './dataset/ModelTraining-master/faceshape7_augmented'
BATCH_SIZE = 8
VAL_RATIO = 0.2

# Training parameters
SEED = 42
EPOCHS = 50
BEST_VAL_ACC = 0.0
LEARNING_RATE = 0.000015
WEIGHT_DECAY = 3e-4
LABEL_SMOOTHING = 0.05
GRAD_CLIP = 2.0
USE_MIXUP = True
MIXUP_ALPHA = 0.4
USE_RANDAUGMENT = True
EARLY_STOPPING_PATIENCE = 8
SAVE_PATH = './output/mobilenetv3_small_best_model.pth'

device = torch.device('cpu')
print(f"Using device: {device}")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

train_loader, val_loader, classes = prepare_dataset(
    dataset_path=DATASET_PATH,
    batch_size=BATCH_SIZE,
    val_ratio=VAL_RATIO,
    use_randaugment=USE_RANDAUGMENT
)

# Get number of classes
num_classes = len(classes)
print(f"Number of classes: {num_classes}")
print(f"Classes: {classes}")


# Create MobileNetV3-Small model
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
model.classifier = nn.Sequential(
    nn.Linear(model.classifier[0].in_features, 1024),
    nn.Hardswish(inplace=True),
    nn.Dropout(p=0.35, inplace=True),
    nn.Linear(1024, 512),
    nn.Hardswish(inplace=True),
    nn.Dropout(p=0.35, inplace=True),
    nn.Linear(512, num_classes),
)
model = model.to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

print(f"Training on {len(train_loader.dataset)} samples, validating on {len(val_loader.dataset)} samples")

# Training loop
train_model(
    device=device,
    model=model,
    num_epochs=EPOCHS,
    classes=classes,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=criterion,
    optimizer=optimizer,
    scheduler=scheduler,
    save_path=SAVE_PATH,
)
