import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from cleanlab.filter import find_label_issues
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

DATA_DIR = Path('dataset/train')
OUTPUT_CSV = Path('label_issues.csv')
SEED = 42
BATCH_SIZE = 32
EPOCHS_PER_FOLD = 4
NUM_FOLDS = 5
TOP_N = 40


def main() -> None:
    torch.manual_seed(SEED)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset = datasets.ImageFolder(str(DATA_DIR), transform)
    labels = np.asarray(dataset.targets)
    class_names = dataset.classes
    num_classes = len(class_names)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    print(f'Classes: {class_names}')
    print(f'Images: {len(dataset)}')
    print(f'Using device: {device}')

    predicted_probabilities = np.zeros((len(dataset), num_classes), dtype=np.float64)
    splitter = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)

    for fold, (train_indices, held_out_indices) in enumerate(splitter.split(np.zeros(len(labels)), labels), start=1):
        print(f'\nFold {fold}/{NUM_FOLDS}')
        train_subset = Subset(dataset, train_indices.tolist())
        held_out_subset = Subset(dataset, held_out_indices.tolist())
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
        held_out_loader = DataLoader(held_out_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model = model.to(device)

        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = optim.Adam([
            {'params': model.layer4.parameters(), 'lr': 1e-4},
            {'params': model.fc.parameters(), 'lr': 1e-3},
        ])

        for epoch in range(EPOCHS_PER_FOLD):
            model.train()
            running_loss = 0.0
            for inputs, targets in train_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                optimizer.zero_grad()
                loss = criterion(model(inputs), targets)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * inputs.size(0)
            print(f'  Epoch {epoch + 1}/{EPOCHS_PER_FOLD} | train loss: {running_loss / len(train_subset):.4f}')

        model.eval()
        fold_probabilities = []
        with torch.no_grad():
            for inputs, _ in held_out_loader:
                outputs = model(inputs.to(device))
                probabilities = torch.softmax(outputs, dim=1)
                fold_probabilities.append(probabilities.cpu().numpy())

        predicted_probabilities[held_out_indices] = np.concatenate(fold_probabilities, axis=0)

    issues = find_label_issues(
        labels=labels,
        pred_probs=predicted_probabilities,
        return_indices_ranked_by='self_confidence',
    )

    ranked = issues[:TOP_N]
    print(f'\nTop {len(ranked)} suspected label issues:')
    print('rank,true_label,predicted_label,confidence,relative_path')

    with OUTPUT_CSV.open('w', encoding='utf-8') as output_file:
        output_file.write('rank,true_label,predicted_label,confidence,relative_path\n')
        for rank, index in enumerate(ranked, start=1):
            true_label = class_names[int(labels[index])]
            predicted_label = class_names[int(np.argmax(predicted_probabilities[index]))]
            confidence = float(np.max(predicted_probabilities[index]))
            relative_path = dataset.samples[index][0]
            print(f'{rank},{true_label},{predicted_label},{confidence:.4f},{relative_path}')
            output_file.write(f'{rank},{true_label},{predicted_label},{confidence:.4f},{relative_path}\n')

    print(f'\nSaved {len(ranked)} suspects to {OUTPUT_CSV}')


if __name__ == '__main__':
    main()
