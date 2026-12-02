import json
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

warnings.filterwarnings('ignore', message='Palette images with Transparency')

DATA_DIR = Path('dataset')
MODEL_PATH = Path('cosmology_model.pth')
CLASS_NAMES_PATH = Path('class_names.json')
SEED = 42
BATCH_SIZE = 32
NUM_EPOCHS = 15
HEAD_LR = 1e-3
BACKBONE_LR = 1e-4
LABEL_SMOOTHING = 0.1


def main() -> None:
    torch.manual_seed(SEED)

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        normalize,
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize,
    ])

    train_set = datasets.ImageFolder(str(DATA_DIR / 'train'), train_transforms)
    val_set = datasets.ImageFolder(str(DATA_DIR / 'val'), val_transforms)
    loaders = {
        'train': DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=2),
        'val': DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=2),
    }
    sizes = {'train': len(train_set), 'val': len(val_set)}
    class_names = train_set.classes

    if class_names != val_set.classes:
        raise RuntimeError('Train and validation class folders do not match.')

    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2))
    print(f'Classes: {class_names}')
    print(f'Train images: {sizes["train"]}')
    print(f'Validation images: {sizes["val"]}')

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model = model.to(device)

    counts = torch.bincount(torch.tensor(train_set.targets), minlength=len(class_names)).float()
    class_weights = (counts.sum() / (len(class_names) * counts)).to(device)
    print(f'Class weights: {[round(w, 3) for w in class_weights.tolist()]}')

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.Adam([
        {'params': model.layer4.parameters(), 'lr': BACKBONE_LR},
        {'params': model.fc.parameters(), 'lr': HEAD_LR},
    ])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    best_val_accuracy = 0.0

    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch {epoch + 1}/{NUM_EPOCHS}')
        print('-' * 20)

        for phase in ('train', 'val'):
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            all_predictions: list[int] = []
            all_labels: list[int] = []

            for inputs, labels in loaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    predictions = outputs.argmax(dim=1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += int((predictions == labels).sum().item())
                all_predictions.extend(predictions.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

            epoch_loss = running_loss / sizes[phase]
            epoch_accuracy = running_corrects / sizes[phase]
            print(f'{phase.capitalize()} loss: {epoch_loss:.4f} | accuracy: {epoch_accuracy:.4f}')

            if phase == 'val' and epoch_accuracy > best_val_accuracy:
                best_val_accuracy = epoch_accuracy
                torch.save(model.state_dict(), MODEL_PATH)
                print(f'Saved new best model: {best_val_accuracy:.4f}')
                print('\nClassification report:')
                print(classification_report(all_labels, all_predictions, target_names=class_names, zero_division=0))
                print('Confusion matrix:')
                print(confusion_matrix(all_labels, all_predictions))

        scheduler.step()

    print(f'\nTraining complete. Best validation accuracy: {best_val_accuracy:.4f}')
    print(f'Best model saved to {MODEL_PATH}')


if __name__ == '__main__':
    main()
