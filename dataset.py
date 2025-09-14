import random
from collections import defaultdict

from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

class TransformSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
        self.classes = subset.dataset.classes
        self.class_to_idx = subset.dataset.class_to_idx

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        path, target = self.subset.dataset.samples[self.subset.indices[idx]]
        image = self.subset.dataset.loader(path)
        if self.transform:
            image = self.transform(image)
        return image, target


def prepare_dataset(
    *,
    dataset_path: str,
    batch_size: int = 8,
    val_ratio: float = 0.2,
    use_randaugment: bool = True,
) -> tuple[DataLoader, DataLoader, list[str]]:
    _normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225])

    # Data transforms (will further enhance later steps)
    rand_augment = []
    if use_randaugment and hasattr(transforms, 'RandAugment'):
        rand_augment = [transforms.RandAugment(num_ops=2, magnitude=7)]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        *rand_augment,
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.07),
        transforms.ToTensor(),
        _normalize,
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), ratio=(0.3, 3.3), value='random')
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        _normalize
    ])


    base_dataset = datasets.ImageFolder(root=dataset_path)

    # Stratified split indices
    targets = [s[1] for s in base_dataset.samples]
    class_to_indices = defaultdict(list)
    for idx, label in enumerate(targets):
        class_to_indices[label].append(idx)

    train_indices, val_indices = [], []
    val_ratio = val_ratio
    for label, indices in class_to_indices.items():
        random.shuffle(indices)
        split = int(len(indices) * (1 - val_ratio))
        train_indices.extend(indices[:split])
        val_indices.extend(indices[split:])

    train_dataset = Subset(base_dataset, train_indices)
    val_dataset = Subset(base_dataset, val_indices)

    train_dataset = TransformSubset(train_dataset, train_transform)
    val_dataset = TransformSubset(val_dataset, val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, val_loader, base_dataset.classes