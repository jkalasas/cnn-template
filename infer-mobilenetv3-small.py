import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import argparse
import os
from typing import Tuple, List

def detect_classifier_layout(state_dict_keys: List[str]) -> str:
    """Infer which classifier architecture was used during training."""
    # Deep layout used in updated training script has indices up to 6 (0..6)
    if any(k.startswith('classifier.6.') for k in state_dict_keys):
        return 'deep'
    # Shallow custom layout (older) ends at classifier.3
    if any(k.startswith('classifier.3.') for k in state_dict_keys):
        return 'shallow'
    # Fallback to original torchvision classifier layout
    return 'original'


def build_classifier(base_in_features: int, num_classes: int, layout: str) -> nn.Sequential:
    if layout == 'deep':
        return nn.Sequential(
            nn.Linear(base_in_features, 1024),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.35, inplace=True),
            nn.Linear(1024, 512),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.35, inplace=True),
            nn.Linear(512, num_classes),
        )
    if layout == 'shallow':
        return nn.Sequential(
            nn.Linear(base_in_features, 1280),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(1280, num_classes),
        )
    # original torchvision (final layer replaced only)
    return nn.Sequential(
        nn.Linear(base_in_features, 1024),
        nn.Hardswish(inplace=True),
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(1024, num_classes),
    )


def load_model(model_path: str, device: torch.device):
    """Load the trained MobileNetV3-Small model with automatic classifier adaptation."""
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['model_state_dict']
    keys = list(state_dict.keys())
    layout = detect_classifier_layout(keys)

    model = models.mobilenet_v3_small(pretrained=False)
    num_classes = checkpoint['num_classes']
    in_features = model.classifier[0].in_features
    model.classifier = build_classifier(in_features, num_classes, layout)

    # Try strict load; if it fails (due to dropout indices etc.), retry with strict=False
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        print(f"Strict load failed ({e}); retrying with strict=False")
        missing = model.load_state_dict(state_dict, strict=False)
        if missing.missing_keys:
            print(f"Missing keys after relaxed load: {missing.missing_keys}")
        if missing.unexpected_keys:
            print(f"Unexpected keys after relaxed load: {missing.unexpected_keys}")

    model = model.to(device)
    model.eval()
    meta = {
        'class_names': checkpoint.get('class_names', []),
        'best_val_acc': checkpoint.get('best_val_acc'),
        'best_val_loss': checkpoint.get('best_val_loss'),
        'mixup': checkpoint.get('mixup'),
        'label_smoothing': checkpoint.get('label_smoothing'),
        'layout': layout
    }
    return model, meta

VAL_NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])


def base_val_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        VAL_NORMALIZE
    ])


def preprocess_image(image_path: str) -> torch.Tensor:
    image = Image.open(image_path).convert('RGB')
    tensor = base_val_transform()(image).unsqueeze(0)
    return tensor

def predict(model: nn.Module, image_tensor: torch.Tensor, class_names: List[str], device: torch.device,
            tta: bool = False) -> Tuple[str, float, torch.Tensor]:
    image_tensor = image_tensor.to(device)
    model.eval()
    with torch.no_grad():
        if not tta:
            logits = model(image_tensor)
        else:
            # Simple TTA: original + horizontal flip
            flips = [image_tensor, torch.flip(image_tensor, dims=[3])]
            logits_list = [model(x) for x in flips]
            logits = torch.stack(logits_list, dim=0).mean(dim=0)
        probs = torch.softmax(logits, dim=1)[0]
        confidence, idx = torch.max(probs, 0)
    predicted_class = class_names[idx.item()] if class_names else str(idx.item())
    return predicted_class, confidence.item(), probs

def main():
    parser = argparse.ArgumentParser(description='MobileNetV3-Small Inference (generalized model)')
    parser.add_argument('image_path', type=str, help='Path to the input image')
    parser.add_argument('--model_path', type=str, default='output/mobilenetv3_small_best_model.pth',
                        help='Path to the trained model checkpoint')
    parser.add_argument('--top_k', type=int, default=5, help='Show top K predictions (default: 5)')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'],
                        help='Device selection (auto -> cuda if available else cpu)')
    parser.add_argument('--tta', action='store_true', help='Enable simple Test-Time Augmentation (flip averaging)')
    parser.add_argument('--show_all', action='store_true', help='Print full probability distribution')

    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print(f"Error: image file '{args.image_path}' not found")
        return
    if not os.path.exists(args.model_path):
        print(f"Error: model file '{args.model_path}' not found")
        return

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    try:
        print(f"Loading model from: {args.model_path}")
        model, meta = load_model(args.model_path, device)
        class_names = meta.get('class_names', [])
        print(f"Model loaded. Layout: {meta.get('layout')} | Classes: {len(class_names)}")
        if meta.get('best_val_acc') is not None:
            print(f"(Metadata) Best Val Acc: {meta.get('best_val_acc'):.2f}%  Best Val Loss: {meta.get('best_val_loss')}")

        image_tensor = preprocess_image(args.image_path)
        predicted_class, confidence, probabilities = predict(model, image_tensor, class_names, device, tta=args.tta)

        print('\nPrediction Results:')
        print(f"Predicted Class: {predicted_class}")
        print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
        if args.tta:
            print("TTA: enabled (original + hflip)")

        k = min(args.top_k, len(probabilities))
        print(f"\nTop {k} predictions:")
        top_probs, top_indices = torch.topk(probabilities, k)
        for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), start=1):
            name = class_names[idx.item()] if class_names else str(idx.item())
            print(f"{rank}. {name}: {prob.item()*100:.2f}%")

        if args.show_all and class_names:
            print("\nFull distribution:")
            for i, (name, prob) in enumerate(sorted(zip(class_names, probabilities.tolist()), key=lambda x: -x[1])):
                print(f"{i+1:02d}. {name:<15} {prob*100:.2f}%")

    except Exception as e:
        print(f"Error during inference: {e}")

if __name__ == '__main__':
    main()
