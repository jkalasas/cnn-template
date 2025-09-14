# CNN Template

The following scripts are CNN templates for training your own datasets.

By default it uses $80\%$ of the datasets given in the `DATASET_PATH` for training, and $20\%$ for validation

## Requirements
For CPU run the command below:
```
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision
```

For people that will use a GPU use the `requirements.txt`.
```
pip install -r requirements.txt
```

## Templates
- **[MobileNetV3 Small](./mobilenetv3-small-cpu.py)**

## Infer
There is an included example inference script for the **MobileNetV3 Small** model. You can use it by:
```
python infer-mobilenetv3-small.py [image_path]
```