# tools/direct_infer.py

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
from PIL import Image
import torchvision.transforms as transforms
import numpy as np

# COCO类别名称
COCO_LABELS = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
    5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
    10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
    14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep',
    19: 'cow', 20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe',
    24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase',
    29: 'frisbee', 30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite',
    34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard', 37: 'surfboard',
    38: 'tennis racket', 39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork',
    43: 'knife', 44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple',
    48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog',
    53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch',
    58: 'potted plant', 59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv',
    63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone',
    68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator',
    73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear',
    78: 'hair drier', 79: 'toothbrush'
}

def load_model(checkpoint_path, device):
    """直接加载训练好的模型"""
    print(f"Loading checkpoint: {checkpoint_path}")
    
    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 提取模型
    if 'ema' in checkpoint and 'module' in checkpoint['ema']:
        model = checkpoint['ema']['module']
        print("Using EMA weights (better performance)")
    else:
        model = checkpoint['model']
        print("Using regular model weights")
    
    # 确保模型在正确的设备上
    model.to(device)
    model.eval()
    print("Model loaded and set to eval mode")
    
    return model

def preprocess(image_path, device):
    """预处理图像"""
    image = Image.open(image_path).convert('RGB')
    w, h = image.size
    
    # 预处理
    transform = transforms.Compose([
        transforms.Resize((640, 640)),
        transforms.ToTensor(),
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    return image, image_tensor, w, h

def postprocess(outputs, orig_w, orig_h, threshold=0.6):
    """后处理结果"""
    if isinstance(outputs, tuple) and len(outputs) == 3:
        labels, boxes, scores = outputs
    else:
        print(f"Unexpected outputs format: {type(outputs)}")
        return [], [], []
    
    # 筛选阈值以上的结果
    valid_indices = scores[0] > threshold
    filtered_labels = labels[0][valid_indices]
    filtered_boxes = boxes[0][valid_indices]
    filtered_scores = scores[0][valid_indices]
    
    # 转换为原始尺寸
    scale = max(orig_w, orig_h) / 640
    scaled_boxes = filtered_boxes * scale
    
    # 确保边界框在图像范围内
    scaled_boxes[:, 0] = torch.clamp(scaled_boxes[:, 0], 0, orig_w)
    scaled_boxes[:, 1] = torch.clamp(scaled_boxes[:, 1], 0, orig_h)
    scaled_boxes[:, 2] = torch.clamp(scaled_boxes[:, 2], 0, orig_w)
    scaled_boxes[:, 3] = torch.clamp(scaled_boxes[:, 3], 0, orig_h)
    
    return filtered_labels.cpu().numpy(), scaled_boxes.cpu().numpy(), filtered_scores.cpu().numpy()

def visualize(image, labels, boxes, scores):
    """可视化结果"""
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    
    for label, box, score in zip(labels, boxes, scores):
        label_id = int(label)
        label_name = COCO_LABELS.get(label_id, f'label_{label_id}')
        box = list(map(int, box))
        
        # 绘制边界框
        draw.rectangle(box, outline='red', width=2)
        
        # 绘制标签
        text = f"{label_name}: {score:.2f}"
        draw.text((box[0], max(0, box[1]-15)), text, font=font, fill='white', stroke_fill='black', stroke_width=1)
    
    return image

def main(args):
    device = torch.device(args.device)
    
    # 加载模型
    print("Loading model...")
    model = load_model(args.checkpoint, device)
    
    # 预处理图像
    print(f"Processing image: {args.image}")
    image, image_tensor, orig_w, orig_h = preprocess(args.image, device)
    
    # 推理
    print("Running inference...")
    with torch.no_grad():
        outputs = model(image_tensor)
    
    # 后处理
    print("Postprocessing results...")
    labels, boxes, scores = postprocess(outputs, orig_w, orig_h, args.threshold)
    
    # 可视化
    print("Visualizing results...")
    result_image = visualize(image, labels, boxes, scores)
    
    # 保存结果
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    result_image.save(args.output)
    print(f"Results saved to: {args.output}")
    
    # 打印检测统计
    print(f"Detected {len(labels)} objects:")
    for label, score in zip(labels, scores):
        label_id = int(label)
        label_name = COCO_LABELS.get(label_id, f'label_{label_id}')
        print(f"  - {label_name}: {score:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Direct Inference from Checkpoint')
    parser.add_argument('-c', '--checkpoint', required=True, help='Checkpoint file path')
    parser.add_argument('-f', '--image', required=True, help='Image file path')
    parser.add_argument('-o', '--output', default='output.jpg', help='Output image path')
    parser.add_argument('-t', '--threshold', type=float, default=0.6, help='Confidence threshold')
    parser.add_argument('-d', '--device', default='cuda', choices=['cuda', 'cpu'], help='Device to use')
    
    args = parser.parse_args()
    main(args)