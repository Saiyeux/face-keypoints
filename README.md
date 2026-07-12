# face-keypoints

从人脸图片中提取 4 个关键点：**双瞳孔、鼻中、嘴中缝**，输出标注图和 JSON。

基于 [PFPLD](https://github.com/hanson-young/nniefacelib/tree/master/PFPLD)（98 点人脸姿态+关键点检测），使用 WFLW 三数据集融合训练的鲁棒模型。

## 安装

```bash
pip install -r requirements.txt
```

## 使用

```bash
python pfpld_pytorch_inference.py \
  --images_path ./my_photos/ \
  --out_dir ./output/ \
  --cpu
```

| 参数 | 说明 |
|------|------|
| `--images_path` | 输入图片目录 |
| `--out_dir` | 输出目录（默认 `./output/`） |
| `--cpu` | 强制 CPU（不加则自动用 GPU） |
| `--draw_all` | 画全部 98 点+人脸框+姿态立方体（默认只画 4 个关键点） |
| `--model_path` | 模型路径（默认 `./models/pretrained/checkpoint_robust.pth`） |

## 输出

```
output/
├── photo1.jpg          # 标注了 4 个关键点的图片
├── photo1.json         # 关键点坐标
├── photo2.jpg
├── photo2.json
└── ...
```

### JSON 格式

```json
[
  {
    "face_id": 0,
    "pose_yaw": -12.3,
    "pose_pitch": 5.1,
    "pose_roll": 1.2,
    "key_points": {
      "ref_right_eye_topleft": [420, 180],
      "points": {
        "right_pupil": {
          "abs": [430, 192],
          "rel_to_right_eye": [10, 12]
        },
        "left_pupil": {
          "abs": [480, 190],
          "rel_to_right_eye": [60, 10]
        },
        "nose_center": {
          "abs": [458, 258],
          "rel_to_right_eye": [38, 78]
        },
        "mouth_center": {
          "abs": [458, 310],
          "rel_to_right_eye": [38, 130]
        }
      }
    }
  }
]
```

- `abs` — 原图像素坐标
- `rel_to_right_eye` — 以**人的右眼**（图片左侧那只眼）bounding box **左上角**为原点的相对偏移
- `ref_right_eye_topleft` — 参考原点的绝对坐标

## 关键点定义

基于 WFLW 98 点分布（68→98 映射验证）：

| 关键点 | 计算方式 | 98 点索引 |
|--------|----------|-----------|
| 右瞳孔 | 外眼角(68) 与内眼角(72) X 中点 + 上眼睑(70) 与下眼睑(74) Y 中点 | 68-75 |
| 左瞳孔 | 外眼角(60) 与内眼角(64) X 中点 + 上眼睑(62) 与下眼睑(66) Y 中点 | 60-67 |
| 鼻中 | 左鼻翼(56) 与鼻基中点(58) 的中点 | 56, 58 |
| 嘴中缝 | 嘴角(76,82) X 中点 + 上唇内缘(83-85) Y 均值 | 76, 82, 83-85 |

## 模型

`checkpoint_robust.pth` — WFLW + LAPA + 300WLP 三数据集融合训练，对闭眼、大姿态更鲁棒。
