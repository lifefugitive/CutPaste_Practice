import matplotlib.pyplot as plt
from dataset import MVTecAD
from cutpaste import CutPaste

# 데이터셋 경로 지정
dataset_path = "bottle"  # 실제 이미지 폴더

# CutPaste 타입 선택 ("3way", "scar", "normal")
cutpaste_type = "3way"

# 데이터셋 생성 (train 모드에서 CutPaste 이미지 생성)
dataset = MVTecAD(train_images=dataset_path, mode='train', cutpaste_type=cutpaste_type, image_size=(256,256))

# 샘플 이미지 하나 가져오기 (처음 2개만 선택)
transformed_images = dataset[0][:2]

# 화면에 출력 (2개 이미지에 맞춰 figsize 최적화)
fig, axs = plt.subplots(1, 2, figsize=(10,5))
for i, img in enumerate(transformed_images):
    axs[i].imshow(img.permute(1, 2, 0))  # (C,H,W) -> (H,W,C)
    axs[i].axis("off")
    axs[i].set_title(f"CutPaste {i+1}", fontsize=14)

plt.tight_layout()
plt.show()